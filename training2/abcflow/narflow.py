# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】—— 全工程最核心的一个文件，慢慢读
#
#   它定义了"一次训练到底算了什么"。先把全局图景说清楚：
#
#   【有两个模型】
#     A. 大模型 YuE2-3B（官方权重）—— 完全冻结，一个参数都不训练。
#        它内部又分两半：
#          AR  部分：自回归地"读"文本和 token（像 GPT，逐个 token 往后读）
#          NAR 部分：非自回归地"听"AR 读出来的东西，然后去噪生成音频 latent
#     B. 小模型 head（Tok 类，8 层 Transformer，约几千万参数）—— 这才是我们在训练的东西。
#        它的工作：看着 MERT 音频特征，猜出"这段音频应该对应哪些语义 token"。
#
#   【一次训练步的完整流程】（train_abcflow.py 的 train() 里调用）
#     1. feat（[512,1024] 音频特征） → head → logits（[512, 32768] 每个位置对每个 token 的打分）
#     2. logits → st_embed() → codec_emb（[512, 2048] 离散 token 的向量，可求导）
#        —— 这一步是关键桥梁：head 输出的是"选哪个 token"，而大模型要的是"token 的向量"，
#           选 token 这件事本身不可导，所以用"直通估计器"st_embed 硬把梯度接回来。
#     3. prefix_ids（文本前缀）→ prefix_kv() → 每层的 K/V 缓存
#        —— 前缀和 head 无关，所以不算梯度（省一半算力）。
#     4. codec_emb + 前缀缓存 → tail_ar() → 完整的 K/V 缓存
#     5. 缓存 + 带噪 latent + 时间 t → nar_velocity() → 预测的速度场 v（[512, 64]）
#     6. loss = MSE(v, 噪声 - 真实latent) ← 这就是 flow loss
#     7. 反向传播，梯度顺着 5→4→2 一路传回 head，大模型全程不动。
#
#   【为什么要缓存 K/V】
#     K/V 是注意力机制里的"键和值"。前缀每一步都一样，
#     算一次存起来（prefix_kv）就能复用；训练时只对后面 512 个 token 的部分做带梯度的计算。
#     数学上和"把整条序列一起算一遍"完全等价（selftest 的 check c 在验证这件事），
#     但计算量大约只有一半。
#
#   【几个名词速查】
#     no_grad / requires_grad  ：不算梯度的意思（省显存、省时间）
#     autograd                 ：PyTorch 自动求导，反向传播靠它
#     embedding                ：把一个编号变成一个向量
#     RoPE                     ：旋转位置编码，让模型知道"谁在第几个位置"
#     logits                   ：模型输出的"原始打分"，还没归一化成概率
# ══════════════════════════════════════════════════════════════════════════════
"""Head + frozen stock NAR as a differentiable flow teacher.

The AR backbone is frozen and the prefix never depends on the head, so the
prefix K/V is computed once per step under `no_grad` and only the codec tail
(`T` codec rows + one `MUSIC_END` row) runs with autograd.  That is
mathematically identical to the community `flow_loss` (joint.py:262-298) and to
`yue2.nar.CachedNAR`, at roughly half the FLOPs — see `flow_loss_naive` for the
reference path the selftest compares against.

`no_grad`, never `inference_mode`: inference tensors cannot enter the tail's
autograd graph.
"""
# ↑ 英文 docstring 翻译：
#   大模型的 AR 主干是冻结的，而且前缀根本不依赖 head（head 只影响后面的 token），
#   所以前缀的 K/V 每步只需要在 no_grad 下算一次；只有"token 尾巴"部分
#   （T 行 token + 1 行 MUSIC_END）才带梯度计算。这样做在数学上与社区版 flow_loss
#   （joint.py:262-298）以及 yue2.nar.CachedNAR 完全等价，但计算量大约只有一半。
#   参考实现见 flow_loss_naive，selftest 会拿它来对拍。
#
#   最后一行的重要提醒：必须用 no_grad，绝不能用 inference_mode。
#   因为 inference_mode 造出来的张量是"只读且不能参与求导"的，
#   后面带梯度的尾巴计算一旦用到它就会报错。
#   记法：no_grad = "这一段不算梯度，但产出的张量仍是普通张量，可以和带梯度的部分混用"。

from __future__ import annotations

# numpy：这里只用来做几个数值小运算（clip、log）
import numpy as np
# torch：PyTorch 主库
import torch
# torch.nn：搭神经网络用的零件（Linear、LayerNorm、TransformerEncoder…）
import torch.nn as nn
# torch.nn.functional：常用的函数版操作（F.softmax、F.mse_loss、F.pad…）
import torch.nn.functional as F

# YuE2ForCausalLM：官方大模型的类（CausalLM = 自回归语言模型）
from yue2.modeling_yue2 import YuE2ForCausalLM
# 官方 NAR 里的注意力函数（下面 prefix_kv / flow_loss_naive 会直接调它）
from yue2.nar import attention as nar_attention
#   CODEC_OFFSET：语义 token 编号在"大词表"里的起始偏移。
#     大模型的词表是 [文本 token | 语义 token] 拼在一起的；
#     语义 token 的编号 = CODEC_OFFSET + 小编号（0..32767）。
#   MUSIC_END：表示"音乐结束"的特殊 token
from yue2.protocol import CODEC_OFFSET, MUSIC_END
# 分词器类（这里只是 load_model 顺手返回一个，train 里其实主要用 Prefixes）
from yue2.tokenization_yue2 import YuE2TextTokenizer

# 从本包的 common.py 拿常量和两个工具函数
from .common import D, H, L, MERT_DIM, NBR_COS, NBR_IDX, VOCAB, WIN, load_ckpt, snapshot


def load_model(dev: str = "cuda", dtype=torch.bfloat16, offload_lm_head: bool = True):
    """Official YuE2 weights, frozen, bf16 (vae2llm/llm2vae stay bf16 as in CachedNAR)."""
    # 函数作用：加载官方大模型，冻结它，返回 (模型, 分词器)。
    #   dev：放在哪（"cuda" = 显卡）
    #   dtype=torch.bfloat16：用 16 位脑浮点（省显存，速度快，精度略低）
    #   offload_lm_head：是否把一个用不到的大部件挪到 CPU（省 0.75 GB 显存）
    # 先找到本地模型目录（common.py 的 snapshot）
    snap = snapshot("YuE2-3B")
    # from_pretrained：huggingface 的标准加载方式，从目录读权重
    #   local_files_only=True ：只用本地文件，不联网（避免卡在下载或被墙）
    #   dtype=dtype            ：按指定精度加载
    #   low_cpu_mem_usage=True ：加载时省 CPU 内存
    # 后面的 .eval() 是切到"推理模式"（关掉 dropout 等只在训练时用的行为），
    #   .to(dev) 是整体搬到显卡上。
    model = YuE2ForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=dtype, low_cpu_mem_usage=True
    ).eval().to(dev)
    # 冻结：把模型所有参数标记为"不需要梯度"。
    #   之后反向传播不会为它算梯度，PyTorch 也不会为它存中间结果（省显存）。
    model.requires_grad_(False)
    # lm_head 是"把向量变回词表打分"的那一层，只有"让大模型自己写字"时才用得到。
    #   我们这条路径（喂 token → 出 latent）根本不用它，挪到 CPU 上白赚 0.75 GB 显存。
    if offload_lm_head:  # never used on this path; 0.75 GB of the 24 GB budget
        model.lm_head.to("cpu")
    # 顺手加载分词器（放在 snap 目录下的 qwen.tiktoken）
    tok = YuE2TextTokenizer(snap + "/qwen.tiktoken")
    # 返回两个值（调用方写成 model, tok = load_model(...)）
    return model, tok


class Tok(nn.Module):
    """Community tokenizer head (joint.py:140-153), geometry from common.py."""

    # 这就是"head"——我们唯一要训练的小模型。
    #   继承 nn.Module（PyTorch 所有网络模块的基类），这样它就自动支持
    #   .parameters()、.to()、.train()、.eval()、.state_dict() 等功能。
    #   结构照抄社区版 joint.py:140-153，尺寸来自 common.py（D=512, L=8, H=8）。
    #
    #   形状变化（batch 记作 B，通常 B=1）：
    #     输入  x      [B, 512, 1024]  （MERT 特征）
    #     → inp       [B, 512, 512]   （线性层把 1024 压到 512）
    #     → +pos      [B, 512, 512]   （加上"第几个位置"的信息）
    #     → enc       [B, 512, 512]   （8 层 Transformer）
    #     → norm      [B, 512, 512]
    #     → head      [B, 512, 32768] （每个位置对 32768 个 token 的打分 = logits）

    def __init__(self, din):
        # 构造函数。din = 输入维度（这里是 MERT_DIM = 1024）。
        super().__init__()
        # 第一层：线性层，把 1024 维压到 512 维（D）
        self.inp = nn.Linear(din, D)
        # 位置编码：一张 [1, 512, 512] 的表，参数是可学习的（训练时会更新）。
        #   为什么要它：Transformer 本身分不清"谁在前谁在后"，
        #   得靠人为加上"这是第 i 个位置"的信息。
        self.pos = nn.Parameter(torch.zeros(1, WIN, D))
        # 一层标准 Transformer 编码器层：
        #   D=512      每层的向量维度
        #   H=8        注意力头数
        #   4*D=2048   中间前馈层的宽度（惯例是 4 倍）
        #   dropout=0.1        训练时随机丢 10% 的连接，防止死记硬背（过拟合）
        #   batch_first=True   张量形状是 [B, 长度, 维度]（而不是 [长度, B, 维度]）
        #   norm_first=True    先归一化再做注意力（更稳的现代写法）
        #   activation="gelu"  激活函数用 GELU
        layer = nn.TransformerEncoderLayer(
            D, H, 4 * D, dropout=0.1, batch_first=True, norm_first=True, activation="gelu"
        )
        # 把 1 层复制成 L=8 层，串起来
        self.enc = nn.TransformerEncoder(layer, L)
        # 最后的层归一化（把数值拉回正常范围，训练更稳）
        self.norm = nn.LayerNorm(D)
        # 输出层：512 维 → 32768 维（词表大小），得到每个 token 的打分
        self.head = nn.Linear(D, VOCAB)

    def forward(self, x):
        # 前向传播：输入 x（特征）→ 输出 logits。写成一整行，从里往外读：
        #   1. self.inp(x)                  [B,T,1024] → [B,T,512]
        #   2. + self.pos[:, :x.shape[1]]   加上位置编码。
        #        x.shape[1] 是序列长度 T；pos[:, :T] 切出前 T 个位置的编码，
        #        这样输入比 512 短时也不会形状不匹配。
        #   3. self.enc(...)                过 8 层 Transformer
        #   4. self.norm(...)               层归一化
        #   5. self.head(...)               → [B,T,32768] logits
        return self.head(self.norm(self.enc(self.inp(x) + self.pos[:, :x.shape[1]])))


def load_head(path: str, dev: str = "cuda") -> Tok:
    # 函数作用：造一个空的 head，再把权重文件（path）里的参数装进去，返回它。
    #   注意顺序：先 .to(dev) 搬到显卡，再 load_state_dict 装权重（这样权重直接就在显卡上）。
    head = Tok(MERT_DIM).to(dev)
    # load_ckpt(path, dev) 返回 {"model": 权重字典, "cfg": ...}（见 common.py）
    # load_state_dict：把权重字典里的参数填进模型里名字对应的位置
    head.load_state_dict(load_ckpt(path, dev)["model"])
    return head


def save_head(head: Tok, path: str, cfg: dict) -> None:
    # 函数作用：把 head 的权重存成 .pt 文件，顺便存一份配置 cfg。
    #   {k: v.detach().cpu() for k, v in head.state_dict().items()} 是个字典推导式：
    #     state_dict() 拿到 {参数名: 张量}
    #     .detach()     把张量从计算图里"摘"下来（不要梯度历史）
    #     .cpu()        搬到 CPU 内存（存文件用 CPU 张量更通用）
    torch.save({"model": {k: v.detach().cpu() for k, v in head.state_dict().items()}, "cfg": cfg}, path)


class Neighbors:
    """`sem_nbr_idx/cos.npy`: the 16 nearest LM-embedding neighbours of every code."""

    # 【这在干什么】
    #   词表里 32768 个 token，每个 token 在大模型里都有一个向量（embedding）。
    #   意思相近的 token，向量也相近。预先算好"每个 token 最像的 16 个邻居"，
    #   存成两张表：
    #     sem_nbr_idx.npy  [32768, 16]  邻居的编号
    #     sem_nbr_cos.npy  [32768, 16]  和每个邻居的相似度（余弦相似度，-1~1）
    #   训练时用它做"软标签"：模型预测"打雷"和"闪电"都算对，
    #   而不是只有唯一的标准答案 —— 这样训练信号更平滑。
    #
    #   构造函数参数：
    #     dev  放哪
    #     tau  温度（temperature）。tau 越小 → 权重越集中在最像的那个邻居上；
    #          tau 越大 → 16 个邻居的权重越平均。默认 0.05（比较"尖"）。
    def __init__(self, dev: str = "cuda", tau: float = 0.05, idx: str = NBR_IDX, cos: str = NBR_COS):
        # 读邻居编号表，转成 int64（PyTorch 里做索引必须是 64 位整数），放显卡上
        self.idx = torch.tensor(np.load(idx).astype(np.int64), device=dev)
        # 读相似度表，除以温度 tau，再做 softmax → 得到 16 个邻居的权重（和为 1）。
        #   dim=1 表示"沿第 1 维（即 16 个邻居那一维）归一化"，每一行自己算自己的。
        #   举例：相似度 [0.9, 0.8, 0.7, ...] 除以 0.05 变成 [18, 16, 14, ...]，
        #   softmax 后第一个邻居的权重会远大于其他的 —— 越像的越重要。
        self.w = torch.softmax(torch.tensor(np.load(cos), device=dev) / tau, dim=1)


def soft_ce(lg: torch.Tensor, y: torch.Tensor, nb: Neighbors, alpha: float = 0.25) -> torch.Tensor:
    """Minted soft cross-entropy (joint.py:237-245): 25% of the mass on the neighbours."""

    # 函数作用：算"软交叉熵"损失。
    #   lg    [N, 32768]  模型输出的打分（logits）
    #   y     [N]         正确答案的 token 编号
    #   nb    上面那个 Neighbors 对象
    #   alpha 0.25        邻居那部分占的比重；剩下 75% 照常要求"标准答案得分最高"
    #
    #   【普通交叉熵 vs 软交叉熵】
    #     普通：loss = -log(正确答案的概率)
    #     软的：loss = (1-α)·(-log(正确答案的概率)) + α·Σ(邻居权重 × -log(邻居的概率))
    #   直觉：既要答对标准答案，也要让"答案的近义 token"得分高一些。
    #
    #   （docstring 里的 "Minted" 指这份数据是之前用大模型"铸造/生成"出来的。）

    # 找出有效的位置。-100 是"这个位置没有答案"（padding，占位）的标记，丢掉不算。
    m = y != -100
    # 只保留有效位置：lg[m] 是"按布尔掩码取行"，得到 [有效个数, 32768]
    #   .float()：转成 32 位浮点再算 softmax（bf16 精度太低，log 之后容易出 -inf）
    lg = lg[m].float()
    y = y[m]
    # log_softmax：先 softmax 变成概率，再取对数。
    #   为什么直接用 log_softmax 而不是 softmax 后再 log：
    #   数值更稳（避免概率太小被压成 0，log(0) 就是 -inf）。
    logp = F.log_softmax(lg, -1)
    # 下面是整个公式，一行写完，拆开看：
    #   logp.gather(1, y[:, None])[:, 0]
    #     y[:, None] 把 y 从 [N] 变成 [N, 1]（加一个维度，gather 要求索引是二维的）
    #     gather(1, 索引) 沿第 1 维，按索引取出对应的那个 log 概率 → [N, 1]
    #     [:, 0] 再把那个多余的维度去掉 → [N]
    #   所以 (1-alpha) * (-logp.gather(...)) = 75% 权重的"普通交叉熵"部分
    #
    #   nb.idx[y]         每个答案对应的 16 个邻居编号 → [N, 16]
    #   logp.gather(1, nb.idx[y])  取出这 16 个邻居各自的 log 概率 → [N, 16]
    #   * nb.w[y]         乘上各自的权重 → [N, 16]
    #   .sum(1)           16 个邻居求和 → [N]
    #   前面加负号、乘 alpha → 25% 权重的"邻居"部分
    #
    #   最后 .mean() 对所有有效位置求平均，得到一个数（标量损失）
    return (
        (1 - alpha) * (-logp.gather(1, y[:, None])[:, 0])
        + alpha * (-(logp.gather(1, nb.idx[y]) * nb.w[y]).sum(1))
    ).mean()


def st_embed(logits: torch.Tensor, ecodec: torch.Tensor):
    """Straight-through argmax -> codec embedding (joint.py:301-305)."""
    # 【全工程最需要理解的一个函数】
    #
    # 函数作用：把 head 的输出 logits（打分）变成大模型能吃的 token 向量（embedding）。
    #
    # 【难点在哪】
    #   大模型需要的是"某个 token 的向量"，而 head 给出的是 32768 个 token 的打分。
    #   中间必须做一次"挑选"（取分数最高的那个）—— 这一步是离散的、不可导的：
    #   梯度到了"挑选"这一步就断了，head 永远学不到东西。
    #
    # 【解决办法：直通估计器（straight-through estimator）】
    #   前向传播（算数值）时：用"真正的挑选结果"（one-hot，只有一个 1），
    #   这样喂给大模型的确实是"选中的那个 token"，和推理时完全一致。
    #   反向传播（算梯度）时：假装这一步是 softmax（平滑的），梯度顺着 softmax 的概率分布传回去。
    #   做法就是那个看着奇怪的式子：hard + (p - p.detach())
    #     前向时：hard + p - p = hard        （p.detach() 的值还是 p，减掉了）
    #     反向时：hard 没有梯度，p.detach() 没有梯度，所以梯度只从 p 走 → 等于 softmax 的梯度
    #
    # 【逐行看】
    #   logits [512, 32768]  →  p  [512, 32768]  每个位置对每个 token 的概率
    p = torch.softmax(logits.float(), -1)
    # argmax(-1)：沿最后一维找最大值的下标 → idx [512]，每个位置选中的 token 编号
    idx = p.argmax(-1)
    # one_hot：把编号变成"只有那一处是 1、其余是 0"的向量 → [512, 32768]
    hard = F.one_hot(idx, VOCAB).float()
    #   hard + (p - p.detach())：上面解释的直通技巧。
    #   @ ecodec：矩阵乘法。ecodec 是 [32768, 2048] 的表，
    #     第 i 行是第 i 个 token 的向量。
    #     one-hot 乘这张表 = "按编号查表"，选出那个 token 的向量 → [512, 2048]
    #   .to(ecodec.dtype)：转成和 ecodec 一样的精度（bf16）
    # 返回两个值：token 向量（可导）和 选中的编号（不可导，只用来算准确率等指标）
    return ((hard + (p - p.detach())).to(ecodec.dtype)) @ ecodec, idx


# ── AR prefix (no grad) + codec tail (grad) ─────────────────────────────────
# 分节标题：从这里开始是"注意力缓存"相关的三个函数，
#   prefix_kv（前缀，不算梯度）、ar_tail_attention（带掩码的注意力）、tail_ar（尾巴，算梯度）。

def prefix_kv(model, prefix_ids: torch.Tensor):
    """Causal AR prefill of the prefix only; per layer (K,V) [P, kv_heads, head_dim].

    RoPE positions 0..P-1.  The last layer's output is not needed — only its K/V.
    """
    # 函数作用：把文本前缀"读"一遍，每一层都存下它的 K 和 V，返回一个列表：
    #   [(K0,V0), (K1,V1), ...] 共 24 层（3B 模型的层数），每层 K/V 形状 [P, kv头数, 每头维度]
    #   P = 前缀长度。因为是缓存，之后 tail_ar 直接拿来用，不用重算。
    #
    #   docstring 里的 "Causal" = 因果：第 i 个位置只能看到第 0..i 个位置（不能偷看未来）。
    #   "prefill" = 预填充：一次把整段前缀算完（和"生成时一个 token 一个 token 算"相对）。
    #
    # bb = backbone（大模型的主干），model.model 才是那个 Transformer 主体，
    #   外面那层 model 只是包装（还挂着 lm_head、vae2llm 等别的东西）。
    bb = model.model
    dev = prefix_ids.device
    # P = 前缀长度（shape[-1] 是最后一维的长度）
    P = prefix_ids.shape[-1]
    # 整段都包在 no_grad 里：不求梯度（因为前缀和 head 无关，梯度传不到 head）。
    #   注意这里必须用 no_grad 而不是 inference_mode（原因见文件开头 docstring）。
    with torch.no_grad():
        # token 编号 → 向量。prefix_ids[None] 加一个 batch 维度（[P] → [1, P]），
        #   因为模型要求输入是 [batch, 长度]。结果 x 形状 [1, P, 2048]。
        x = bb.embed_tokens(prefix_ids[None])
        # RoPE（旋转位置编码）需要的 cos/sin 表。
        #   torch.arange(P) 生成 0,1,2,...,P-1（位置编号），[None] 加上 batch 维。
        #   它的作用是让每个位置带上"我排第几"的信息。
        cos, sin = bb.rotary_emb(torch.arange(P, device=dev)[None])
        # out：用来收集每一层的 (K, V)
        out = []
        # 最后一层的下标（24 层的话是 23）
        last = len(bb.layers) - 1
        # 逐层往前算
        for i, layer in enumerate(bb.layers):
            # 一步算出这一层的 Q、K、V 三个矩阵（官方代码里封装好的方法）：
            #   layer.input_layernorm(x)  先做层归一化
            #   project_qkv(...)          再做线性投影 + 位置编码，得到 q, k, v
            q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
            # 存下这一层的 K、V。k 的形状是 [1, P, kv头数, 每头维度]，
            #   k[0] 去掉 batch 维 → [P, kv头数, 每头维度]
            out.append((k[0], v[0]))
            # 【一个省算力的技巧】如果是最后一层，只算 K/V 就够了，
            #   不需要再往下算（最后一层的输出我们不要，只要它的 K/V）。
            #   所以直接 break 跳出循环。
            if i == last:
                break
            # 注意力：这层的每个位置去"看"前面所有位置（causal=True 表示不能看未来）。
            #   q[0]、k[0]、v[0] 都去掉了 batch 维（官方这个函数支持不带 batch 的写法）。
            #   结果 h 形状 [P, 头数, 每头维度]。
            h = nar_attention(q[0], k[0], v[0], causal=True)
            # 残差连接：把注意力的结果投影回 2048 维，加回输入 x。
            #   h.flatten(1)：把 [P, 头数, 每头维度] 压平最后两维 → [P, 头数×每头维度]
            #   [None] 加回 batch 维 → [1, P, 2048]
            #   o_proj：线性层，维度整理
            #   x = x + ...：残差（让梯度能顺畅通到很深的层，是深层网络能训起来的关键）
            x = x + layer.self_attn.o_proj(h.flatten(1)[None])
            # 再过前馈网络（MLP），同样带残差。
            #   post_attention_layernorm：先归一化；mlp：两层线性 + 激活
            x = x + layer.mlp(layer.post_attention_layernorm(x))
    # 返回 24 层的 (K, V) 列表
    return out


def ar_tail_attention(q, k, v, n_prefix):
    """Causal attention where tail queries [Lq, H, D] also see a frozen prefix.

    `yue2.nar.attention(causal=True)` needs len(q) == len(k), so the tail gets an
    explicit bottom-right mask: row i (absolute position n_prefix+i) sees keys <= n_prefix+i.
    """
    # 函数作用：算"尾巴"那几行的注意力。
    #   场景：K/V 是"前缀 + 尾巴"拼起来的（长度 P + Lq），
    #   但查询 Q 只有尾巴那 Lq 行。也就是"尾巴的每个位置要能看到整个前缀 + 自己之前的尾巴"。
    #
    # 【为什么不能直接用官方那个 attention(causal=True)】
    #   因为它的因果掩码默认 Q 和 K 一样长、位置一一对应。
    #   现在 Q 比 K 短（Q 是从第 P 个位置开始的），直接用会错位。
    #   所以这里手工写一个掩码：第 i 行（绝对位置 P+i）允许看到编号 ≤ P+i 的 key。
    #
    # 【参数形状】
    #   q        [Lq, Hq, D]     尾巴的查询
    #   k, v     [P+Lq, Hkv, D]  前缀 + 尾巴的键和值
    #   n_prefix P               前缀长度
    Lq = q.shape[0]
    # 构造掩码 keep，一个 [Lq, P+Lq] 的 True/False 表。
    #   左边：torch.arange(P+Lq)[None, :]  → [1, P+Lq]，列号 0..P+Lq-1（key 的位置）
    #   右边：torch.arange(Lq)[:, None] + P → [Lq, 1]，每行对应的绝对位置 P..P+Lq-1
    #   <= 比较：key 位置 ≤ 自己的绝对位置 → True（可以看）
    #   这样第 0 行只能看到 0..P（前缀全部 + 尾巴第 0 个），第 1 行能看到 0..P+1，以此类推。
    #   这种"右下角对齐"的掩码布局在英文里叫 bottom-right mask。
    keep = (torch.arange(n_prefix + Lq, device=q.device)[None, :]
            <= torch.arange(Lq, device=q.device)[:, None] + n_prefix)
    # 调 PyTorch 官方的"缩放点积注意力"（内部是高度优化的 CUDA 核函数，很快）：
    #   F.scaled_dot_product_attention 期望的形状是 [batch, 头数, 长度, 每头维度]，
    #   而我们手里是 [长度, 头数, 每头维度]，
    #   所以先 transpose(0,1) 把"长度"和"头数"对调，再 [None] 加一个 batch 维。
    #   attn_mask=keep[None, None]：加两个维度变成 [1,1,Lq,P+Lq]，让掩码能广播到所有 batch 和头。
    #   enable_gqa=q.shape[1] != k.shape[1]：如果 Q 的头数 ≠ K 的头数，说明是 GQA
    #     （分组查询注意力：K/V 的头数比 Q 少，几个 Q 头共用一组 K/V，省显存），需要打开这个开关。
    o = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
        attn_mask=keep[None, None], enable_gqa=q.shape[1] != k.shape[1],
    )
    # 结果 o 形状是 [1, 头数, Lq, 每头维度]，再用 [0] 去掉 batch、transpose 换回来 → [Lq, 头数, 每头维度]
    return o[0].transpose(0, 1)


def tail_ar(model, codec_emb: torch.Tensor, pkv):
    """AR over the codec tail; returns the per-layer (K,V) over prefix+tail.

    `codec_emb` [T, 2048] (straight-through, differentiable).  RoPE positions P..P+T.
    """
    # 函数作用：把"尾巴"（head 选出来的 token + 一个 MUSIC_END）过一遍 AR，
    #   每一层都产出"前缀+尾巴"完整的 K/V，存起来给 NAR 用。
    #
    #   codec_emb [T, 2048]：head 输出的 token 向量（st_embed 的产物），
    #     T = 512。它是带梯度的 —— 梯度就是从这里一路传回 head 的。
    #   pkv：prefix_kv 的结果（前缀的 K/V 缓存，不带梯度）
    #
    #   RoPE 位置用 P..P+T（接着前缀往后数），这样和"整条序列一起算"时位置编号一致。
    bb = model.model
    dev = codec_emb.device
    # 取出 MUSIC_END 这个 token 的向量，形状 [1, 2048]。
    #   作用：告诉模型"这段音乐到此结束"，后面的 NAR 才知道该收尾。
    end = bb.embed_tokens(torch.tensor([MUSIC_END], device=dev))
    # 把 T 行 token 向量和 1 行 MUSIC_END 拼起来 → [T+1, 2048]，再 [None] 加 batch 维。
    #   .to(end.dtype)：统一精度（bf16）
    x = torch.cat((codec_emb.to(end.dtype), end), 0)[None]
    # Tt = T + 1（尾巴的总长度）
    Tt = x.shape[1]
    # P = 前缀长度（从缓存里第一层的 K 的长度读出来）
    P = pkv[0][0].shape[0]
    # 尾巴的 RoPE 位置表：从 P 开始，到 P+Tt-1
    cos, sin = bb.rotary_emb(torch.arange(P, P + Tt, device=dev)[None])
    # cache：收集每一层"前缀+尾巴"完整的 K/V
    cache = []
    # zip：把 24 层和 24 份缓存配对起来一起遍历。
    #   layer 是当前层；pk, pv 是前缀在这一层的 K 和 V
    for layer, (pk, pv) in zip(bb.layers, pkv):
        # 和 prefix_kv 里一样：归一化 + 投影出 Q/K/V（这次只对尾巴这几行算）
        q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
        # 把前缀的 K 和尾巴的 K 沿"长度"维拼起来 → [P+Tt, kv头数, 每头维度]
        #   （torch.cat 的第一个参数是要拼的张量，dim 默认是 0，即沿第 0 维）
        kk, vv = torch.cat((pk, k[0])), torch.cat((pv, v[0]))
        # 尾巴的注意力：能看到整个前缀 + 自己之前的尾巴（用上面那个带掩码的函数）
        h = ar_tail_attention(q[0], kk, vv, P)
        # 残差 + 输出投影（和 prefix_kv 里一样）
        x = x + layer.self_attn.o_proj(h.flatten(1)[None])
        # 残差 + 前馈网络
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        # 存下这一层完整的 K/V
        cache.append((kk, vv))
    # 返回 24 层 (K, V) 列表，K/V 的长度都是 P + T + 1
    return cache


def nar_velocity(model, cache, xt: torch.Tensor, t: float):
    """NAR velocity for a cached AR sequence. `xt` [T, 64] fp32, `t` in (0, 1).

    Matches `CachedNAR.velocity` / joint.py:279-298: NAR rows sit at RoPE
    Lq..Lq+N-1, the latent position embedding stays chunk-local 0..N-1.
    """
    # 函数作用：NAR 阶段 —— 拿着 AR 读出来的 K/V 缓存，预测"速度场"。
    #
    # 【先讲 flow matching（流匹配）是什么】
    #   目标：从一堆纯噪声出发，变成目标音频 latent。
    #   做法：定义一条"路" —— 在时刻 t（0→1），带噪的 latent 是
    #         xt = t·噪声 + (1-t)·真实latent
    #     t=0 时 xt 就是真实 latent；t=1 时 xt 是纯噪声。
    #   训练：让模型看着 xt 和 t，预测"沿着这条路往前走的速度"，
    #         正确答案是 噪声 - 真实latent（对 xt 求导就是这个）。
    #   这个"预测的速度"就是 velocity（v）。推理时反复"走"很多小步就能从噪声走到目标。
    #
    # 【参数】
    #   cache  tail_ar 的结果（AR 的 K/V，NAR 会去"查询"它）
    #   xt     [T, 64] 带噪 latent
    #   t      0~1 之间的时刻
    #
    # 【docstring 补充】结果和官方 CachedNAR.velocity、joint.py:279-298 一致：
    #   NAR 这些行在 RoPE 里的位置是 Lq..Lq+N-1（紧接在 AR 序列之后），
    #   但 latent 自己的位置编码仍然从 0..N-1 算（chunk 内局部编号）。
    bb = model.model
    dev = xt.device
    # N = T + 2：在 512 行 latent 前后各加 1 行（LATENT_START / LATENT_END 标记行）
    N = xt.shape[0] + 2
    # Lq = AR 序列的总长度（前缀 + 尾巴），从缓存里读
    Lq = cache[0][0].shape[0]
    # NAR 行的 RoPE 位置：从 Lq 接着往后排
    ncos, nsin = bb.rotary_emb(torch.arange(Lq, Lq + N, device=dev)[None])
    # latent 自己的位置编码（另一个可学习的表），位置从 0..N-1。
    #   .clamp(max=...) 是钳制：位置号不允许超过模型支持的最大帧数（防止越界查表）
    #   [None] 加 batch 维
    pe = model.latent_pos_embed(torch.arange(N, device=dev).clamp(max=model.config.max_latent_frames - 1))[None]
    # 时间 t 的编码。分两步：
    #   np.log(t / (1 - t))：t 的 logit（把 0~1 映射到 -∞~+∞，两头拉得更开）
    #   np.clip(..., -20, 20)：钳制在 ±20，防止 t 太接近 0 或 1 时爆炸
    # 然后交给 model._shift_t_value(...)（官方模型自带的方法）变成一个向量。
    sh = model._shift_t_value(float(np.clip(np.log(t / (1 - t)), -20, 20)), dev, model.vae2llm.weight.dtype)
    # vae2llm：把 64 维的 latent 变成 2048 维的向量（进大模型的"翻译器"）。
    #   F.pad(xt, (0, 0, 1, 1))：在帧维度的前后各补 1 行 0，
    #     变成 [T+2, 64]（对应 LATENT_START / LATENT_END 两行）
    #     参数 (0, 0, 1, 1) 意思是：最后一维左右各补 0，倒数第二维左右各补 1
    #   [None] 加 batch 维，转成 bf16
    h = model.vae2llm(F.pad(xt, (0, 0, 1, 1))[None].to(model.vae2llm.weight.dtype))
    # 加上"时间信息"和"位置信息"：
    #   sh.expand(N)：把时间向量复制 N 份（每行一份）
    #   pe：位置编码 [1, N, 2048]
    h = h + model.time_embedder(sh.expand(N))[None] + pe
    # 逐层过 NAR 的注意力。注意：NAR 用的是"另一套"权重
    #   （nar_self_attn / nar_mlp，和 AR 的 self_attn / mlp 是分开的）。
    for layer, (ak, av) in zip(bb.layers, cache):
        # 归一化 + 投影出 Q/K/V（这次是 NAR 那一套）
        q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(h), ncos, nsin)
        # 注意力：Q 是 NAR 的行，K/V 是 "AR 的缓存 + NAR 自己的 K/V" 拼起来。
        #   也就是 NAR 一边看 AR 读出来的东西，一边看自己内部的行。
        #   这里没有 causal=True —— NAR 是"非自回归"的，所有行同时算、互相都能看。
        a = nar_attention(q[0], torch.cat((ak, k[0])), torch.cat((av, v[0])))
        # 残差 + 输出投影
        h = h + layer.nar_self_attn.o_proj(a.flatten(1)[None])
        # 残差 + 前馈（NAR 那一套）
        h = h + layer.nar_mlp(layer.nar_pre_mlp_layernorm(h))
    # llm2vae：把 2048 维向量变回 64 维 latent（vae2llm 的反向）
    #   bb.norm(h)：最后的层归一化
    #   [0]：去掉 batch 维 → [T+2, 64]
    #   [1:-1]：切掉前后各 1 行（LATENT_START/END），只留中间 T 行 → [T, 64]
    #   这就是预测的速度场 v
    return model.llm2vae(bb.norm(h))[0, 1:-1]


def flow_loss(model, prefix_ids: torch.Tensor, codec_emb: torch.Tensor,
              x1: torch.Tensor, t: float, noise: torch.Tensor) -> torch.Tensor:
    """Flow-matching MSE against the true latent: xt = t*noise + (1-t)*x1, target = noise - x1."""
    # 【训练用的主损失函数】—— 把前面几个零件串起来：
    #   prefix_ids  文本前缀的 token 编号
    #   codec_emb   head 输出的 token 向量（带梯度）
    #   x1          [T, 64] 真实的 latent
    #   t           时间点
    #   noise       [T, 64] 随机噪声
    #
    #   第一步：prefix_kv 算前缀缓存（不算梯度），tail_ar 算尾巴（算梯度）
    cache = tail_ar(model, codec_emb, prefix_kv(model, prefix_ids))
    # 第二步：构造带噪 latent xt = t·噪声 + (1-t)·真实，让 NAR 预测速度
    v = nar_velocity(model, cache, t * noise + (1 - t) * x1, t)
    # 第三步：和正确答案（噪声 - 真实）比 MSE（均方误差，预测值减真实值，平方后取平均）。
    #   .float()：转成 32 位再算，避免 bf16 累加误差
    #   这个返回值是个标量，可以直接 .backward() 反向传播
    return F.mse_loss(v.float(), noise - x1)


def flow_loss_naive(model, prefix_ids: torch.Tensor, codec_emb: torch.Tensor,
                    x1: torch.Tensor, t: float, noise: torch.Tensor) -> torch.Tensor:
    """Reference: one causal AR pass over prefix+codec+MUSIC_END (joint.py:262-298). Selftest only."""
    # 【对拍用的"笨办法"参考实现】—— 只在 selftest 里用，训练时不用。
    #   它和 flow_loss 算的是同一个东西，区别只在做法：
    #     flow_loss       ：前缀 + 尾巴分开算（前缀用缓存），省一半算力
    #     flow_loss_naive ：把前缀和尾巴拼成一条长序列，一口气算完（社区版原做法）
    #   selftest 的 check c 会验证两者结果一致 —— 证明"拆分 + 缓存"没有引入误差。
    bb = model.model
    dev = prefix_ids.device
    # 前缀 token → 向量。[0] 去掉 batch 维 → [P, 2048]
    pre = bb.embed_tokens(prefix_ids[None])[0]
    # MUSIC_END 的向量
    end = bb.embed_tokens(torch.tensor([MUSIC_END], device=dev))
    # 三段拼成一条：前缀 + 尾巴 token + MUSIC_END → [P+T+1, 2048]，[None] 加 batch 维
    x = torch.cat((pre, codec_emb.to(pre.dtype), end), 0)[None]
    # 整条序列的长度
    Lq = x.shape[1]
    # RoPE 位置从 0 到 Lq-1（整条序列一起编号）
    cos, sin = bb.rotary_emb(torch.arange(Lq, device=dev)[None])
    cache = []
    # 逐层：这次 Q/K/V 都是整条序列
    for layer in bb.layers:
        q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
        cache.append((k[0], v[0]))
        # 标准因果注意力（Q 和 K 一样长，所以可以直接用官方的 causal=True）
        h = nar_attention(q[0], k[0], v[0], causal=True)
        x = x + layer.self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    # 后面和 flow_loss 完全一样
    v = nar_velocity(model, cache, t * noise + (1 - t) * x1, t)
    return F.mse_loss(v.float(), noise - x1)


# @torch.no_grad()：装饰器，整个函数体都在"不算梯度"下运行。
#   推理（预测）时用不上梯度，关掉能省显存、加速。
@torch.no_grad()
def predict(head: Tok, x: np.ndarray, dev: str = "cuda", win: int = WIN) -> np.ndarray:
    """Whole-track argmax tokens, 50% overlap, WIN//4 trimmed at the seams (joint.py:431-448)."""
    # 函数作用：对"整首歌"做预测，输出每个位置的 token 编号。
    #
    # 【为什么不能整首歌一次喂进去】
    #   head 是在 512 帧的窗口上训练的，位置编码也只有 512 个位置。
    #   歌比 512 帧长，所以要切成一段段 512 的窗口，分别预测，再拼起来。
    #
    # 【怎么切、怎么拼】（照社区版 joint.py:431-448）
    #   相邻窗口重叠 50%（步长 win/2 = 256）。
    #   为什么重叠：窗口边缘的位置"上下文不完整"，预测容易不准。
    #   所以每个窗口的两端各砍掉 win/4 = 128 帧不用，只用中间部分 —— 拼接处更可靠。
    # T = 整首歌的帧数
    T = len(x)
    # 准备输出数组，全 0，长度 T
    out = np.zeros(T, dtype=np.int64)
    # 所有窗口的起点：0, 256, 512, ...（步长 win//2），最后不超过 T-win。
    #   max(1, ...) 是防 T < win 时 range 为空（至少给一个起点 0）
    starts = list(range(0, max(1, T - win + 1), win // 2))
    # 如果最后一个窗口没覆盖到歌的结尾，补一个"贴着结尾"的窗口
    if starts[-1] + win < T:
        starts.append(max(0, T - win))
    # 逐个窗口预测
    for s0 in starts:
        # 切出这个窗口的特征（歌的结尾可能不足 win 长）
        xw = x[s0:s0 + win]
        n = len(xw)
        # 不足 win 就补 0 到 win 长（模型要求固定长度），记住真实长度 n
        if n < win:
            xw = np.pad(xw, ((0, win - n), (0, 0)))
        # autocast：在这个 with 块里自动用 bf16 算（更快更省显存）
        #   head(...) 输出 [1, win, 32768]；[0] 去掉 batch 维；
        #   [:n] 丢掉补的 0；.float() 转 32 位；argmax(-1) 每行取最大 → [n] 个编号；
        #   .cpu().numpy() 从显卡搬回 CPU 变成 numpy 数组
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = head(torch.tensor(xw[None], device=dev))[0, :n].float().argmax(-1).cpu().numpy()
        # 决定这个窗口的哪一段要写进输出（lo 到 hi）：
        #   第一个窗口（s0 == 0）左端不砍（歌的开头没有"更左的窗口"帮它兜底）
        #   其他窗口左端砍掉 win//4
        lo = s0 + (0 if s0 == 0 else win // 4)
        #   覆盖到歌结尾的窗口右端不砍，其他窗口右端砍掉 win//4
        hi = s0 + n - (0 if s0 + n >= T else win // 4)
        # 写入输出。pred 的下标是相对窗口的（0..n-1），
        #   所以要用 (lo - s0) 换算：输出的第 lo 帧 = 窗口的第 lo-s0 帧
        out[lo:hi] = pred[lo - s0:hi - s0]
    return out
