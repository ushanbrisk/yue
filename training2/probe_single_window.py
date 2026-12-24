# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】
#   又一个"探针实验"。上一个脚本（probe_conditioning.py）是**测量**，不训练；
#   这个脚本是**真的训练**——但只在一个窗口上训练，目的不是训出好模型，
#   而是回答一个问题：
#
#       "只靠 flow loss（不管 token 猜得准不准），head 会不会学坏？"
#
#   【为什么这是个问题】
#     训练 head 时有两股力量：
#       ① flow loss  ：把 head 猜的 token 喂给 NAR，希望 NAR 重建出的声音像原声。
#                      （只关心"对 NAR 有用"，不关心 token 本身对不对）
#       ② CE loss    ：直接要求 head 猜的 token 等于标准答案。
#     正常训练两股力量一起用。但我们想知道：如果只有 ① 会怎样？
#     猜想：head 可能会"偷懒"——不再逐帧猜对 token，而是找出某种"歪招"
#     （比如不管什么帧都输出同一个 token），让 NAR 照样能重建声音。
#     这种情况下 flow loss 会下降，但 top1 准确率会掉、token 种类会变少。
#     这就是"只优化 flow loss 不够，必须加 CE loss"的证据。
#
#   【这个脚本怎么做的】
#     1) 先在一个窗口上，测 4 种 token 喂给 NAR 的 flow loss：
#        head 猜的 / 标准答案 / 随机 / 全零 —— 看看起点在哪、上下限在哪。
#     2) 然后用 3 个不同的学习率，**只**用 flow loss 训练 head，
#        每种学习率都从同一个初始权重重新开始（互不影响），打印 loss 曲线、
#        top1 准确率、以及"有多少帧的 token 变了"。
#
#   【怎么读结果】
#     · 第一行：oracle 的 loss 应该最低（标准答案最好用），
#       random / zero 最高（没信息），head 在中间。
#     · 后面每条曲线：如果 loss 降了但 top1 掉下去 / 变动的 token 很少，
#       说明 head 在"走捷径"，印证上面的猜想。
#
#   【跑法】在 YuE 仓库根目录：python training2/probe_single_window.py （约 2.5 分钟）
# ══════════════════════════════════════════════════════════════════════════════
"""What does flow-loss-only optimisation do to a single window?  (FINDINGS.md §2.1)

    python training2/probe_single_window.py     # ~2.5 min

Prints the flow MSE of head / oracle / random / zero-emb tokens on one window at
t=0.5, then flow-loss-only curves at three learning rates.  The head is reloaded
between curves, so they are independent.
"""
# ↑ 英文 docstring 翻译：
#   "只优化 flow loss，在一个窗口上会把 head 变成什么样？"（对应 FINDINGS.md 第 2.1 节）
#
#       python training2/probe_single_window.py     # 约 2.5 分钟
#
#   先在一个窗口上、t=0.5 时，打印 head / oracle / random / 全零向量
#   这四种 token 各自的 flow 均方误差；
#   然后打印三条"只用 flow loss 训练"的曲线（三个不同的学习率）。
#   每条曲线之间 head 都被重新加载回初始权重，所以三条曲线互相独立。

# torch：PyTorch
import torch

# CODEC_OFFSET：音频 codec 的 token 在大模型词表里的起始编号
from yue2.protocol import CODEC_OFFSET

# 从 abcflow 包里拿东西：
#   common.py  ：VOCAB 词表大小、WIN 一个窗口多少帧、WORK 工作目录
#   data.py    ：Prefixes 前缀构造器、build_index 建语料索引、
#                feat_window 取 MERT 特征、latent_window 取音频 latent、
#                load_stats 读归一化统计量、sem_window 取标准答案 token
from abcflow.common import VOCAB, WIN, WORK
from abcflow.data import Prefixes, build_index, feat_window, latent_window, load_stats, sem_window
#   narflow.py ：flow_loss 算流匹配损失、load_head 读 head 权重、
#                load_model 读大模型、st_embed 把"取最大值的查表"变成可求导的操作
from abcflow.narflow import flow_loss, load_head, load_model, st_embed

# INIT：head 的初始权重文件（每条曲线都从这个文件重新开始）
INIT = "/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors"
# dev：跑在 GPU 上
dev = "cuda"
# build_index：扫描语料目录，建 {曲目编号: Track} 的字典；verbose=False 不打印进度
index = build_index(verbose=False)
# load_model：加载冻结的大模型 + tokenizer
model, tok = load_model(dev)
# Prefixes：前缀工厂，prefixes.get(pid, "full") 拿到完整前缀的 token 列表
prefixes = Prefixes(tok)
# load_stats：读取每首曲子的归一化统计量
stats = load_stats(index, f"{WORK}/cache/instnorm_stats.npz")
# pid：挑一首曲子做实验。sorted(index)[1234] = 排序后的第 1235 首（固定挑一首，便于复现）。
#   【注意】这里没有检查它是不是验证集，随便挑一首。
pid = sorted(index)[1234]
# T = WIN = 512：窗口长度（帧数）。这里只用一个窗口，所以 T 就是整段的长度。
T = WIN
# ids：这首曲子的完整前缀（歌词 + 曲风 + ABC），转成 GPU 上的张量。
#   它是 NAR 的"文字条件"。
ids = torch.tensor(prefixes.get(pid, "full"), device=dev)
# x：head 的输入 —— 这一个窗口的 MERT 特征。
#   feat_window(pid, 0, T, stats)：从位置 0 开始取 T 帧，并做归一化；
#   [None] 加一个 batch 维（模型要求第一维是 batch）→ [1, T, 特征维]
x = torch.tensor(feat_window(pid, 0, T, stats)[None], device=dev)
# z：这段窗口对应的音频 latent（flow matching 的"干净目标"），形状 [T, 64]
z = torch.tensor(latent_window(pid, 0, T), device=dev)
# y：这段窗口的标准答案 token（oracle），形状 [T]
y = torch.tensor(sem_window(pid, 0, T), device=dev)
# noise：固定的一份随机噪声（形状 [T, 64]）。
#   manual_seed(5) 固定种子 → 每次跑结果完全一样。
#   为什么要固定：三条学习率曲线要在**完全相同**的起点上比较，噪声也必须一样。
noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(5)).to(dev)
# ecodec：音频 token 编号 → 2048 维向量 的查表（从大模型词向量表里切出来的那一段）。
#   形状 [VOCAB, 2048]。ecodec[token编号] 得到那个 token 的向量。
ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]

# ── 第一部分：不训练，只测 4 种 token 的 flow loss ────────────────────────────
# load_head：读入初始权重；.eval() 切到推理模式
head = load_head(INIT, dev).eval()
# no_grad：下面只是测量，不需要梯度
with torch.no_grad():
    # autocast：让矩阵运算走 bf16，更快更省显存
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # lg：head 的打分，[1, T, VOCAB]；[0] 去掉 batch 维 → [T, VOCAB]
        lg = head(x)[0]
    # idx：每个帧 head 猜的 token 编号（打分最大的那个）。
    #   .float() 先转 fp32（bf16 直接比较不稳）；.argmax(-1) 沿最后一维取最大值下标 → [T]
    idx = lg.float().argmax(-1)
    # top1：head 猜对的比例（0~1）。
    #   (idx == y) 逐帧比较 → True/False；.float() → 1.0/0.0；.mean() 平均；.item() 变 Python 数字
    top1 = (idx == y).float().mean().item()
    # l_head：用 head 猜的 token 喂 NAR 得到的 flow loss。
    #   flow_loss(大模型, 前缀, token向量, 干净latent, t=0.5, 噪声)；
    #   .item() 把 0 维张量变成 Python 数字。
    l_head = flow_loss(model, ids, ecodec[idx], z, 0.5, noise).item()
    # l_oracle：用标准答案 token 喂 NAR 的 flow loss —— 理论上的"最好情况"
    l_oracle = flow_loss(model, ids, ecodec[y], z, 0.5, noise).item()
    # l_rand：用随机 token 喂 NAR 的 flow loss —— 理论上的"最差情况"
    #   torch.randint(0, VOCAB, (T,), device=dev) 随机抽 T 个 token 编号
    l_rand = flow_loss(model, ids, ecodec[torch.randint(0, VOCAB, (T,), device=dev)], z, 0.5, noise).item()
    # l_zero：喂全零向量（等于"完全不告诉 NAR 这段的 token"）
    l_zero = flow_loss(model, ids, torch.zeros(T, 2048, device=dev, dtype=ecodec.dtype), z, 0.5, noise).item()
# 打印这 4 个数 + top1 准确率。
#   :.4f 保留 4 位小数；:.3f 保留 3 位小数；flush=True 立刻输出
print(f"window {pid} t=0.5: head {l_head:.4f} (top1 {top1:.3f}) oracle {l_oracle:.4f} "
      f"random {l_rand:.4f} zero-emb {l_zero:.4f}", flush=True)

# ── 第二部分：只用 flow loss 训练 head，三个学习率各跑一条曲线 ────────────────
# 三组 (学习率, 训练步数)：学习率越大，步数给得越少（总共算的量差不多）。
#   (1e-4, 100)  小学习率跑 100 步
#   (3e-4,  60)  中学习率跑 60 步
#   (1e-3,  40)  大学习率跑 40 步
for lr, steps in ((1e-4, 100), (3e-4, 60), (1e-3, 40)):
    # 每次都重新读回初始权重 —— 这样三条曲线互相独立，不会互相污染。
    #   （如果沿用上一条曲线的结果，就成了"接着训练"，没法比较学习率的影响了。）
    head = load_head(INIT, dev).eval()
    # 优化器：AdamW。
    #   lr=lr      学习率
    #   weight_decay=0.05  权重衰减（轻微地把权重往 0 拉，防止过拟合）
    #   betas=(0.9, 0.95)  Adam 的两个动量系数（0.95 比默认的 0.999 更"不记仇"，适合大模型）
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    # curve：记录每一步的 loss；first：第一步时 head 猜的 token（留着最后比较"变了多少"）
    curve, first = [], None
    # 训练 steps 步
    for i in range(steps):
        # autocast：前向用 bf16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # lg：head 这一步的打分，[T, VOCAB]
            lg = head(x)[0]
        # emb, idx = st_embed(lg, ecodec)：
        #   这一步是整个实验的**关键技巧**。
        #   我们想让"head 猜的 token 向量"能反向传播回 head，但"取最大值"这个动作
        #   本身不可导（选哪个就是哪个，没有"梯度"可言）。
        #   st_embed 用"直通估计器"（straight-through）绕过：
        #     前向：用 argmax 选出的那个 token 的**真实**向量（和推理时一模一样）
        #     反向：假装梯度可以直接穿过 argmax，原样传给打分 lg
        #   返回 (emb 送进 NAR 的向量, idx 选中的 token 编号)
        emb, idx = st_embed(lg, ecodec)
        # 只在第一步记一下 head 原本猜的 token，用来最后统计"有多少帧变了"
        if first is None:
            first = idx
        # loss：**只有** flow loss（没有 CE loss）—— 这就是实验条件
        #   用 head 猜出的 emb 喂 NAR，t 固定 0.5，噪声也固定。
        #   因为噪声和 t 都固定，这个 loss 的下降只可能来自 head 猜的 token 变了。
        loss = flow_loss(model, ids, emb, z, 0.5, noise)
        # 清空上一步残留的梯度。set_to_none=True = 直接置空而不是填 0（更快、更省显存）
        opt.zero_grad(set_to_none=True)
        # 反向传播：算出 loss 对 head 每个参数的梯度
        loss.backward()
        # 优化器走一步：按梯度更新 head 的参数
        opt.step()
        # 记下这一步的 loss
        curve.append(loss.item())
        # 每 10 步打印一次进度。i % 10 == 9 意思是"i 是 9, 19, 29..."（第 10、20、30 步）。
        #   {i+1:3d} 右对齐占 3 格；{(idx == y)...:.3f} 当前的 top1 准确率。
        if i % 10 == 9:
            print(f"  lr {lr:g} step {i + 1:3d} loss {loss.item():.4f} "
                  f"top1 {(idx == y).float().mean().item():.3f}", flush=True)
    # 曲线跑完，打印一条总结：
    #   curve[0] → curve[-1]        loss 从多少降到多少
    #   ({curve[-1]}/{curve[0]:.3f}x) 降到了原来的百分之几
    #   min(curve)                   整条曲线的最低点
    #   top1 -> ...                  最终的 top1 准确率（看它是升了还是掉了）
    #   {变了多少}/{T}                和第一步相比，有多少帧的 token 变了
    #     (idx != first) 逐帧比较"现在的 token ≠ 最初的 token" → True/False；
    #     .sum() 数出 True 的个数；int(...) 变整数。
    #     如果这个数很小但 loss 降了很多 → head 找到了"改动极少数帧就能骗过 NAR"的捷径。
    #   {lr:g} 用 g 格式（自动选最简写法，比如 0.0001 写成 0.0001，1e-04 写成 0.0001）
    print(f"lr {lr:g}: {curve[0]:.4f} -> {curve[-1]:.4f} ({curve[-1] / curve[0]:.3f}x in {steps} steps, "
          f"min {min(curve):.4f}), top1 -> {(idx == y).float().mean().item():.3f}, "
          f"{int((idx != first).sum())}/{T} argmax tokens changed", flush=True)
