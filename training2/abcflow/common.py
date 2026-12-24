# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】
#   它是整个 abcflow 训练工程的"公共字典"，别的文件都要 import 它。
#   里面只有四类东西：
#     1) 路径：数据、特征、输出都放在哪块硬盘上（都在 /M101 这个大盘）
#     2) 常量：几个到处都会用到的数字（词表多大、窗口多长、维度多少……）
#     3) 两个小工具函数：
#          snapshot()  —— 找到本地已经下载好的模型目录
#          held()      —— 判断一首歌属于"训练集"还是"验证集"
#     4) load_ckpt()  —— 读权重文件的函数（原样照抄社区版，保证读法一模一样）
#
# 【建议的阅读顺序】
#   common.py（你在这里）→ data.py（怎么读数据）→ narflow.py（模型和损失）
#   → metrics.py（评估指标）→ train_abcflow.py（训练主程序）
#   → selftest_abcflow.py（开跑前的自检）→ 两个 probe（探索性实验）
# ══════════════════════════════════════════════════════════════════════════════
"""Shared paths, constants and checkpoint IO for the abcflow trainer.

`load_ckpt` is copied verbatim from the community release
`/M101/yue2/scripts/ckpt_io.py` so head checkpoints load exactly as they do there.
"""
# ↑ 这是 Python 的"模块文档字符串"（docstring）：写在文件最开头的字符串，
#   用来说明整个文件干什么。它是给人看的，程序运行时不会被执行。
#   注意：下面我加的所有 # 注释都只是给你看的，Python 会直接跳过，
#   所以注释再多也不会改变程序的行为。

# 让下面代码里的类型注解（-> str、: int 之类）延后求值。
# 好处：写注解时不用管"这个名字此刻定义了没有"，可以随便引用还没定义的东西。
from __future__ import annotations

# glob：按通配符（*、?）批量找文件，比如 "snapshots/*" 就是"该目录下所有东西"
import glob
# hashlib：算哈希值（把任意数据压成一个固定长度的数字/字符串），这里用来算 MD5
import hashlib
# os：和操作系统打交道（读环境变量、拼路径）
import os

# 设置环境变量 HF_HOME（huggingface 库的缓存目录），指向 /M101 大盘。
# setdefault 的意思是"如果外部没设过，才用我给的值"——不会覆盖别人已经设好的。
# 为什么要设：默认会写到 ~/.cache（系统盘，空间小），这里数据很大，必须放大盘。
os.environ.setdefault("HF_HOME", "/M101/yue2/hf")

# torch：PyTorch，深度学习框架。注意它必须放在 os.environ 那行之后 import，
# 因为 huggingface 相关的库在 import 时就会去读 HF_HOME。
import torch

# ── 路径 ──────────────────────────────────────────────────────────────────────
# 下面 5 行都是"路径变量"。写法统一是：
#   os.environ.get("环境变量名", "默认值")
# 意思是"先看环境变量有没有设；没设就用默认值"。
# 好处：换机器/换数据位置时不用改代码，export 一个环境变量就行。

# CORPUS：数据集根目录，里面每首歌一个子目录（子目录名就是 pid = 曲目编号）。
#   每首歌的子目录里有：request.json（歌词/风格）、prefix.npy（文本前缀 token）、
#   semantic.npy（语义 token）、latent.npy（音频 latent）等。
CORPUS = os.environ.get("ABCFLOW_CORPUS", "/M101/dataset/yue2-minted-corpus/tracks")
# FEATS：音频特征目录，每个 pid 对应一个 {pid}.npy，是 MERT 这个音频模型的中间层输出。
#   （MERT 可以理解成"把一段音频变成一串向量"的模型；我们只取它的第 20 层输出。）
FEATS = os.environ.get("ABCFLOW_FEATS", "/M101/yue2/tok/full/feats")
# WORK：工作目录，训练产生的所有东西（缓存、日志、权重）都写在这里。
WORK = os.environ.get("ABCFLOW_WORK", "/M101/yue2/abcflow")
# NBR_IDX / NBR_COS：两张"近邻表"，描述词表里每个 token 和它最像的 16 个 token。
#   NBR_IDX 存"是哪 16 个"（编号），NBR_COS 存"有多像"（余弦相似度）。
#   训练时用它做"软标签"：不只要求模型答对正确答案，还要求它别离正确答案的近邻太远。
NBR_IDX = os.environ.get("ABCFLOW_NBR_IDX", "/M101/yue2/tok/full/sem_nbr_idx.npy")
NBR_COS = os.environ.get("ABCFLOW_NBR_COS", "/M101/yue2/tok/full/sem_nbr_cos.npy")

# ── 关键数字（"几何形状"）──────────────────────────────────────────────────────
# 这一段是"我们要训练的那个小模型（head / 头）的尺寸"，必须和社区版 v9 权重一致，
# 否则权重加载会失败（形状对不上）。

# VOCAB：词表大小 = 32768。也就是 head 每次从 32768 个候选 token 里挑一个。
VOCAB = 32768
# WIN：窗口长度 = 512 帧。训练时不是整首歌一起喂，而是切 512 帧一段来喂。
#   一帧大概对应一小段音频（几十毫秒），512 帧就是几秒到十几秒的片段。
WIN = 512
# 下面这行一口气定义了三个常量（Python 支持这样写，等价于 D=512; L=8; H=8）：
#   D = 512   每个 token 的向量维度（hidden size）
#   L = 8     Transformer 的层数（8 层）
#   H = 8     注意力头数（把 512 维切成 8 份，每份 64 维，各自算注意力）
D, L, H = 512, 8, 8
# MERT_DIM：MERT 特征每一帧的维度 = 1024。也就是 head 的"输入宽度"。
MERT_DIM = 1024
# LATENT_DIM：音频 latent 的维度 = 64。这是最终要生成的东西的宽度（VAE 的压缩表示）。
LATENT_DIM = 64
# CONTEXT：模型一次最多能看的 token 数 = 24576。
#   训练时"文本前缀 + 512 帧窗口 + 一些收尾 token"的总长度不能超过它，
#   否则会越界（data.py 和 selftest 的 check h 都在检查这件事）。
CONTEXT = 24576


def snapshot(name: str) -> str:
    """First local snapshot of an m-a-p model (same selection rule as the community scripts)."""
    # 函数作用：给你一个模型名（比如 "YuE2-3B"），返回它在本地的权重目录路径。
    #
    # 参数 name: 模型名，类型 str（字符串）； -> str 表示返回一个字符串。
    # 做法：去 /M101/yue2/hf/hub/models--m-a-p--{name}/snapshots/ 下面找所有子目录。
    #   huggingface 缓存的结构是固定的：models--{组织}--{模型名}/snapshots/{哈希}/...
    #   一个模型可能下载过好几个版本（每个版本一个哈希命名的子目录）。
    matches = sorted(glob.glob(f"/M101/yue2/hf/hub/models--m-a-p--{name}/snapshots/*"))
    # f"..." 是"格式化字符串"：{name} 会被换成变量 name 的值。
    # glob.glob 返回匹配到的所有路径（一个列表）；sorted() 把它们按字典序排好，
    # 这样每次拿到的顺序都稳定，不会这次拿 A 下次拿 B。
    if not matches:
        # 如果列表是空的（not 空列表 为 True），说明本地没下载过这个模型 → 报错。
        # raise 的意思是"主动抛出异常"，程序会在这里停下并打印错误信息。
        raise FileNotFoundError(f"no local snapshot for m-a-p/{name}")
    # 返回第 0 个（排序后的第一个 = 最老的那版快照）。这是社区脚本的规则，这里保持一致。
    return matches[0]


def held(pid: str) -> bool:
    """Community 5% minted hold-out rule (joint.py:197) — kept identical so arms stay comparable."""
    # 函数作用：判断这首歌 pid 是不是"验证集（hold-out）"。返回 True/False。
    #
    # 怎么分：把 pid 这个字符串算一个 MD5 哈希，转成整数，除以 20 看余数。
    #   余数是 0 → 验证集（约 5%，因为 1/20 = 5%）；否则 → 训练集。
    # 为什么用哈希而不是随机抽：哈希是"确定性"的——同一首歌永远得到同一个结果，
    #   所以不管是今天跑还是明天跑、换机器跑，训练/验证的划分都完全一样，
    #   两组对照实验（off 组和 full 组）才能公平比较。
    #   注释里的 joint.py:197 是说"这个规则抄自社区代码 joint.py 的第 197 行"。
    #
    # 逐块拆开：
    #   pid.encode()            字符串 → 字节串（MD5 只能吃字节）
    #   hashlib.md5(...)        算出 MD5 对象
    #   .hexdigest()            拿到 32 位十六进制字符串，例如 "0a1b2c..."
    #   int(..., 16)            把十六进制字符串按 16 进制解析成一个超大整数
    #   % 20 == 0               除以 20 取余数，余数为 0 则为 True
    return int(hashlib.md5(pid.encode()).hexdigest(), 16) % 20 == 0


def load_ckpt(path, map_location="cpu"):
    """Copied verbatim from /M101/yue2/scripts/ckpt_io.py (community release)."""
    # 函数作用：读一个权重文件（checkpoint），返回字典。
    # 为什么要"照抄"社区版：权重文件有两种格式（.safetensors 和 .pt），
    #   而且里面可能混着 LoRA 权重。照抄同一份读法，才能保证读出来的结果
    #   和社区版一模一样，不会因为读取方式的差别导致结果对不上。
    # map_location="cpu"：默认先读到 CPU 内存（不占显卡），需要时再搬上显卡。
    #
    # 第一分支：文件名不是 .safetensors 结尾（比如是 .pt）→ 用 torch.load 整包读进来。
    # 注意这行把 if 和 return 写在同一行（Python 允许，但不太常见），中间用冒号隔开。
    # weights_only=False：允许反序列化任意 Python 对象（.pt 文件里可能存了配置等）。
    if not str(path).endswith(".safetensors"): return torch.load(path, map_location=map_location, weights_only=False)
    # 走到这里说明是 .safetensors 格式。这种格式更安全（不会执行代码），但读法特殊：
    #   load_file：把权重张量读成字典 {名字: 张量}
    #   safe_open：打开文件以便读"元数据"（metadata，存权重之外的附加信息）
    # 这一行同样把两个 import 挤在一行，用分号隔开。
    from safetensors.torch import load_file; from safetensors import safe_open
    # t：字典，key 是权重名（如 "layers.0.self_attn.q_proj.lora_A"），value 是张量。
    t=load_file(path, device=str(map_location))
    # 用 with 打开文件（with 保证用完自动关闭），读出元数据；如果是 None 就用空字典 {}。
    with safe_open(path, "pt") as f: meta=f.metadata() or {}
    # 检查里面有没有名字以 ".lora_A" 结尾的权重。有 → 这是个 LoRA 权重文件，走特殊整理逻辑。
    # （LoRA 是一种"只训练一小部分附加权重"的省显存技巧：每层多存 A、B 两个小矩阵。）
    if any(k.endswith(".lora_A") for k in t):
        # 下面这几行是在"整理"LoRA 权重的名字，让它们能和模型对上号。写法很紧凑，逐个拆：
        #
        # prefix：如果有 ".nar_self_attn." 这种名字，说明 LoRA 是加在 NAR 那套注意力上的，
        #   那就给模块名加前缀 "nar_"（因为模型里 NAR 的注意力叫 nar_self_attn，
        #   而 AR 的叫 self_attn）。没有的话 prefix 就是空字符串 ""。
        prefix="nar_" if any(".nar_self_attn." in k for k in t) else ""
        # layers：把 LoRA 覆盖了哪些层找出来。
        #   {int(k.split(".")[1]) for k in t if k.startswith("layers.")}
        #   —— 遍历所有 key，只看以 "layers." 开头的，取 key 用 "." 切开后的第 2 段
        #      （"layers.3.xxx" 切开是 ["layers","3","xxx"]，第 2 段是 "3"），
        #      转成整数放进集合（集合会自动去重），再 sorted 排好序。
        #   后面那个 lora=[] 是顺手定义一个空列表，准备往里放权重。
        layers=sorted({int(k.split(".")[1]) for k in t if k.startswith("layers.")}); lora=[]
        # 双层循环：每一层 × 该层的 7 个模块（_mods(prefix) 给出 7 对 (模块名, 投影名)），
        #   按模型期望的固定顺序，把 A、B 两个矩阵依次追加进 lora 列表。
        #   注意变量名是 L_（带下划线），为了不和上面 common.py 里的常量 L（层数）撞名。
        #   +=[a, b] 是"把列表 a、b 里的元素一个个追加进去"。
        for L_ in layers:
            for blk,proj in _mods(prefix): lora+=[t[f"layers.{L_}.{blk}.{proj}.lora_A"], t[f"layers.{L_}.{blk}.{proj}.lora_B"]]
        # out：整理好的返回字典。两个 key：
        #   "lora"：上面按顺序排好的 A/B 矩阵列表
        #   "rank"：LoRA 的秩（r）。优先从元数据读；元数据里没有就数第一个矩阵的行数。
        out={"lora":lora, "rank":int(meta.get("rank", lora[0].shape[0]))}
        # 如果 prefix 非空（说明是 NAR 的 LoRA），还要额外整理两个"输入输出转换层"的权重：
        #   vae2llm（把音频 latent 转成语言模型的向量）和 llm2vae（反过来）。
        #   写法是"字典推导式套字典推导式"：
        #     外层：对 m ∈ ("vae2llm", "llm2vae") 各自生成一个条目
        #     内层：遍历 t 里所有以 m+"." 开头的 key，把前缀去掉后作为新 key
        #   k.split(".",1)[1] 的 1 表示"只切第一刀"，这样后面剩下的部分整体保留。
        if prefix: out["io"]={m:{k.split(".",1)[1]:v for k,v in t.items() if k.startswith(m+".")} for m in ("vae2llm","llm2vae")}
        return out
    # 走到这里说明：不是 LoRA，就是一包普通权重。直接返回：
    #   "model"：权重字典本身
    #   "cfg"：一个小配置，其中 instnorm 表示"这份权重训练时有没有做逐曲归一化"。
    #     做法：在元数据的 "input" 字段（一个字符串）里找 "instnorm=true"，
    #     找到返回 True（>=0 表示位置），找不到返回 False（-1）。
    return {"model":t, "cfg":{"instnorm": meta.get("input","").find("instnorm=true")>=0}}


def _mods(prefix):
    # 函数作用：生成 LoRA 权重名字的"模块清单"，返回 7 对 (模块名, 投影名)。
    # 名字以下划线开头（_mods）表示"这是本文件内部用的小工具，外面一般不直接调"。
    #
    # 一个 Transformer 层里有两大部分需要 LoRA：
    #   注意力部分 self_attn：4 个矩阵 q_proj / k_proj / v_proj / o_proj
    #   前馈部分 mlp：        3 个矩阵 gate_proj / up_proj / down_proj
    # prefix 是为了区分 AR 的注意力（self_attn）和 NAR 的注意力（nar_self_attn），
    #   NAR 时传入 prefix="nar_"，拼出来就是 "nar_self_attn" / "nar_mlp"。
    #
    # 写法是"两个列表推导式相加"：前半段生成 4 对，后半段生成 3 对，+ 号把两个列表接起来。
    # 每一项是元组 (f"{prefix}self_attn", "q_proj") 这种形式。
    return [(f"{prefix}self_attn",n) for n in ("q_proj","k_proj","v_proj","o_proj")]+[(f"{prefix}mlp",n) for n in ("gate_proj","up_proj","down_proj")]
