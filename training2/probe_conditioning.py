# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】
#   一个"探针实验"（probe = 探针）：想搞清楚**冻结的 NAR 到底听谁的**——
#   是听 AR 阶段给出的 token，还是听前面那段文字前缀（prefix）？
#
#   【先回忆两段模型分别干什么】
#     AR（自回归）    根据"前缀文字 + 已经写出的 token"，预测下一个 token，一个接一个往下写。
#     NAR（非自回归） 不一个个写，而是把一整段 token 一起"去噪"成声音（flow matching）。
#   我们训练时用一个小的 head 模型去模仿 AR 的输出（这样就不必每次都跑那个 3B 大模型）。
#   于是自然会问：
#     · head 猜错 token 时，NAR 会不会崩？
#     · 前缀里有没有 ABC 乐谱，NAR 在乎吗？
#   这个脚本不训练任何东西，只做测量：用 5 种前缀 × 4 种 token 喂给 NAR，
#   看它的 flow loss（越小越好）各自是多少。
#
#   【怎么读这个脚本】
#     1) 顶部 docstring（下面有中文翻译）列出了 5 种前缀和 4 种 token。
#     2) arms_of()：怎么造出这 5 种前缀。
#     3) 最下面的大循环：曲目 → 窗口 → 前缀 → token 种类 → t，每次算一个 loss 存进 acc。
#     4) 最后打印一张表。
#
#   【怎么读结果】
#     数字 = flow loss（越小 = NAR 越"顺手"，预测越准）。
#     三个最有信息量的对比：
#       ① 同一行里 oracle < head < random/zero  → NAR 确实吃 token 的质量。
#       ② 同一列里 off / full / shift / pad / noabc 差别大 → NAR 也吃前缀内容。
#       ③ 如果 shift/pad/noabc 和 full 几乎一样 → NAR 其实没在读 ABC 的**内容**
#          （只在乎长度或指令文字），这是个值得写进 FINDINGS.md 的发现。
#
#   【跑法】在 YuE 仓库根目录下：python training2/probe_conditioning.py （约 70 秒）
# ══════════════════════════════════════════════════════════════════════════════
"""How much does the frozen NAR lean on the AR tokens vs the prefix?

Produces the table in FINDINGS.md §1 (run from the YuE repo root, ~70 s):

    python training2/probe_conditioning.py

Arms (4 val tracks x 3 eval windows, t in (0.2, 0.5, 0.8)):
  off    community conditioning (empty ABC block, cot="off" instruction)
  full   corpus prefix (lyrics + genres + ABC)
  shift  full with the ABC block circularly shifted by half (content scrambled, length kept)
  pad    full with the ABC block replaced by the same number of newline tokens (no content)
  noabc  full with the ABC block deleted (content gone, instruction text kept)
Token conditions: oracle / head / random / zero.
"""
# ↑ 英文 docstring 翻译：
#   冻结的 NAR 到底有多依赖 AR 的 token？又有多依赖前缀？
#
#   生成 FINDINGS.md 第 1 节里的那张表（在 YuE 仓库根目录跑，约 70 秒）：
#       python training2/probe_conditioning.py
#
#   五种前缀（arm = "实验臂"，就是"一组配置"的意思），
#   每种都在 4 首验证曲目 × 3 个评估窗口、t 取 (0.2, 0.5, 0.8) 上测量：
#     off    社区版做法：ABC 那一段是空的，指令文字写 cot="off"
#     full   语料里的完整前缀（歌词 + 曲风 + ABC 乐谱）
#     shift  把 full 里的 ABC 那一段"循环平移一半"——内容被打乱了，但长度不变
#     pad    把 ABC 那一段换成同样多的换行符——长度不变，但没有任何内容
#     noabc  直接把 ABC 那一段删掉——内容没了，周围的指令文字还在
#   四种 token 情况：oracle / head / random / zero
#
#   【四个 token 名词解释】
#     oracle  "标准答案"——直接用数据里真实的 token（相当于 AR 老师亲自给的答案）
#     head    我们那个小模型 head 自己猜出来的 token
#     random  完全随机的 token（对照组：乱猜的下限）
#     zero    全零向量（相当于"什么都不告诉 NAR"的对照组）

# torch：PyTorch
import torch
# torch.nn.functional：常用的损失函数等，这里只用了 F.mse_loss（均方误差）
import torch.nn.functional as F

# 从 yue2.protocol 里拿三个"协议常量"：
#   ABC_START / ABC_END  ABC 乐谱段在 token 序列里的"开始/结束"标记
#   CODEC_OFFSET         音频 codec 的 token 在词表里的起始编号
from yue2.protocol import ABC_END, ABC_START, CODEC_OFFSET

# 从我们自己的 abcflow 包里拿东西：
#   common.py：VOCAB 词表大小、WIN 一个窗口多少帧、WORK 工作目录、held 判断是否验证集
#   data.py  ：Prefixes 前缀构造器、build_index 扫描语料建索引、
#              eval_windows 挑评估窗口、feat_window 取 MERT 特征、
#              latent_window 取音频 latent、load_stats 读归一化统计量、
#              sem_window 取标准答案 token、shift_abc 把 ABC 段平移打乱
from abcflow.common import VOCAB, WIN, WORK, held
from abcflow.data import (Prefixes, build_index, eval_windows, feat_window, latent_window,
                          load_stats, sem_window, shift_abc)
#   narflow.py：load_head 读 head 权重、load_model 读大模型、
#               nar_velocity 算 NAR 的速度场、prefix_kv 预先算好前缀的 K/V 缓存、
#               tail_ar 在缓存之上算"尾部"那段的 K/V
from abcflow.narflow import load_head, load_model, nar_velocity, prefix_kv, tail_ar

# INIT：head 的初始权重文件（预训练好的那个 checkpoint）
INIT = "/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors"
# TS：三个"加噪程度"t。flow matching 里 t 越大 = 噪声越多、离干净结果越远。
#   0.2 几乎干净（容易），0.8 快全是噪声（难）。
TS = (0.2, 0.5, 0.8)
# FILLER = 198：换行符 "\n" 的 token 编号。pad 那一组用它来"凑长度"。
FILLER = 198  # "\n"
# dev：跑在 GPU 上
dev = "cuda"
# build_index：扫描语料目录，建一个 {曲目编号: Track} 的字典。verbose=False = 不打印进度。
index = build_index(verbose=False)
# load_model：加载冻结的大模型（AR backbone + NAR）和它的 tokenizer。
#   返回 (model, tok)
model, tok = load_model(dev)
# Prefixes：把 tokenizer 传进去，造一个"前缀工厂"，
#   之后 prefixes.get(曲目编号, "off"/"full") 就能拿到对应的 token 列表。
prefixes = Prefixes(tok)
# load_stats：读取每首曲子预先算好的归一化统计量（均值/方差），
#   存放在 WORK/cache/instnorm_stats.npz。feat_window 要用它做归一化。
stats = load_stats(index, f"{WORK}/cache/instnorm_stats.npz")
# load_head：按 INIT 这个路径把 head 权重读进来；.eval() 切到"推理模式"
#   （关掉 dropout 等只在训练时才需要的行为）。
head = load_head(INIT, dev).eval()
# ecodec：把"音频 token 编号"翻译成"向量"的那张表。
#   model.model.embed_tokens.weight 是大模型的词向量表（每一行是一个 token 的向量）；
#   [CODEC_OFFSET : CODEC_OFFSET + VOCAB] 这段切片正好是 32768 个音频 token 的那部分。
#   形状 [VOCAB, 2048]。ecodec[token编号] → 该 token 的 2048 维向量。
ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]


# ── 造出 5 种前缀 ────────────────────────────────────────────────────────────
def arms_of(pid: str) -> dict[str, list[int]]:
    # 函数作用：给定一首曲子的编号 pid，返回 5 种前缀（key = 名字，value = token 列表）。
    #   注意这 5 个 key 就是 docstring 里的 5 个 arm。
    #
    #   full：完整前缀（歌词 + 曲风 + ABC 乐谱）
    full = prefixes.get(pid, "full")
    # i, j：ABC 段在 full 里的起止位置。
    #   .index(ABC_START) 找到开始标记的下标 i；.index(ABC_END) 找到结束标记的下标 j。
    #   所以 full[i] 是开始标记本身，full[i+1 : j] 是 ABC 的正文，full[j] 是结束标记。
    i, j = full.index(ABC_START), full.index(ABC_END)
    # 返回一个字典，5 个 key 对应 5 种前缀：
    return {
        # off：社区版做法，没有 ABC 内容
        "off": prefixes.get(pid, "off"),
        # full：原封不动的完整前缀
        "full": full,
        # shift：把 ABC 正文循环平移一半 —— 内容变成"乱序"，但总长度不变。
        #   用来回答："NAR 是真的在读 ABC 的内容，还是只数它有多长？"
        "shift": shift_abc(full),
        # pad：保留开始标记 full[:i+1]，然后把 ABC 正文换成 (j-i-1) 个换行符，
        #   再接上结束标记及之后的部分 full[j:]。
        #   长度和 full 完全一样，但内容是"空"的。
        "pad": full[:i + 1] + [FILLER] * (j - i - 1) + full[j:],
        # noabc：保留开始标记，然后把整个 ABC 正文（连同结束标记）删掉。
        #   比 pad 更狠：连长度都变短了。
        "noabc": full[:i + 1] + full[j:],
    }


# ── 选验证集曲目 ─────────────────────────────────────────────────────────────
# val：验证集里挑前 4 首曲子。
#   sorted(index) 把曲目编号排序（排序是为了每次跑结果一致、可复现）；
#   held(p) 判断这首是不是验证集（按编号的哈希划分）；[:4] 只取前 4 个。
val = [index[p] for p in sorted(index) if held(p)][:4]
# acc：存所有测量结果的"大账本"。
#   key 是一个三元组 (前缀名, token 名, t)，value 是一个 list，
#   每次测出一个 loss 就 append 进去。最后对每个 key 求平均。
acc: dict[tuple[str, str, float], list[float]] = {}
# top1s：记录 head 在每个窗口上的 top1 准确率（顺便看看 head 猜得准不准）
top1s = []
# torch.no_grad()：整个大循环都不需要求梯度（只做测量，不训练），关掉可以省显存、提速。
with torch.no_grad():
    # 第一层循环：遍历 4 首验证曲目
    for tr in val:
        # pkv：为这首曲子的 5 种前缀，**预先**算好 K/V 缓存。
        #   字典推导式：{前缀名: 该前缀的 K/V 缓存}。
        #   torch.tensor(ids, device=dev) 把 token 列表搬到 GPU。
        #   为什么要预先算、而且每种前缀各算一次：K/V 缓存在下面所有窗口、所有 token
        #   组合里都要复用，算一次省下大量重复计算。
        pkv = {k: prefix_kv(model, torch.tensor(ids, device=dev)) for k, ids in arms_of(tr.pid).items()}
        # 第二层循环：遍历这首曲子的评估窗口。
        #   eval_windows(tr, WIN) 返回若干个窗口起点 s；enumerate 同时给出序号 i。
        for i, s in enumerate(eval_windows(tr, WIN)):
            # x：MERT 特征（head 的输入）。
            #   feat_window(pid, 起点 s, 长度 WIN, 统计量) 取出一段特征；
            #   [None] 在最前面加一个"batch 维"（形状变成 [1, WIN, 特征维]），
            #   因为模型要求输入的第一维是 batch。
            x = torch.tensor(feat_window(tr.pid, s, WIN, stats)[None], device=dev)
            # autocast：自动混合精度，让矩阵运算用 bf16（更快、更省显存），
            #   数值敏感的部分仍用 fp32。
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # idx：head 猜出来的 token 编号。
                #   head(x) 输出 [1, WIN, VOCAB] 的打分；[0] 去掉 batch 维 → [WIN, VOCAB]；
                #   .float() 转 fp32（bf16 直接 argmax 不稳）；.argmax(-1) 沿最后一维取最大值的下标
                #   → [WIN] 个 token 编号。
                idx = head(x)[0].float().argmax(-1)
            # y：标准答案 token（oracle），从数据里直接读。
            y = torch.tensor(sem_window(tr.pid, s, WIN), device=dev)
            # top1s：这次 head 猜对的比例。
            #   (idx == y) 逐帧比较 → True/False；.float() 变成 1.0/0.0；
            #   .mean() 求平均 = 准确率；.item() 变成 Python 数字。
            top1s.append((idx == y).float().mean().item())
            # x1：这段窗口对应的音频 latent（flow matching 的"干净目标"）。
            #   形状 [WIN, 64]（每个帧 64 维）。
            x1 = torch.tensor(latent_window(tr.pid, s, WIN), device=dev)
            # noise：一份固定的随机噪声。
            #   torch.Generator(device="cpu").manual_seed(123 + i) 固定随机种子，
            #   这样每次跑出来的数完全一样（可复现）；种子里加 i 是让不同窗口噪声不同。
            #   .to(dev) 把噪声搬到 GPU。
            noise = torch.randn(WIN, 64, generator=torch.Generator(device="cpu").manual_seed(123 + i)).to(dev)
            # embs：4 种"喂给 NAR 的 token 向量"，都是 [WIN, 2048]：
            embs = {"oracle": ecodec[y], "head": ecodec[idx],
                    # random：完全随机的 token 编号（0 ~ VOCAB-1）去查表
                    "random": ecodec[torch.randint(0, VOCAB, (WIN,), device=dev)],
                    # zero：全零向量，相当于"不给任何 token 信息"
                    "zero": torch.zeros(WIN, 2048, device=dev, dtype=ecodec.dtype)}
            # 第三层循环：遍历 5 种前缀。cache_kv 是该前缀预先算好的 K/V。
            for arm, cache_kv in pkv.items():
                # 第四层循环：遍历 4 种 token 向量
                for name, e in embs.items():
                    # cache = tail_ar(...)：在"前缀的 K/V 缓存"之上，
                    #   接着把这 WIN 个 token 向量 e 也算进 K/V 里，得到一个完整的缓存。
                    #   之后 NAR 只要拿着这个缓存就能算速度场，不用重跑前缀。
                    cache = tail_ar(model, e, cache_kv)
                    # 第五层循环：3 个加噪程度 t
                    for t in TS:
                        # v：NAR 预测的"速度场"（flow matching 里模型要学的东西）。
                        #   第二个参数 t*noise + (1-t)*x1 是"加噪后的 latent"：
                        #     t 越大噪声占比越多；t=0 时就是干净的 x1。
                        #   第三个参数 t 告诉模型"现在噪声占多少"，让它知道自己在哪一步。
                        #   .float() 转回 fp32 再算 loss（bf16 精度不够）。
                        v = nar_velocity(model, cache, t * noise + (1 - t) * x1, t).float()
                        # 记录这次损失。
                        #   目标速度 = noise - x1（从"加噪状态"指向"噪声方向"的速度）；
                        #   F.mse_loss(v, noise - x1) = v 和目标差的平方的平均值；
                        #   .item() 变 Python 数字。
                        #   acc.setdefault(key, [])：如果这个 key 还没出现过就放一个空 list，
                        #   然后 .append(...) 往里加一个数。
                        acc.setdefault((arm, name, t), []).append(F.mse_loss(v, noise - x1).item())
                    # del cache：手动丢掉这个缓存，让显存尽快释放
                    del cache
        # 这首曲子处理完了：丢掉它的 5 个前缀缓存
        del pkv
        # empty_cache()：把 PyTorch 缓存的空闲显存还给显卡（否则显存会越占越多）
        torch.cuda.empty_cache()

# n：一共测了多少个窗口（每首曲子 3 个 × 4 首 = 12）
n = len(top1s)
# 打印第一行：窗口数、曲目数、head 的平均 top1 准确率。
#   sum(top1s)/n 是所有窗口准确率的平均；:.3f 保留 3 位小数。
#   flush=True 表示立刻输出（不攒在缓冲区里），跑得久时能及时看到进度。
print(f"{n} windows from {len(val)} val tracks, head top1 {sum(top1s) / n:.3f}", flush=True)
# 打印表头。
#   {'arm':6s} 表示把 "arm" 这个字符串左对齐、占 6 格；
#   后面 " ".join(...) 把 "t=0.2  " 这样的列名用空格拼起来。
print(f"{'arm':6s} {'tokens':7s} " + " ".join(f"t={t:<5}" for t in TS))
# 按固定的顺序打印每一行：外层 5 种前缀，内层 4 种 token。
#   （顺序写死而不是用字典顺序，是为了表格整齐、便于和 FINDINGS.md 对照。）
for arm in ("off", "full", "shift", "pad", "noabc"):
    for name in ("oracle", "head", "random", "zero"):
        # row：这一行的 3 个数字（对应 3 个 t）。
        #   sum(acc[(arm, name, t)]) / n 是这个组合下所有窗口损失的平均值；
        #   :<7.4f = 左对齐、占 7 格、保留 4 位小数。
        row = " ".join(f"{sum(acc[(arm, name, t)]) / n:<7.4f}" for t in TS)
        # 打印：前缀名（6 格）+ token 名（7 格）+ 三个数字
        print(f"{arm:6s} {name:7s} {row}")
