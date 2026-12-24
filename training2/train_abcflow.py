#!/usr/bin/env python
# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】
#   训练主程序（真正跑训练时执行的就是它）。它把前三个文件里的零件装起来：
#     data.py    提供数据
#     narflow.py 提供模型和损失
#     metrics.py 提供评估指标
#   然后循环 "取数据 → 算损失 → 反向传播 → 更新参数"，最后存下最好的 head。
#
# 【实验设计：两组对照】
#   同一个初始化、同一个随机种子、同样的数据顺序、同样的评估窗口，
#   只改一个地方 —— 前缀里带不带乐谱（ABC）：
#     --cot full  ：带乐谱的完整前缀
#     --cot off   ：去掉乐谱的前缀（对照组）
#   英文里把每一组配置叫一个 "arm"（一条实验臂）。
#   这样两组的结果差别只能归因于"乐谱有没有用"。
#
# 【训练目标：两个损失加起来】
#   flow loss（记作 ln）：head 选的 token 能不能让大模型还原出真实音频 latent。
#       这是"最终效果"，但梯度信号很间接（要穿过整个大模型）。
#   CE loss（记作 lc）  ：head 选的 token 和标准答案 token 差多少。
#       这是"直接监督"，像普通分类任务一样告诉 head"你该猜这个"。
#   两个损失各乘一个权重（--lam-flow、--lam-ce），一起反向传播。
#
# 【怎么用】
#   python training2/train_abcflow.py --name abcfull_s0 --cot full --steps 3000
# ══════════════════════════════════════════════════════════════════════════════
"""Fine-tune the community head so a frozen stock NAR renders the VAE latent
under the *full* prefix (lyrics + genres + ABC + head tokens).

`--cot off` rebuilds the community conditioning (ABC dropped, joint.py:368-370)
as the control arm; same init, seed, data order and eval windows keep the two
arms paired per sample.

    python training2/train_abcflow.py --name abcfull_s0 --cot full --steps 3000

Measured premise (FINDINGS.md): with tokens as good as the v9 head's, the frozen
NAR does not read the ABC at all — semantic tokens are already a sufficient
statistic for it — so the two arms are indistinguishable from this init.
"""
# ↑ 英文 docstring 翻译：
#   微调社区版的 head，让"冻结的官方 NAR"能在完整前缀（歌词+风格+乐谱+head 的 token）
#   之下还原出 VAE latent。
#   --cot off 重建了社区版的条件（去掉乐谱），作为对照组；
#   同样的初始化、种子、数据顺序和评估窗口，保证两组实验逐样本可比。
#
#   最后一段是已经实测到的重要结论（写在 FINDINGS.md 里）：
#   只要 token 的质量达到 v9 head 的水平，冻结的 NAR 根本不看乐谱 ——
#   语义 token 对它来说已经是"充分统计量"（意思：光有 token 就够了）——
#   所以从当前初始化出发，两组实验的结果分不出差别。

from __future__ import annotations

# argparse：解析命令行参数（--name、--cot 这些）
import argparse
# json：读写 json 文件
import json
# math：数学函数（cos、pi）
import math
# os：建目录、看文件存不存在
import os
# random：Python 自带的随机数发生器（抽歌、抽窗口用）
import random
# time：计时
import time
# zlib：压缩库，这里只用它的 crc32 —— 给一段数据算一个 32 位的"指纹"
#   （用于 trace：记录"这一步喂了哪些数据"，两组实验的指纹必须一致）
import zlib

# numpy
import numpy as np
# torch
import torch
# torch.nn.functional：这里实际没直接用到，但保留原样
import torch.nn.functional as F

# CODEC_OFFSET：语义 token 在大词表里的起始偏移（见 narflow.py 的说明）
from yue2.protocol import CODEC_OFFSET

# 从 abcflow 包的三个模块里拿工具
from abcflow.common import CORPUS, VOCAB, WIN, WORK, held, snapshot
from abcflow.data import (Prefixes, build_index, build_stats, ce_batch, eval_windows, feat_track,
                          feat_window, latent_window, load_stats, sem_window, shift_abc)
from abcflow.metrics import audio_metrics, repeat_rate, token_acc, unique_ratio
from abcflow.narflow import (Neighbors, flow_loss, load_head, load_model, nar_velocity, predict,
                             prefix_kv, save_head, soft_ce, st_embed, tail_ar)

# TS：评估时固定用这三个时间点 t（0.2 / 0.5 / 0.8）分别算 flow loss。
#   固定是为了可比：每次评估都在同样的条件下测。
TS = (0.2, 0.5, 0.8)


def parse():
    # 函数作用：定义并解析命令行参数，返回 args 对象（args.name、args.cot 这样取用）。
    # description=__doc__：把文件开头的说明文字显示在 --help 里。
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # required=True：必须提供，不给就报错
    p.add_argument("--name", required=True)
    # choices=("off", "full")：只能填这两个值之一，填别的直接报错
    p.add_argument("--cot", choices=("off", "full"), default="full")
    # type=int：把命令行传来的字符串转成整数；default：不给就用这个值
    p.add_argument("--steps", type=int, default=3000)          # 训练多少步
    p.add_argument("--lr", type=float, default=1e-4)           # 学习率（每次参数更新的幅度）
    p.add_argument("--wd", type=float, default=0.05)           # 权重衰减（防止参数变得过大）
    p.add_argument("--warmup", type=int, default=50)           # 学习率预热步数
    p.add_argument("--clip", type=float, default=1.0)          # 梯度裁剪上限
    p.add_argument("--seed", type=int, default=0)              # 随机种子（保证可复现）
    p.add_argument("--win", type=int, default=WIN)             # 窗口长度（默认 512）
    p.add_argument("--mb", type=int, default=16)               # CE 那一项的 batch 大小
    p.add_argument("--lam-flow", type=float, default=1.0)      # flow loss 的权重
    p.add_argument("--lam-ce", type=float, default=1.0)        # CE loss 的权重
    p.add_argument("--alpha", type=float, default=0.25)        # 软标签里"近邻"占的比重
    p.add_argument("--tau", type=float, default=0.05)          # 近邻权重的温度
    p.add_argument("--init", default="/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors")  # head 的初始权重
    p.add_argument("--out", default=None)                      # 输出目录（不给就自动取名）
    p.add_argument("--stats", default=f"{WORK}/cache/instnorm_stats.npz")  # 归一化统计量缓存文件
    # action="store_true"：这是一个"开关"参数 —— 命令行里写上它就是 True，不写就是 False
    p.add_argument("--build-stats", action="store_true")       # 强制重新计算统计量
    p.add_argument("--eval-every", type=int, default=100)      # 每多少步评估一次
    p.add_argument("--eval-tracks", type=int, default=4)       # 评估用几首验证集的歌
    p.add_argument("--eval-ce-batches", type=int, default=24)  # 评估时算多少个 CE batch
    # smoke：冒烟测试 —— 用最小配置快速跑一遍，确认程序没坏（20 步、最长前缀的歌）
    p.add_argument("--smoke", action="store_true", help="20 steps, 8+2 longest-prefix tracks, one eval")
    p.add_argument("--render-pid", default=None, help="render this track (head + oracle) after training")
    p.add_argument("--trace", action="store_true", help="record per-step sample keys to trace.json (arm pairing)")
    # 诊断开关：额外评估"乐谱被打乱"的情况
    p.add_argument("--diag-abc-shift", action="store_true",
                   help="also evaluate the oracle with the ABC block circularly shifted by half")
    # 真正解析命令行，返回结果对象
    return p.parse_args()


class Run:
    # 这个类把"一次训练"需要的所有东西都装在 self 上：
    #   数据（index / train_tracks / val_tracks / stats / prefixes）
    #   模型（model 大模型 / head 小模型 / ecodec token 向量表 / nb 近邻表）
    #   优化器（opt）
    #   随机数发生器（rng / beta / gen —— 各管各的，互不干扰）

    def __init__(self, args):
        # 构造函数：初始化一次训练所需的全部状态。
        self.args = args
        self.dev = "cuda"
        self.win = args.win
        # 如果是冒烟测试，把配置改小：
        #   20 步、评估只用 2 首歌、2 个 CE batch、只在最后评估一次
        if args.smoke:
            args.steps, args.eval_tracks, args.eval_ce_batches = 20, 2, 2
            args.eval_every = args.steps
        # 输出目录：命令行给了就用给的；没给就自动取名
        #   冒烟测试 → WORK/runs/smoke_{cot}；正式训练 → WORK/runs/{name}
        self.out = args.out or (f"{WORK}/runs/smoke_{args.cot}" if args.smoke else f"{WORK}/runs/{args.name}")
        # 创建目录（已存在就不报错）
        os.makedirs(self.out, exist_ok=True)
        # 允许矩阵乘法用 TF32（一种"用 19 位代替 32 位"的加速模式）—— 训练时为了速度打开
        torch.backends.cuda.matmul.allow_tf32 = True

        # 扫描数据集，建立目录表 {pid: Track}
        self.index = build_index()
        # 所有 pid（排序）
        pids = sorted(self.index)
        # 按 held() 分成训练集和验证集：
        #   held(p) 为 True → 验证集（约 5%）；False → 训练集
        #   列表推导式 [self.index[p] for p in pids if ...] 遍历 pid，条件满足才放进去
        train = [self.index[p] for p in pids if not held(p)]
        val = [self.index[p] for p in pids if held(p)]
        # 冒烟测试时只取"前缀最长"的几首歌 —— 因为前缀越长越慢越费显存，
        #   用最长的歌才能测出最坏情况下的时间和显存。
        #   by_len 是一个匿名函数（lambda）：给它一个 Track，返回 -prefix_len
        #   （取负号是因为 sorted 默认从小到大排，取负就变成从大到小）
        if args.smoke:  # longest prefixes: worst-case step time and memory
            by_len = lambda tr: -tr.prefix_len
            train, val = sorted(train, key=by_len)[:8], sorted(val, key=by_len)[:2]
        # 注意这里变量名叫 train_tracks 而不是 train：
        #   因为下面有个方法叫 train()，如果属性也叫 train，会把方法盖掉（shadow）
        self.train_tracks, self.val_tracks = train, val  # not self.train: that would shadow train()

        # 归一化统计量：命令行要求重建、或缓存文件不存在 → 现场算一遍
        if args.build_stats or not os.path.exists(args.stats):
            build_stats(pids, args.stats)
        # 读取统计量（内部会做三重校验，见 data.py）
        self.stats = load_stats(self.index, args.stats)

        # 加载大模型（冻结）和分词器
        self.model, self.tok = load_model(self.dev)
        # 从大模型的词表里切出"语义 token 的向量表"：ecodec 形状 [32768, 2048]。
        #   语义 token 在大词表里的编号是 CODEC_OFFSET + 小编号，
        #   所以切片 [CODEC_OFFSET : CODEC_OFFSET + 32768] 正好取出这 32768 个。
        self.ecodec = self.model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
        # 加载 head（小模型）并放上显卡
        self.head = load_head(args.init, self.dev)
        # 明确打开 head 的梯度 —— 整个训练只有它会被更新
        self.head.requires_grad_(True)
        # 近邻表（软标签用）
        self.nb = Neighbors(self.dev, args.tau)
        # 前缀管理器
        self.prefixes = Prefixes(self.tok)
        # 优化器 AdamW：只管 head 的参数。
        #   参数列表写法 [{"params": [...], "lr": ..., "weight_decay": ...}]：
        #   这是"参数组"形式，可以给一组参数单独设学习率和权重衰减。
        #   betas=(0.9, 0.95)：Adam 的两个动量系数（一般默认是 0.9, 0.999，这里第二个改小了）
        self.opt = torch.optim.AdamW(
            [{"params": list(self.head.parameters()), "lr": args.lr, "weight_decay": args.wd}],
            betas=(0.9, 0.95))
        # 记下初始学习率（训练循环里会按计划调整实际学习率）
        self.base_lr = args.lr
        # 三个随机数发生器，都用同一个种子，但各管一摊，互不干扰：
        #   rng  （Python 自带）：抽歌、抽窗口
        #   beta （numpy）：       抽时间点 t
        #   gen  （torch）：       生成噪声
        # 分开是为了"可复现"：改了某处的随机次数，不会连累别处的随机序列。
        self.rng = random.Random(args.seed)
        self.beta = np.random.default_rng(args.seed)
        self.gen = torch.Generator(device="cpu").manual_seed(args.seed)
        # trace：开了 --trace 就是空列表（每步往里记一条），没开就是 None
        self.trace = [] if args.trace else None
        # 打开日志文件（"a" = 追加模式，不会清掉以前的日志）
        self.log = open(f"{self.out}/train.log", "a")
        # 把这次训练的所有命令行参数存成 json，方便以后查"当时是怎么跑的"
        json.dump(vars(args), open(f"{self.out}/args.json", "w"), indent=1)
        # 打印一行开头信息
        print(f"{args.name}: cot={args.cot} steps={args.steps} train {len(train)} val {len(val)} "
              f"win {self.win} mb {args.mb} out {self.out}", flush=True)

    def say(self, msg: str) -> None:
        # 小工具：同时打印到屏幕和写进日志文件
        print(msg, flush=True)
        self.log.write(msg + "\n")
        self.log.flush()

    # ── eval ────────────────────────────────────────────────────────────────
    # 分节标题：下面是"评估"相关的几个方法。

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Fixed windows / t / noise: flow MSE of the head's tokens vs the true tokens."""
        # 函数作用：在验证集上评估当前 head，返回一个指标字典。
        #
        # 【核心对比：head vs oracle】
        #   oracle（"标准答案"）：用数据集里真实的 token 去过大模型 → 得到一个 flow MSE。
        #       这是"理论最好成绩"，不可能比它更好。
        #   head  ：用 head 预测的 token 去过大模型 → 得到一个 flow MSE。
        #   gap = head - oracle：差距越小，说明 head 的 token 越接近"对大模型来说最理想"。
        #   ratio = head / oracle：比值，1.0 表示和标准答案一样好。
        #
        # 【为什么固定窗口、固定 t、固定噪声】
        #   评估必须"每次条件都一样"，指标的变化才能归因于 head 变好了。
        a = self.args
        # eval 模式：关掉 dropout（dropout 是随机的，会让评估结果不稳定）
        self.head.eval()
        # acc：累加器。key 是时间点 t，value 是 [3] 的列表，三个格子分别是：
        #   [0] oracle（真实 token）
        #   [1] head  （head 预测的 token）
        #   [2] oracle + 乐谱被打乱（只在 --diag-abc-shift 打开时才算）
        # 这样写是"字典推导式"：对 TS 里每个 t 生成一个 key
        acc = {t: [0.0, 0.0, 0.0] for t in TS}
        # reps：收集每个窗口的"相邻帧重复率"；n：一共评估了多少个窗口
        reps, n = [], 0
        # 取验证集的前 eval_tracks 首歌
        for tr in self.val_tracks[:a.eval_tracks]:
            # 这首歌的前缀 token（按当前配置 full/off）
            ids = self.prefixes.get(tr.pid, a.cot)
            # 前缀的 K/V 缓存（一个窗口里前缀不变，所以每首歌只算一次）
            pkv = prefix_kv(self.model, torch.tensor(ids, device=self.dev))
            # 如果开了诊断，再算一份"乐谱被打乱"的前缀缓存；没开就是 None
            pkv_s = prefix_kv(self.model, torch.tensor(shift_abc(ids), device=self.dev)) if a.diag_abc_shift else None
            # 三个固定评估窗口：25%、50%、75% 处。enumerate 同时给出序号 i 和起点 s
            for i, s in enumerate(eval_windows(tr, self.win)):
                # 取这个窗口的特征（输入），[None] 加 batch 维
                x = torch.tensor(feat_window(tr.pid, s, self.win, self.stats)[None], device=self.dev)
                # head 预测：argmax 选出每个位置的 token
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    idx = self.head(x)[0].float().argmax(-1)
                # 记下这个窗口的重复率（搬回 CPU 变成 numpy 再算）
                reps.append(repeat_rate(idx.cpu().numpy()))
                # 噪声：种子 = 123 + 窗口序号 → 每个窗口的噪声固定，每次评估都一样
                noise = torch.randn(self.win, 64, generator=torch.Generator(device="cpu").manual_seed(123 + i)).to(self.dev)
                # 真实 latent
                x1 = torch.tensor(latent_window(tr.pid, s, self.win), device=self.dev)
                # 真实 token（标准答案）
                y = torch.tensor(sem_window(tr.pid, s, self.win), device=self.dev)
                # 准备两份 K/V 缓存：
                #   [0] 用真实 token（oracle）
                #   [1] 用 head 预测的 token（head）
                #   注意 ecodec[y] / ecodec[idx] 是"按编号查 token 向量"
                caches = [tail_ar(self.model, self.ecodec[y], pkv), tail_ar(self.model, self.ecodec[idx], pkv)]
                # 诊断开启时再加第三份：真实 token + 被打乱的前缀
                if pkv_s is not None:
                    caches.append(tail_ar(self.model, self.ecodec[y], pkv_s))
                # 对三个时间点分别算 flow loss
                for t in TS:
                    # xt：带噪 latent；tgt：速度的标准答案
                    xt, tgt = t * noise + (1 - t) * x1, noise - x1
                    # j 是缓存的序号（0=oracle, 1=head, 2=shift），cache 是对应的缓存
                    #   注释提醒：用 j 而不是直接累加到 t 变量，因为那会把 t 覆盖掉
                    for j, cache in enumerate(caches):  # by index: `slot += ...` would rebind a float
                        acc[t][j] += F.mse_loss(nar_velocity(self.model, cache, xt, t).float(), tgt).item()
                # 窗口计数 +1
                n += 1
        # 累加完，除以窗口数得到平均值（这里用列表推导式把 3 个格子都除了）
        for t in TS:
            acc[t] = [v / n for v in acc[t]]

        # ── 下面算 CE 相关的指标（准确率等）──
        # 固定种子 1234，保证每次评估抽到的 batch 一样
        rng = random.Random(1234)
        # 四个累加器：top1 命中数、top5 命中数、近邻命中数、总位置数
        t1 = t5 = tn = tot = 0
        # 收集每个 batch 的 CE loss
        ces = []
        for _ in range(a.eval_ce_batches):
            # 从验证集抽一个 batch
            xb, yb = ce_batch(self.val_tracks, rng, a.mb, self.win, self.stats)
            # head 预测打分
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = self.head(torch.tensor(xb, device=self.dev))
            yb = torch.tensor(yb, device=self.dev)
            # 算准确率的 4 个数（见 metrics.py 的 token_acc）
            b1, b5, bn, k = token_acc(lg, yb, self.nb.idx)
            # 累加
            t1, t5, tn, tot = t1 + b1, t5 + b5, tn + bn, tot + k
            # 记下这个 batch 的软 CE
            ces.append(soft_ce(lg, yb, self.nb, a.alpha).item())
        # 评估完，切回训练模式（打开 dropout）
        self.head.train()
        # mean 是一个小函数：把三个时间点的第 i 个格子取平均
        mean = lambda i: float(np.mean([acc[t][i] for t in TS]))
        # 返回指标字典
        return {
            "flow_head": mean(1),      # head 的 flow MSE（三个 t 的平均）
            "flow_oracle": mean(0),    # oracle 的 flow MSE
            # 诊断关闭时没有第三个格子，填 NaN
            "flow_shift": mean(2) if a.diag_abc_shift else float("nan"),
            # 每个 t 的详细数字（字符串 key 是为了能存进 json）
            "per_t": {str(t): {"oracle": acc[t][0], "head": acc[t][1], "shift": acc[t][2]} for t in TS},
            # 准确率（命中数 ÷ 总数）
            "top1": t1 / tot, "top5": t5 / tot, "top1_or_nbr": tn / tot,
            "ce": float(np.mean(ces)),          # 软 CE 的平均
            "repeat": float(np.mean(reps)),     # 重复率的平均
        }

    def score(self, e: dict) -> float:
        """Validation value of the training objective — what `head_best.pt` is selected on.

        `flow_head` alone is not enough: under the full prefix the frozen NAR renders
        almost as well from wrong tokens as from right ones, and flow-only steps
        lower the MSE while destroying top1, so selecting on flow_head alone would
        happily pick the most collapsed head.
        """
        # 函数作用：把指标字典 e 换算成"一个分数"，用这个分数来决定哪一步的模型最好。
        #   分数 = lam_flow × flow_head + lam_ce × ce   （越小越好）
        #   也就是"训练目标在验证集上的取值"—— 和训练时优化的东西保持一致。
        #
        # 【docstring 解释了一个重要发现】
        #   只看 flow_head 不够！因为在完整前缀下，冻结的 NAR"用错的 token"和
        #   "用对的 token"渲染出来几乎一样好（因为它其实不太看 token 内容）。
        #   于是只优化 flow loss 时，会出现"flow MSE 降了，但 top1 准确率崩了"的情况
        #   —— 模型学会了用一堆乱 token 凑出差不多好的结果。
        #   如果只按 flow_head 挑"最好的模型"，就会开心地挑到一个"最塌缩"的模型。
        #   所以必须把 CE 也算进分数里。（"collapsed"= 塌缩，指输出退化、失去多样性）
        return self.args.lam_flow * e["flow_head"] + self.args.lam_ce * e["ce"]

    def eval_line(self, step: int, e: dict, secs: float) -> str:
        # 函数作用：把评估结果 e 拼成一行人类可读的日志文本（不打印，只返回字符串）。
        # gap：head 比 oracle 差多少（越接近 0 越好）；ratio：head / oracle（越接近 1 越好）
        gap = e["flow_head"] - e["flow_oracle"]
        # 开头一段：总体 flow 指标。:.4f 表示"保留 4 位小数"；:+.4f 表示"强制带正负号"
        parts = [f"EVAL step {step} flow head {e['flow_head']:.4f} oracle {e['flow_oracle']:.4f} "
                 f"gap {gap:+.4f} ratio {e['flow_head'] / e['flow_oracle']:.4f}"]
        # 再加三小段：每个 t 各自的 head/oracle 数字（h = head，o = oracle）
        #   注意 f-string 里的 { e[...] } 两侧留了空格，这是合法的（花括号内允许空格）
        parts += [f"t={t} h{ e['per_t'][str(t)]['head']:.4f}/o{e['per_t'][str(t)]['oracle']:.4f}" for t in TS]
        # 诊断开启时，附加乐谱被打乱那一项
        if self.args.diag_abc_shift:
            parts.append(f"abc_shift {e['flow_shift']:.4f}")
        # 附加准确率、CE、重复率、目标分数和耗时
        parts.append(f"top1 {e['top1']:.4f} top5 {e['top5']:.4f} nbr {e['top1_or_nbr']:.4f} "
                     f"ce {e['ce']:.3f} repeat {e['repeat']:.3f} obj {self.score(e):.4f} {secs:.0f}s")
        # 用 " | " 把各段连成一行
        return " | ".join(parts)

    # ── training ────────────────────────────────────────────────────────────
    # 分节标题：下面是训练主循环。

    def train(self) -> dict:
        # 函数作用：跑完整的训练流程，返回一个结果字典。
        a = self.args
        # 切到训练模式（打开 dropout）
        self.head.train()
        # 训练开始前先评估一次（step 0），得到"起点成绩"作为基准
        e0 = self.evaluate()
        self.say(self.eval_line(0, e0, 0.0))
        # best：目前最好的分数；best_flow：对应的 flow_head
        best, best_flow = self.score(e0), e0["flow_head"]
        # 先把起点存成"目前最好"（万一一会儿一步都没变好，至少有个文件）
        save_head(self.head, f"{self.out}/head_best.pt", self.cfg("best"))
        # 开始计时
        t0 = time.time()
        # 主循环：st 从 1 数到 steps
        for st in range(1, a.steps + 1):
            # ── 学习率计划：预热 + 余弦衰减 ──
            #   mult 是"当前学习率 = 基础学习率 × mult"
            #   min(1.0, st / a.warmup)：
            #     前 warmup(50) 步，mult 从 1/50 线性涨到 1（预热，避免一开始步子太大把模型冲坏）
            #     之后这个因子一直是 1
            #   (0.2 + 0.8 * 0.5 * (1 + cos(π·st/steps)))：
            #     余弦衰减：st=0 时是 0.2+0.8=1.0，st=steps 时是 0.2+0=0.2
            #     也就是训练后期学习率平滑降到原来的 20%
            mult = min(1.0, st / a.warmup) * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * st / a.steps)))
            # 把算好的学习率写进优化器
            for g in self.opt.param_groups:
                g["lr"] = self.base_lr * mult

            # ── 取一条样本（给 flow loss 用）──
            # 随机抽一首训练集的歌
            tr = self.rng.choice(self.train_tracks)
            # 在这首歌里随机抽窗口起点
            s = self.rng.randrange(0, tr.frames - self.win + 1)
            # 随机抽时间点 t：beta(2, 2) 分布（钟形，中间多两头少），
            #   np.clip(..., 0.05, 0.95) 把它夹在 [0.05, 0.95] 里（避免 0 和 1）
            t = float(np.clip(self.beta.beta(2, 2), 0.05, 0.95))
            # 随机噪声 [512, 64]
            noise = torch.randn(self.win, 64, generator=self.gen).to(self.dev)
            # 真实 latent（目标）
            x1 = torch.tensor(latent_window(tr.pid, s, self.win), device=self.dev)
            # 这首歌的前缀（按当前配置 full/off —— 这就是两组实验唯一的差别）
            ids = torch.tensor(self.prefixes.get(tr.pid, a.cot), device=self.dev)
            # 特征（head 的输入），[None] 加 batch 维
            x = torch.tensor(feat_window(tr.pid, s, self.win, self.stats)[None], device=self.dev)
            # head 前向：得到打分 [512, 32768]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = self.head(x)[0]
            # 直通估计器：打分 → 选中的 token 向量（可导）。这里返回值第二个（编号）用不到，用 _ 丢弃
            emb, _ = st_embed(lg, self.ecodec)
            # flow loss：让大模型用这些 token 还原 latent
            ln = flow_loss(self.model, ids, emb, x1, t, noise)

            # ── 取一个 batch（给 CE loss 用）──
            xb, yb = ce_batch(self.train_tracks, self.rng, a.mb, self.win, self.stats)
            # 如果开了 --trace，把"这一步用了什么数据"记下来：
            #   [歌的 pid, 窗口起点 s, CE 特征 batch 的 crc32 指纹, CE 答案 batch 的 crc32 指纹]
            #   作用：两组实验（off / full）跑完，selftest 会比较两份 trace 是否完全相同，
            #   相同就证明"两组的喂数据顺序一模一样"，差别只来自前缀。
            if self.trace is not None:
                self.trace.append([tr.pid, s, zlib.crc32(xb.tobytes()), zlib.crc32(yb.tobytes())])
            # CE loss：head 看着特征预测答案 token
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lc = soft_ce(self.head(torch.tensor(xb, device=self.dev)), torch.tensor(yb, device=self.dev),
                             self.nb, a.alpha)

            # ── 反向传播 + 更新 ──
            # 先把上一步残留的梯度清零（set_to_none=True 比填 0 更省一点）
            self.opt.zero_grad(set_to_none=True)
            # 两个损失分别反向传播。分两次调 backward 的效果 =
            #   把两个损失乘权重后相加再一次性 backward（梯度是累加的）。
            (a.lam_flow * ln).backward()
            (a.lam_ce * lc).backward()
            # 梯度裁剪：把所有梯度的总长度限制在 clip(1.0) 以内，
            #   防止某一步梯度突然很大把参数冲坏
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), a.clip)
            # 优化器走一步：真正更新 head 的参数
            self.opt.step()

            # ── 打日志 ──
            # 前 3 步每步都打（方便看开头正不正常），之后每 25 步打一次
            if st <= 3 or st % 25 == 0:
                # 平均每步花多少秒（总耗时 ÷ 步数）
                dt = (time.time() - t0) / st
                # nar = flow loss，ce = CE loss，mem = 显存峰值（单位 GiB，2**30 字节）
                print(f"step {st} nar {ln.item():.4f} ce {lc.item():.3f} {dt:.3f}s/step "
                      f"{time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G", flush=True)
            # 到了评估间隔（或最后一步）→ 评估一次
            if st % a.eval_every == 0 or st == a.steps:
                e = self.evaluate()
                self.say(self.eval_line(st, e, time.time() - t0))
                # 分数比历史最好还低 → 存一版"最好"的权重
                if self.score(e) < best:
                    best, best_flow = self.score(e), e["flow_head"]
                    save_head(self.head, f"{self.out}/head_best.pt", self.cfg("best"))
        # 训练结束：存最后一版权重（不管好不好，存下来备查）
        save_head(self.head, f"{self.out}/head_last.pt", self.cfg("last"))
        # 开了 trace 就把记录写成 json 文件
        if self.trace is not None:
            json.dump(self.trace, open(f"{self.out}/trace.json", "w"))
        # 返回结果汇总（main() 会打印它，selftest 也会解析这行输出）
        return {"start": e0, "best_score": best, "best_flow_head": best_flow,
                "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                "seconds": time.time() - t0, "steps": a.steps}

    def cfg(self, tag: str) -> dict:
        # 函数作用：生成一份"配置说明"，随权重一起存进 .pt 文件。
        #   这样以后拿到一个权重文件，就知道它是哪次训练、什么配置产生的。
        a = self.args
        return {"name": a.name, "tag": tag, "cot": a.cot, "steps": a.steps, "seed": a.seed,
                "instnorm": True, "vocab": VOCAB, "win": self.win}

    # ── render ──────────────────────────────────────────────────────────────
    # 分节标题：下面是"渲染"—— 真正生成一段音频出来听。

    def render(self, pid: str) -> dict:
        """Head tokens vs the true tokens through the stock NAR + VAE, both scored against audio.flac."""
        # 函数作用：把 pid 这首歌真正"唱"出来，两遍：
        #   head   ：用训练好的 head 预测的 token
        #   oracle ：用数据集里真实的 token
        # 然后两遍都和原始音频 audio.flac 比较，算音频指标。
        #   作用：这是最终的"验收"—— 数字再好听，还得真生成出来像不像。
        # 下面三个 import 放在函数里（而不是文件顶部）：因为渲染只在最后用一次，
        #   而且这几个库比较重，训练时不加载能省内存和启动时间。
        import soundfile as sf              # 读写音频文件（.flac）
        from yue2.modeling_vae import YuE2VAE   # VAE：把 latent 解码成真正的声音波形
        from yue2.nar import synthesize      # 官方合成函数：token + 前缀 → latent（多步去噪）

        # 载入"最好"的那版权重
        self.head.load_state_dict(torch.load(f"{self.out}/head_best.pt", map_location=self.dev)["model"])
        self.head.eval()
        # 对整首歌做预测，得到每帧的 token（见 narflow.py 的 predict）
        toks = predict(self.head, feat_track(pid, self.stats), self.dev)
        # 读这首歌的请求信息（里面有随机种子）
        req = json.load(open(f"{CORPUS}/{pid}/request.json"))
        # 读生成配置（去噪步数、VAE 分块参数）
        gen = json.load(open(f"{CORPUS}/{pid}/config.json"))
        # 前缀（按当前 cot 配置）
        ids = self.prefixes.get(pid, self.args.cot)
        # 真实的 token（oracle 用）
        true = [int(v) for v in np.load(f"{CORPUS}/{pid}/semantic.npy")]
        # 读原始音频。sf.read 返回 (数据, 采样率)，这里用 _ 丢弃采样率（已知是 48000）
        ref, _ = sf.read(f"{CORPUS}/{pid}/audio.flac", dtype="float32")
        # sf.read 读出来是 [采样点, 声道]，要转置成 [声道, 采样点]；
        #   .copy() 是因为转置后的数组在内存里不连续，后面转成 tensor 需要连续内存
        ref = torch.from_numpy(ref.T.copy())
        # 清一下显卡缓存 —— 因为解码器要额外占显存，训练已经占了约 20 GB
        torch.cuda.empty_cache()  # the decoder goes on top of a ~20 GB training peak
        # 加载 VAE 解码器（decoder_only=True：只要"解码"那一半，不要编码器）
        vae = YuE2VAE.from_pretrained(snapshot("YuE2-Vae"), decoder_only=True, device=self.dev,
                                      local_files_only=True)
        # out：准备装两个版本的指标
        out = {}
        # 两个版本各来一遍：("head", head 预测的 token) 和 ("oracle", 真实 token)
        for tag, codec in (("head", toks), ("oracle", true)):
            # inference_mode：推理模式（比 no_grad 更省，但不能和带梯度的张量混用）
            with torch.inference_mode():
                # 合成 latent：官方函数内部会用 NAR 反复去噪 steps 步
                #   .float().cpu()：转 32 位并搬回 CPU（后面解码在 CPU 上做，省显存）
                z = synthesize(self.model, ids, [int(v) for v in codec], int(req["seed"]),
                               steps=gen["generation"]["ode_steps"]).float().cpu()
                # VAE 解码：latent → 波形。
                #   z.T：latent 是 [帧数, 64]，转置成 [64, 帧数]；[None] 加 batch 维
                #   .contiguous()：整理内存布局
                #   core_frames / halo_frames：分块解码的参数（一次解一小块，
                #     旁边多带一圈 halo 帧做过渡，避免分块处有接缝）
                audio = vae.decode_tiled(z.T[None].contiguous(), core_frames=gen["vae_core_frames"],
                                         halo_frames=gen["vae_halo_frames"], output_device="cpu")
            # audio[0] 去掉 batch 维；clamp(-1, 1) 把超出 [-1, 1] 的值夹回来（防止爆音）
            wav = audio[0].float().clamp(-1, 1)
            # 存成 24 位的 flac 文件（wav.T 转回 [采样点, 声道]）
            sf.write(f"{self.out}/{tag}_{pid}.flac", wav.T.numpy(), 48000, subtype="PCM_24")
            # 算音频指标（和原声比）
            out[tag] = audio_metrics(wav, ref)
            # 再补两个 token 层面的指标：多样性、重复率
            out[tag].update(unique=unique_ratio(codec), repeat=repeat_rate(codec))
        # 用完 VAE 就删掉，释放显存
        del vae
        torch.cuda.empty_cache()
        return out


def main():
    # 程序入口：解析参数 → 建 Run → 训练 → 打印结果 → （可选）渲染
    args = parse()
    run = Run(args)
    res = run.train()
    # 打印一行 RESULT。selftest 的 check_gi() 会用正则从这行里抠出
    #   总秒数（{res['seconds']:.0f}s）和显存峰值（peak {...}G）
    print(f"RESULT {args.name}: best flow_head {res['best_flow_head']:.4f} "
          f"(start {res['start']['flow_head']:.4f}) {res['seconds']:.0f}s "
          f"peak {res['peak_gib']:.1f}G", flush=True)
    # 如果指定了 --render-pid，训练完再渲染那首歌
    if args.render_pid:
        r = run.render(args.render_pid)
        # 逐个版本打印指标，格式是 "名字 值 值 值..."
        for tag, m in r.items():
            run.say(f"RENDER {args.render_pid} {tag}: " + " ".join(f"{k} {v:.4f}" for k, v in m.items()))
        res["render"] = r
    # 把完整结果存成 json（default=float：遇到 numpy 类型就转成 float）
    json.dump(res, open(f"{run.out}/result.json", "w"), indent=1, default=float)


# 只有"直接运行这个文件"时才执行 main()；被别的文件 import 时不执行。
# （这是 Python 的惯用写法，__name__ == "__main__" 表示"我是主角"）
if __name__ == "__main__":
    main()
