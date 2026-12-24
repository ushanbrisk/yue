#!/usr/bin/env python
# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】
#   正式训练前的"体检单"。它不训练模型，只做十项检查（a ~ j），
#   每一项回答一个问题。任何一项不过，就说明代码或数据有问题，先别开跑。
#   全部通过才会以 0 退出；有任何失败就以非 0 退出（方便脚本自动判断）。
#
# 【为什么要体检】
#   训练一次很贵（要跑几小时、占 20 多 GB 显存）。如果代码里有隐蔽的错
#   （比如缓存算错了、数据对不齐），直接开跑会白烧几小时算力。
#   这些检查就是"先用几分钟验证关键假设是对的"。
#
# 【十项检查分别查什么】
#   —— 数据侧（数据对不对）——
#   h  最长的前缀 + 窗口，会不会超出模型的上下文长度上限（24576）？
#   d  数据集里存的前缀 prefix.npy，和用歌词/风格现场拼出来的是否完全一样？
#      （还要确认 off 和 full 确实是两串不同的前缀）
#   e  缓存的"逐曲归一化统计量"，和现场重新算一遍是否完全一致？
#
#   —— 模型侧（算得对不对）——
#   a  我们自己写的 NAR 速度预测，和官方两套实现的结果是否一致？
#   b  我们写的前缀 K/V 缓存，和"一层一层老老实实算"的结果是否逐位相同？
#   c  "前缀缓存 + 尾巴带梯度"的 loss，和"整条序列一次算完"的 loss 是否一致？
#      （loss 和 head 的梯度都要比）
#   f  我们写的带掩码注意力，和教科书式的 einsum+softmax 写法是否一致？
#   j  单窗口过拟合测试：只优化 flow loss，loss 会不会降？
#      梯度是否只到 head、没有漏到大模型上？
#
#   —— 端到端（整条流程能不能跑）——
#   g  两组配置（off / full）各跑 20 步，喂给模型的数据顺序是否完全一样？
#   i  两组配置各跑 20 步，每步多少秒、显存峰值多少？峰值必须 < 22 GB
#      （g 和 i 共用同两次跑，所以合写在 check_gi() 里）
#
# 【怎么用】
#   python training2/selftest_abcflow.py              # 全部检查
#   python training2/selftest_abcflow.py --skip-smoke # 跳过 g/i（那两次跑比较慢）
#   python training2/selftest_abcflow.py --fp32       # 用更高精度，把容差收紧
# ══════════════════════════════════════════════════════════════════════════════
"""Pre-flight checks for the abcflow trainer.  Exits non-zero if any check fails.

    python training2/selftest_abcflow.py [--skip-smoke] [--fp32]

a  NAR forward vs CachedNAR.velocity and vs the dense nar_velocity reference
b  prefix_kv vs the community ar_layer loop over the same P tokens (bitwise)
c  cached flow_loss vs the naive full-sequence path, losses and head gradients
d  prefix.npy == token_prefixes(cot="full"); the off arm rebuilds the community prefix
e  instnorm statistics cache vs a fresh whole-track pass
f  ar_tail_attention vs an fp32 einsum softmax reference
g  both arms, same seed: identical (pid, window) order and CE batches
h  context guard over the whole corpus
i  s/step and peak memory per arm (20-step smoke runs)
j  single-window overfit: the flow loss reaches the head and the backbone stays frozen
"""
# ↑ 英文 docstring 就是上面那份"十项检查"清单的英文原版，意思一一对应。

from __future__ import annotations

# argparse：解析命令行
import argparse
# json：读 json（request.json、trace.json）
import json
# math：数学函数（sqrt）
import math
# os：判断文件存不存在
import os
# re：正则表达式（check_gi 里用来从输出文本里抠出秒数和显存）
import re
# subprocess：启动一个"子进程"（在后台另起一个 Python 程序跑训练）
import subprocess
# sys：拿当前 Python 解释器的路径、退出码
import sys
# time：计时
import time

# numpy
import numpy as np
# torch
import torch

# 官方的 NAR 相关工具：
#   CachedNAR  官方实现的"带缓存的 NAR"，我们拿它当参考标准
#   Chunk      官方的一个"片段"数据结构（装 AR 序列 + 噪声）
#   attention  官方的注意力函数
from yue2.nar import CachedNAR, Chunk, attention as nar_attention
# 协议里的各种特殊 token 编号，以及 token_prefixes（把请求拼成前缀的函数）
from yue2.protocol import (CODEC_OFFSET, INSTRUCTIONS, LATENT_END, LATENT_PAD, LATENT_START, MUSIC_END,
                           SongRequest, token_prefixes)
# 分词器
from yue2.tokenization_yue2 import YuE2TextTokenizer

# 本工程的常量和工具
from abcflow.common import CONTEXT, CORPUS, FEATS, VOCAB, WIN, WORK, snapshot
from abcflow.data import Prefixes, build_index, build_stats, feat_window, latent_window, load_stats, sem_window
from abcflow.narflow import (ar_tail_attention, flow_loss, flow_loss_naive, load_head, load_model,
                             nar_velocity, prefix_kv, st_embed, tail_ar)

# HERE：这个文件所在的目录（用绝对路径表示），待会儿拼 train_abcflow.py 的路径要用
HERE = os.path.dirname(os.path.abspath(__file__))
# RESULTS：所有检查的结果都攒在这个列表里。每个元素是 (名字, 通过没有, 说明文字)。
#   类型注解 list[tuple[str, bool, str]] 只是提示："这是一个列表，每项是三个值"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    # 函数作用：记录一次检查的结果，并打印一行 PASS/FAIL。
    #   name  检查的名字（"a"~"j"）
    #   ok    通过没有（True/False）
    #   detail 详细说明（数字从哪来）
    # 往列表里追加一条三元组
    RESULTS.append((name, ok, detail))
    # 打印。f-string 里的 {'PASS' if ok else 'FAIL'} 是"条件表达式"：
    #   ok 为真就填 "PASS"，否则填 "FAIL"。
    #   （三引号/单引号混着用是为了不和外层的引号打架）
    # flush=True：立刻刷到屏幕上
    print(f"{'PASS' if ok else 'FAIL'} [{name}] {detail}", flush=True)


# ── data-side checks ─────────────────────────────────────────────────────────
# 分节标题：下面三个是"数据侧"的检查（h、d、e），不需要跑模型。

def check_h(index) -> None:
    # 检查 h：上下文长度会不会爆。
    #   一次前向要用的 token 总数 = 前缀长度 + 窗口 WIN + 1（MUSIC_END）+ (WIN + 2)（NAR 的行）
    #   必须 ≤ CONTEXT（24576）。这里找出"前缀最长"的那首歌来算 —— 它是最坏情况。
    # max(..., key=lambda t: t.prefix_len)：在所有 Track 里找 prefix_len 最大的那个。
    #   key=lambda t: t.prefix_len 的意思是"比较时看每个 Track 的 prefix_len 字段"
    worst = max(index.values(), key=lambda t: t.prefix_len)
    # 算出最坏情况下的总长度
    need = worst.prefix_len + WIN + 1 + (WIN + 2)
    # 判断 need <= CONTEXT，并打印细节（最长的前缀是哪首歌、多长、算出来的总数）
    check("h", need <= CONTEXT, f"{len(index)} tracks, longest prefix {worst.prefix_len} ({worst.pid}) "
                                f"-> {need} <= {CONTEXT}")


def check_d(index, tok) -> None:
    # 检查 d：数据集里存的前缀，和"现场用歌词/风格拼出来的前缀"是否完全一样。
    #   为什么要查：如果不一致，说明当初生成 latent 用的前缀和现在训练用的前缀不同，
    #   那训练目标就错了，而且这种错很难在结果里看出来。
    # 固定种子的随机数发生器，抽 50 首
    rng = np.random.default_rng(0)
    # 从所有 pid（排序后）里不重复地抽 50 个，str(p) 转成字符串
    pids = [str(p) for p in rng.choice(sorted(index), size=50, replace=False)]
    # bad：记录"对不上"的 pid
    bad = []
    for pid in pids:
        # 读这首歌的请求（歌词、风格、种子）
        r = json.load(open(f"{CORPUS}/{pid}/request.json"))
        # 读数据集里存的乐谱 token（abc_tokens.npy）
        abc = [int(v) for v in np.load(f"{CORPUS}/{pid}/abc_tokens.npy")]
        # 现场拼一个 cot="full" 的前缀
        full = token_prefixes(SongRequest(style=r["style"], lyrics=r["lyrics"], cot="full", seed=r["seed"], id=pid),
                              tok, abc)
        # 和数据集里现成的 prefix.npy 比。不一样就记下来
        if full != [int(v) for v in np.load(f"{CORPUS}/{pid}/prefix.npy")]:
            bad.append(pid)
    # 再单独验证 off 和 full 确实是"两串不同的前缀"（否则对照组就白设了）：
    r = json.load(open(f"{CORPUS}/{pids[0]}/request.json"))
    # 现场拼一个 cot="off" 的前缀（注意：没传 abc 参数，所以没有乐谱）
    off = token_prefixes(SongRequest(style=r["style"], lyrics=r["lyrics"], cot="off", seed=r["seed"], id=pids[0]), tok)
    # 读 full 的前缀（数据集里现成的）
    full = [int(v) for v in np.load(f"{CORPUS}/{pids[0]}/prefix.npy")]
    # 三个条件都满足才算通过：
    #   1) bad 是空的（50 首全部对得上）
    #   2) off 和 full 用的"指令 token"不同（INSTRUCTIONS 是一张表）
    #   3) off 前缀 ≠ full 前缀的前 len(off) 个（说明乐谱块真的被去掉了）
    ok = not bad and INSTRUCTIONS["off"] != INSTRUCTIONS["full"] and off != full[:len(off)]
    check("d", ok, f"{len(pids) - len(bad)}/{len(pids)} prefix.npy == token_prefixes(cot=full); "
                   f"off prefix {len(off)} tokens vs full {len(full)}, instruction differs: "
                   f"{INSTRUCTIONS['off'] != INSTRUCTIONS['full']}")


def check_e(index, path: str) -> None:
    # 检查 e：缓存的"逐曲归一化统计量"对不对。
    #   load_stats 内部已经会做三重校验（名单、帧数、随机 5 首重算）；
    #   这里再额外挑一首，现场完整重算一遍，用 np.array_equal 严格比较。
    st = load_stats(index, path)  # validates pid list, frame counts and 5 random tracks
    # 取排序后的第 123 首歌（固定挑一首，保证可复现）
    pid = sorted(index)[123]
    # 读这首歌的第 20 层特征
    x = np.asarray(np.load(f"{FEATS}/{pid}.npy", mmap_mode="r")[3], dtype=np.float32)
    # 从缓存里取出它的均值和标准差
    mean, std = st.of(pid)
    # 现场算 x.mean(0) 和 x.std(0)，要求与缓存"逐元素完全相等"
    ok = bool(np.array_equal(x.mean(0), mean) and np.array_equal(x.std(0), std))
    check("e", ok, f"fresh whole-track pass on {pid} matches {os.path.basename(path)} (np.array_equal)")


# ── model-side checks ────────────────────────────────────────────────────────
# 分节标题：下面是"模型侧"的检查（a、b、c、f、j），需要把大模型加载进显卡。

def check_a(model, dev, index, prefixes, tol: float | None) -> None:
    """The cached path against both upstream velocity implementations.

    In bf16 the two references already disagree by ~2e-2 (different SDPA kernels),
    so the criterion is the reference-vs-reference floor unless `--fp32` pins it.
    """
    # 检查 a：我们写的 NAR 速度预测，和官方两套实现是否一致。
    #   三份实现：
    #     v_ref  官方 CachedNAR.velocity（参考标准 1）
    #     v_dense 官方模型自带的 nar_velocity（参考标准 2，一次算完整条序列）
    #     v_new  我们自己写的（prefix_kv + tail_ar + nar_velocity 这条路）
    #   做法：三者算同一个输入，两两比较相对误差，要求我们的结果离两个参考都很近。
    #
    # 【docstring 里的重要提醒】
    #   在 bf16（16 位）精度下，两个官方参考自己就已经差 ~2e-2 了
    #   （因为它们内部用的注意力计算核函数不同，浮点累加顺序不一样）。
    #   所以判断标准不能定死，必须"以参考之间的差距为底线"：
    #   我们的误差只要不超过"两个参考互相之间的差距的 2 倍"就算过。
    #   用 --fp32 跑时精度够高，可以把容差定得很死（1e-4）。
    # 取第一首歌
    pid = sorted(index)[0]
    # 它的 off 前缀
    ids = prefixes.get(pid, "off")
    # T = 64：只用 64 帧（比训练的 512 短很多，检查不需要那么长，跑得快）
    T = 64
    # 64 帧的语义 token
    y = [int(v) for v in sem_window(pid, 0, T)]
    # AR 序列 = 前缀 + （token 编号加上偏移，转成大词表里的编号）+ MUSIC_END
    ar = ids + [c + CODEC_OFFSET for c in y] + [MUSIC_END]
    # 固定种子的噪声 [64, 64]
    noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(7))

    # 参考 1：用官方 CachedNAR。
    #   Chunk(ar, noise)：把 AR 序列和噪声包成一个"片段"对象
    engine = CachedNAR(model, Chunk(ar, noise))
    # .velocity(噪声, t=0.0) 得到官方预测的速度。.float() 转 32 位便于比较
    v_ref = engine.velocity(noise.to(dev, model.vae2llm.weight.dtype), 0.0).float()
    # close()：释放它占用的缓存
    engine.close()

    # 取出语义 token 的向量表 [32768, 2048]
    ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
    # 下面算"我们的路"，整个包在 no_grad 里（检查不需要梯度）
    with torch.no_grad():
        # 我们的实现：前缀缓存 + 尾巴 → 完整缓存 → NAR 速度。t 用 0.5（和上面 0.0 不同也没关系，
        #   因为这里只和下面 v_dense 在同样 t 下比较；v_ref 那一份只是为了看"参考之间的底线"）
        cache = tail_ar(model, ecodec[torch.tensor(y, device=dev)], prefix_kv(model, torch.tensor(ids, device=dev)))
        v_new = nar_velocity(model, cache, noise.to(dev), 0.5).float()

    # 参考 2：官方模型自带的 nar_velocity，输入是"整条拼好的 token 序列"。
    #   S = 序列总长度：AR 部分 len(ar) + NAR 的 N 行（T + 2：起始标记 + T 帧 + 结束标记）
    S = len(ar) + T + 2
    # 拼 token 序列：[AR 序列] + [LATENT_START] + T 个 LATENT_PAD + [LATENT_END]
    #   LATENT_PAD 是"占位"token，真正的 latent 内容由 noise 参数提供
    tokens = torch.tensor([ar + [LATENT_START] + [LATENT_PAD] * T + [LATENT_END]], device=dev)
    # ar_mask：标记哪些位置属于 AR 部分（前 len(ar) 个为 True）
    ar_mask = torch.zeros(1, S, dtype=torch.bool, device=dev)
    ar_mask[0, :len(ar)] = True
    # content：标记哪些位置是"真正的 latent 内容"（中间那 T 个）
    content = torch.zeros(1, S, dtype=torch.bool, device=dev)
    content[0, len(ar) + 1:len(ar) + 1 + T] = True
    # 调用官方方法（参数里的 ~ar_mask 是"取反"：AR 之外的位置）
    v_dense = model.nar_velocity(tokens, ar_mask, ~ar_mask, content, noise.to(dev), 0.0).float()

    # rel：一个小的匿名函数，算"相对误差"：
    #   (a - b).norm() 是两个向量之差的长度（绝对误差）
    #   ÷ b.norm()（除以 b 的长度）→ 相对误差，1e-2 就是差 1%
    rel = lambda a, b: (a - b).norm().item() / b.norm().item()
    # 三个误差：
    #   e1    我们的 vs 参考1（官方缓存版）
    #   e2    我们的 vs 参考2（官方整条版）
    #   floor 参考2 vs 参考1 —— 两个官方参考自己之间的差距（"底线"）
    e1, e2, floor = rel(v_new, v_ref), rel(v_new, v_dense), rel(v_dense, v_ref)
    # 容差：命令行给了就用给的；没给就取 max(2e-3, 2 × 底线)
    lim = tol if tol is not None else max(2e-3, 2 * floor)
    # 两个误差都要在容差内
    check("a", e1 < lim and e2 < lim,
          f"t=0.5, {T} frames, P={len(ids)}: new vs CachedNAR {e1:.2e}, new vs dense {e2:.2e}, "
          f"dense vs CachedNAR {floor:.2e} (limit {lim:.1e}, {model.vae2llm.weight.dtype})")


def check_b(model, dev, prefixes, pid) -> None:
    # 检查 b：我们写的 prefix_kv（一次算出所有层的 K/V）和"一层一层老老实实算"的结果
    #   是否逐位完全相同（bitwise equal，要求最高，不允许有任何误差）。
    #   参考实现就是下面那个 for 循环：手动把每一层展开写出来。
    # 取这首歌的 full 前缀
    ids = prefixes.get(pid, "full")
    # P = 前缀长度
    P = len(ids)
    # 转成张量放显卡上
    t = torch.tensor(ids, device=dev)
    # 我们的实现
    mine = prefix_kv(model, t)
    # bb = 大模型主干
    bb = model.model
    with torch.no_grad():
        # token → 向量，[None] 加 batch 维
        x = bb.embed_tokens(t[None])
        # RoPE 位置表（0..P-1）
        cos, sin = bb.rotary_emb(torch.arange(P, device=dev)[None])
        # ref：参考实现，逐层收集 (K, V)
        ref = []
        # 一层一层来（和 prefix_kv 里的循环写法一样，但这里不跳过最后一层）
        for layer in bb.layers:
            q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
            # 记下这一层的 K、V
            ref.append((k[0], v[0]))
            # 因果注意力
            h = nar_attention(q[0], k[0], v[0], causal=True)
            # 残差 + 输出投影
            x = x + layer.self_attn.o_proj(h.flatten(1)[None])
            # 残差 + 前馈
            x = x + layer.mlp(layer.post_attention_layernorm(x))
    # 逐层比较。zip(mine, ref) 把两份列表配对；
    #   (a, c) 是 mine 的一层，(b, d) 是 ref 的一层（a/b 是 K，c/d 是 V）
    #   torch.equal：要求完全相等（一个 bit 都不能差）
    #   all(...)：所有层都相等才为 True
    ok = all(torch.equal(a, b) and torch.equal(c, d) for (a, c), (b, d) in zip(mine, ref))
    # 顺便算出"最大差了多少"，打印出来看（即使相等也显示 0）
    worst = max(max((a - b).abs().max().item(), (c - d).abs().max().item()) for (a, c), (b, d) in zip(mine, ref))
    check("b", ok, f"P={P}: {len(mine)} layers bitwise equal to the community ar_layer loop (max |diff| {worst:.1e})")


def check_c(model, dev, head, prefixes, stats, pid, cot: str, tol: tuple[float, float],
            amp: bool = True) -> None:
    """Cached (no-grad prefix + grad tail) vs the naive one-pass reference.

    Both passes start from the same head weights, so the straight-through argmax
    must not flip between them — otherwise the two losses would differ for a
    reason unrelated to the cache.  Then the loss and the head gradient have to
    agree to within the bf16 SDPA-kernel floor (`--fp32` pins it much tighter).
    """
    # 检查 c：这是最关键的一项 —— 证明"缓存拆分"没有改变训练结果。
    #   对比两种算 flow loss 的方式：
    #     flow_loss       前缀用缓存（不算梯度）+ 尾巴带梯度   ← 训练时用的
    #     flow_loss_naive 整条序列一次算完                     ← 社区版原始做法
    #   要求：① 两者算出的 loss 几乎相等 ② 两者给 head 的梯度几乎相等
    #
    # 【docstring 解释了一个容易踩的坑】
    #   两种算法都要先跑一遍 head 得到 logits，再经过 st_embed 的 argmax 选 token。
    #   如果两次 argmax 选出的 token 不同，那 loss 就会差 —— 但这跟缓存无关，
    #   而是 dropout 之类的随机性导致的。所以先把 head 设成 eval（关掉 dropout），
    #   并额外检查"两次选出的 token 是否完全相同"。
    # T = 512（用完整的窗口）
    T = WIN
    # 这首歌在指定 cot 下的前缀
    ids = torch.tensor(prefixes.get(pid, cot), device=dev)
    # 特征（head 的输入）
    x = torch.tensor(feat_window(pid, 0, T, stats)[None], device=dev)
    # 真实 latent
    z = torch.tensor(latent_window(pid, 0, T), device=dev)
    # 固定种子的噪声
    noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(11)).to(dev)
    # token 向量表
    ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
    # head 切 eval：关掉 dropout，保证两次前向的随机性一致
    head.eval()  # dropout off, so both passes start from the same tokens
    # 三个列表，分别收集两种算法各自的：loss、梯度、选中的 token
    losses, grads, toks = [], [], []
    # 对两种算法各跑一遍
    for fn in (flow_loss, flow_loss_naive):
        # 清空 head 的梯度
        head.zero_grad(set_to_none=True)
        # amp=True 时用 bf16 算（快，和训练一致）；--fp32 时 amp=False，用 32 位
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lg = head(x)[0]
        # 直通估计器：得到 token 向量和选中的编号
        emb, idx = st_embed(lg, ecodec)
        # 记下这次选中的 token（两次要相同）
        toks.append(idx)
        # 算 loss（fn 分别是两种算法）
        loss = fn(model, ids, emb, z, 0.5, noise)
        # 反向传播：算梯度
        loss.backward()
        # 记下 loss 的数值（.item() 变成 Python 数字）
        losses.append(loss.item())
        # 把 head 所有参数的梯度拉平、接成一个长向量，存起来（方便后面整体比较）
        #   [p.grad.flatten() for p in head.parameters() if p.grad is not None] 列表推导式：
        #     遍历 head 的每个参数 p，只取有梯度的，flatten() 拉成一维
        #   torch.cat(...) 把它们首尾相接成一个向量；.float() 转 32 位
        grads.append(torch.cat([p.grad.flatten() for p in head.parameters() if p.grad is not None]).float())
        # 手动释放（省显存），然后清一次显卡缓存
        del loss, emb, lg
        torch.cuda.empty_cache()
    # dl：两个 loss 的相对差 = |loss1 - loss2| / loss2
    dl = abs(losses[0] - losses[1]) / losses[1]
    # dg：两个梯度向量的相对差 = ||g1 - g2|| / ||g2||
    dg = (grads[0] - grads[1]).norm().item() / grads[1].norm().item()
    # 两次选出的 token 是否完全相同
    same = torch.equal(toks[0], toks[1])
    # 清梯度、恢复训练模式
    head.zero_grad(set_to_none=True)
    head.train()
    # 三个条件都要满足：token 相同、loss 差 < tol[0]、梯度差 < tol[1]
    check("c", same and dl < tol[0] and dg < tol[1],
          f"P={len(ids)} T={T} cot={cot}: cached {losses[0]:.6f} vs naive {losses[1]:.6f} (rel {dl:.1e} < {tol[0]:.0e}); "
          f"head grad rel diff {dg:.1e} < {tol[1]:.0e}; argmax identical: {same}")


def check_f(dev) -> None:
    """fp32 with TF32 off, so the mask logic is tested without any slack."""
    # 检查 f：验证我们手写的 ar_tail_attention（那个"右下角掩码"）算得对不对。
    #   参考答案用最朴素的方式写一遍：
    #     1) 用 einsum 手工算 Q·Kᵀ（注意力打分）
    #     2) 按掩码把不该看的位置设成 -inf
    #     3) softmax
    #     4) 再用 einsum 加权求和 V
    #   这就是教科书上的注意力公式，一眼能看出对错。
    #
    # 【docstring 强调】用 fp32 且关掉 TF32（一种降低精度的加速模式），
    #   这样没有任何"精度宽容"，掩码逻辑只要错一点就会失败。
    # 先记下原来的 TF32 开关状态，最后要恢复
    tf32 = torch.backends.cuda.matmul.allow_tf32
    # 关掉 TF32
    torch.backends.cuda.matmul.allow_tf32 = False
    # try/finally：不管中间报不报错，finally 里的恢复操作一定会执行
    try:
        # 固定种子
        g = torch.Generator(device="cpu").manual_seed(3)
        # 造一组小尺寸的随机数据：
        #   P   = 37   前缀长度
        #   Lq  = 19   尾巴的行数
        #   Hq  = 16   Q 的头数
        #   Hkv = 8    K/V 的头数（故意设成 Hq 的一半，顺便测试 GQA）
        #   D   = 128  每个头的维度
        P, Lq, Hq, Hkv, D = 37, 19, 16, 8, 128
        # 随机 Q（只有尾巴的 Lq 行）
        q = torch.randn(Lq, Hq, D, generator=g).to(dev)
        # 随机 K、V（前缀 + 尾巴，共 P+Lq 行）
        k = torch.randn(P + Lq, Hkv, D, generator=g).to(dev)
        v = torch.randn(P + Lq, Hkv, D, generator=g).to(dev)
        # 我们写的函数
        out = ar_tail_attention(q, k, v, P)
        # 参考实现第一步：GQA 需要把 K/V 的每个头重复 Hq/Hkv = 2 次，
        #   让头数从 8 变成 16，和 Q 对上。
        #   repeat_interleave(2, 1)：沿第 1 维（头那一维）每个元素重复 2 次
        kf, vf = k.repeat_interleave(Hq // Hkv, 1), v.repeat_interleave(Hq // Hkv, 1)
        # 参考实现第二步：手写掩码。
        #   keep[i][j] = True 表示"第 i 行可以看第 j 个 key"
        #   条件：key 的位置 j ≤ 尾巴第 i 行的绝对位置 (i + P)
        #   （和 ar_tail_attention 里那个 keep 一模一样，只是换了种写法）
        keep = (torch.arange(P + Lq, device=dev)[None, :] <= torch.arange(Lq, device=dev)[:, None] + P)
        # 参考实现第三步：算注意力打分。
        #   einsum("qhd,khd->hqk", q, kf)：对每个头 h，把 q 的第 d 维和 k 的第 d 维对应相乘再求和，
        #     得到 [头数, Lq, P+Lq] 的打分表。
        #   ÷ sqrt(D)：缩放（防止点积太大导致 softmax 变得极端尖锐）
        s = torch.einsum("qhd,khd->hqk", q, kf) / math.sqrt(D)
        # 参考实现第四步：把不该看的位置打分设成 -inf（softmax 后权重就是 0），
        #   然后 softmax（沿最后一维），再用 einsum 加权求和 V。
        #   masked_fill(~keep[None], -inf)：~keep 是"取反"（False 变 True），
        #     在这些位置填 -inf；[None] 加一个 batch 维以便广播
        #   einsum("hqk,khd->qhd", 权重, vf)：按权重把 V 加权求和
        ref = torch.einsum("hqk,khd->qhd", s.masked_fill(~keep[None], float("-inf")).softmax(-1), vf)
        # 相对误差
        e = (out - ref).norm().item() / ref.norm().item()
    finally:
        # 恢复 TF32 开关（不要影响后面的检查）
        torch.backends.cuda.matmul.allow_tf32 = tf32
    # 要求相对误差 < 1e-5（非常严格）
    check("f", e < 1e-5, f"fp32 (TF32 off) rel err vs einsum softmax reference {e:.2e} "
                           f"(P={P}, {Lq} tail rows, GQA {Hq}/{Hkv})")


def check_j(model, dev, head, prefixes, stats, pid, lr: float = 1e-4, steps: int = 30) -> None:
    """One window, flow loss only: the gradient has to reach the head and nowhere else.

    The criterion is a decrease, not an overfit ratio: with the full prefix the
    frozen NAR renders this window almost as well from the head's tokens
    (0.645) as from the true ones (0.640), and flow-only optimisation goes
    *below* the oracle by wrecking the tokens (top1 0.23 -> 0.06 at lr 1e-3), so
    "30% lower" would be measuring token collapse rather than wiring.
    """
    # 检查 j：验证"梯度线路"是通的 —— 只用 flow loss 优化一个窗口，看三件事：
    #   ① loss 会下降（说明梯度确实传到了 head，head 确实在学）
    #   ② head 的梯度不为 0
    #   ③ 大模型（backbone）一个梯度都没有（说明它确实被冻住了）
    #
    # 【docstring 里为什么"只要求下降"而不是"必须降到多少"】
    #   因为有个反直觉的实测现象：只优化 flow loss 时，
    #   head 会"学会用一堆乱 token 凑出更低的 loss"（把 token 搞坏）。
    #   文中给的数字：top1 准确率从 0.23 掉到 0.06（lr 1e-3 时），
    #   而 loss 反而比标准答案（oracle）还低。
    #   所以如果要求"降 30%"，测的其实是"token 塌缩"，不是"线路通不通"。
    #   因此判据只要求"有下降"（最后一轮 < 0.95 × 第一轮）。
    T = WIN
    # full 前缀
    ids = torch.tensor(prefixes.get(pid, "full"), device=dev)
    # 特征（head 输入）
    x = torch.tensor(feat_window(pid, 0, T, stats)[None], device=dev)
    # 真实 latent
    z = torch.tensor(latent_window(pid, 0, T), device=dev)
    # 真实 token（算 top1 准确率用）
    y = torch.tensor(sem_window(pid, 0, T), device=dev)
    # 固定噪声
    noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(5)).to(dev)
    # token 向量表
    ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
    # 优化器：只管 head
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    # eval 模式：关掉 dropout，这样 loss 曲线的变化全部来自梯度（不是随机性）
    head.eval()  # dropout off, so the curve is the gradient's doing
    # 先算"标准答案"的 loss（oracle）：用真实 token 的向量过大模型
    with torch.no_grad():
        oracle = flow_loss(model, ids, ecodec[y], z, 0.5, noise).item()
    # 四个收集器：
    #   losses         每一步的 loss
    #   top1           每一步的 top1 准确率
    #   backbone_grads 大模型有没有出现过梯度（初始 False）
    #   gnorm          第 0 步 head 梯度的总长度
    losses, top1, backbone_grads, gnorm = [], [], False, 0.0
    # 循环 steps 步
    for i in range(steps):
        # head 前向
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = head(x)[0]
        # 直通估计器 → token 向量 + 选中的编号
        emb, idx = st_embed(lg, ecodec)
        # 记录这一步的 top1 准确率：预测的编号和真实编号相同的比例
        top1.append((idx == y).float().mean().item())
        # flow loss
        loss = flow_loss(model, ids, emb, z, 0.5, noise)
        # 清梯度 → 反向传播 → 更新
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # 只在第 0 步记录一次 head 梯度的总长度（.norm() 是向量长度）
        if i == 0:
            gnorm = torch.cat([p.grad.flatten() for p in head.parameters() if p.grad is not None]).norm().item()
        # 检查大模型有没有梯度：any(...) 只要有一个参数有梯度就是 True。
        #   正确情况下应该一直是 False（它被冻住了）。
        #   "backbone_grads = backbone_grads or X" 这个写法会把 X 记下来（一旦为 True 就永远 True）
        backbone_grads = backbone_grads or any(p.grad is not None for p in model.parameters())
        # 优化器更新 head
        opt.step()
        # 记录 loss
        losses.append(loss.item())
    # 恢复训练模式
    head.train()
    # 三个条件：
    #   ① 最后的 loss < 0.95 × 最初的 loss（有下降）
    #   ② head 的梯度长度 > 0（梯度确实到了 head）
    #   ③ 大模型全程没有梯度（确实冻结了）
    check("j", losses[-1] < 0.95 * losses[0] and gnorm > 0 and not backbone_grads,
          f"flow loss {losses[0]:.4f} -> {losses[-1]:.4f} ({losses[-1] / losses[0]:.3f}x in {steps} steps at lr {lr:g}, "
          f"min {min(losses):.4f}) vs oracle {oracle:.4f}; head grad norm {gnorm:.2e}; "
          f"top1 {top1[0]:.3f} -> {top1[-1]:.3f}; backbone grads: {backbone_grads}")


# ── end-to-end arms ──────────────────────────────────────────────────────────
# 分节标题：端到端检查（g 和 i）。
# 【重要：这里出现了 "arm" 这个词】
#   arm 的字面意思是"手臂"，在这里是"实验臂 / 一组配置"的意思。
#   本工程有两组配置：
#     off  组：前缀里没有乐谱
#     full 组：前缀里有完整乐谱
#   下面这个函数要"两条手臂各跑一遍"，所以叫 check_gi（g 和 i 一起做）。

def check_gi() -> None:
    # 函数作用：把训练程序 train_abcflow.py 真正跑起来（冒烟模式，20 步），
    #   off 和 full 各跑一次，然后检查两件事：
    #     g  两次跑"喂给模型的数据顺序"是否完全一致
    #     i  每步耗时、显存峰值是多少（峰值必须 < 22 GB）
    #
    # 【为什么要放进"子进程"里跑】
    #   因为训练程序会加载大模型、占满显卡。如果在本进程里直接跑，
    #   两次跑之间显存释放不干净，还可能和后面的检查互相干扰。
    #   用 subprocess 另起一个干净的 Python 进程，跑完就整个退出，显卡自然清空。
    #
    # traces：装两次跑的 trace（喂数据的记录）；info：装两次跑的 (每步秒数, 显存峰值)
    traces, info = {}, {}
    # 两种配置各跑一次
    for cot in ("off", "full"):
        # 这次跑的输出目录
        out = f"{WORK}/runs/selftest_{cot}"
        # subprocess.run：启动子进程并等它跑完。
        #   参数是一个"命令行列表"：[怎么启动 Python, 脚本路径, 参数1, 参数2, ...]
        #     sys.executable                当前这个 Python 解释器的路径（保证用同一个环境）
        #     f"{HERE}/train_abcflow.py"    训练脚本
        #     --name selftest_{cot}         给这次跑起个名字
        #     --cot {cot}                   关键：这次用哪种前缀配置
        #     --smoke                       冒烟模式：20 步、最长前缀的歌、只评估一次
        #     --trace                       记录每一步喂了什么数据（给检查 g 用）
        #     --out {out}                   输出目录
        #   capture_output=True：把子进程的输出（屏幕文字）抓回来，不直接打印
        #   text=True：抓回来的是字符串（而不是字节）
        #   返回值 r 里：r.returncode 是退出码（0 = 正常结束），r.stdout 是标准输出，r.stderr 是错误输出
        r = subprocess.run([sys.executable, f"{HERE}/train_abcflow.py", "--name", f"selftest_{cot}",
                            "--cot", cot, "--smoke", "--trace", "--out", out],
                           capture_output=True, text=True)
        # 打印子进程输出的最后 1500 个字符（[-1500:] 是"取最后 1500 个"）
        print(r.stdout[-1500:], flush=True)
        # 退出码不是 0 → 训练崩了
        if r.returncode != 0:
            # g 和 i 都判失败，并把错误信息（stderr 的最后 3000 个字符）打出来
            #   \n 是换行符
            check("g", False, f"{cot} arm crashed:\n{r.stderr[-3000:]}")
            check("i", False, f"{cot} arm crashed")
            # 直接返回，后面的检查不用做了
            return
        # 训练正常结束 → 读它写下的 trace.json（20 步的喂数据记录）
        traces[cot] = json.load(open(f"{out}/trace.json"))
        # 用正则表达式从输出文本里找出那一行 RESULT：
        #   训练程序最后会打印类似：
        #     RESULT selftest_off: best flow_head 0.645 (start 0.650) 41s peak 18.3G
        #   正则 r"RESULT .*?(\d+)s peak ([\d.]+)G" 的意思：
        #     RESULT      字面匹配 "RESULT"
        #     .*?         任意字符（非贪婪，能少就少）
        #     (\d+)s      一串数字，后面跟个 s → 第 1 个捕获组：总秒数
        #     peak        字面匹配 " peak "
        #     ([\d.]+)G   数字和小数点，后面跟个 G → 第 2 个捕获组：显存峰值
        #   re.search 在整段文本里找第一个匹配；找不到返回 None
        res = re.search(r"RESULT .*?(\d+)s peak ([\d.]+)G", r.stdout)
        # 找到了就取出两个数：秒数 ÷ 20 = 每步秒数，显存峰值直接取
        #   float(res.group(1)) / 20：group(1) 是总秒数（字符串），转成 float 再除以 20（步数）
        #   float(res.group(2))   ：group(2) 是显存峰值
        # 没找到就填两个 NaN（"not a number"，表示"没拿到有效数字"）
        info[cot] = (float(res.group(1)) / 20, float(res.group(2))) if res else (float("nan"), float("nan"))
    # ── 检查 g ──
    #   traces["off"] == traces["full"]：两次跑记录的数据顺序完全一样
    #     （trace 里每步记的是 [歌的pid, 窗口起点, CE特征batch的指纹, CE答案batch的指纹]）
    #   len(traces["off"]) == 20     ：确实是 20 步
    #   意义：证明两组实验"喂进去的数据一模一样"，唯一的差别只有前缀。
    check("g", traces["off"] == traces["full"] and len(traces["off"]) == 20,
          f"{len(traces['off'])} steps, both arms identical (pid, window, CE-batch crc)")
    # ── 检查 i ──
    #   取两次跑里显存峰值较大的那个
    worst_m = max(v[1] for v in info.values())
    #   要求 < 22 GB（给 24 GB 的显卡留一点余量）
    #   打印时把两次的"每步秒数"和"显存峰值"都列出来（:.3f 保留 3 位小数，:.1f 保留 1 位）
    check("i", worst_m < 22.0,
          " ".join(f"{cot} {t:.3f}s/step {m:.1f}G" for cot, (t, m) in info.items())
          + f" (8 longest prefixes in the corpus; peak {worst_m:.1f}G < 22G)")


def main():
    # 程序入口：按顺序做完全部检查，最后汇总。
    # 创建命令行解析器
    ap = argparse.ArgumentParser()
    # --skip-smoke：跳过 g/i（那两次子进程跑比较慢）
    ap.add_argument("--skip-smoke", action="store_true", help="skip g/i (the two 20-step subprocess runs)")
    # --fp32：大模型用 32 位精度加载。这样 a/c 可以用很严的容差；j 会被跳过
    ap.add_argument("--fp32", action="store_true",
                    help="load the backbone in fp32: a/c get tight tolerances (and c a short prefix); j is skipped")
    # 归一化统计量缓存文件
    ap.add_argument("--stats", default=f"{WORK}/cache/instnorm_stats.npz")
    # head 的初始权重
    ap.add_argument("--init", default="/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors")
    # 解析命令行
    args = ap.parse_args()
    dev = "cuda"
    # TF32 开关：默认开（快），--fp32 时关（精度高，容差才能定得严）
    torch.backends.cuda.matmul.allow_tf32 = not args.fp32  # fp32 mode exists to pin tolerances
    # 开始计时
    t0 = time.time()

    # 没加 --skip-smoke 就先跑 g/i（放最前面，因为它最慢；跑挂了能早点知道）
    if not args.skip_smoke:
        check_gi()

    # 扫描数据集，建目录表
    index = build_index()
    # 检查 h：上下文长度
    check_h(index)
    # 加载分词器
    tok = YuE2TextTokenizer(snapshot("YuE2-3B") + "/qwen.tiktoken")
    # 检查 d：前缀一致性
    check_d(index, tok)
    # 统计量缓存不存在就现场建
    if not os.path.exists(args.stats):
        build_stats(sorted(index), args.stats)
    # 检查 e：统计量缓存
    check_e(index, args.stats)

    # 加载大模型（--fp32 时用 32 位）和 head
    model, _ = load_model(dev, dtype=torch.float32 if args.fp32 else torch.bfloat16)
    head = load_head(args.init, dev)
    # 前缀管理器、统计量
    prefixes = Prefixes(tok)
    stats = load_stats(index, args.stats)
    # 挑一首歌做后续检查用（排序后的第 1234 首，固定选择）
    pid = sorted(index)[1234]
    # 检查 f：带掩码的注意力（只需要显卡，不需要模型）
    check_f(dev)
    # 检查 a：NAR 速度。--fp32 时容差定死 1e-4，否则用"参考之间的底线"
    check_a(model, dev, index, prefixes, 1e-4 if args.fp32 else None)
    # 检查 b：前缀 K/V 缓存
    check_b(model, dev, prefixes, pid)
    if args.fp32:  # short prefix keeps the one-pass reference cheap in fp32
        # fp32 模式：用短前缀（off）跑检查 c，容差很严（loss 1e-4，梯度 1e-3），关掉 bf16
        check_c(model, dev, head, prefixes, stats, pid, "off", (1e-4, 1e-3), amp=False)
    else:
        # bf16 模式：用完整前缀跑检查 c，容差较宽（loss 5e-2，梯度 1e-1）
        check_c(model, dev, head, prefixes, stats, pid, "full", (5e-2, 1e-1))
        # 顺便跑检查 j（单窗口过拟合）。fp32 时跳过 j（它太慢）
        check_j(model, dev, head, prefixes, stats, pid)

    # 汇总：筛出所有没通过的检查名
    #   [n for n, ok, _ in RESULTS if not ok] 列表推导式：
    #     遍历 RESULTS 的每一项 (名字, 是否通过, 说明)，取没通过的"名字"
    #   第一个 _ 表示"说明文字我不要"
    bad = [n for n, ok, _ in RESULTS if not ok]
    # 打印一行总结：通过数 / 总数，以及耗时；有用失败的就列出失败的名字
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed in {time.time() - t0:.0f}s"
          + (f" — FAILED: {', '.join(bad)}" if bad else ""), flush=True)
    # 退出码：有失败 → 1；全过 → 0。（shell 里 $? 就是这个值，脚本可以据此判断）
    sys.exit(1 if bad else 0)


# 只有直接运行这个文件时才执行 main()
if __name__ == "__main__":
    main()
