# ══════════════════════════════════════════════════════════════════════════════
# 【这个文件是干什么的】
#   "打分卡"—— 训练完怎么知道模型好不好？这里定义了两类指标：
#     一、token 层面（看 head 猜得准不准）：
#         token_acc     准确率：top1 / top5 / "top1 或命中近邻"
#         repeat_rate   相邻帧重复率：模型有没有在"偷懒复读"
#         unique_ratio  用了多少种不同的 token
#     二、音频层面（把生成的声音和原声比）：
#         snr_db        信噪比
#         wave_corr     波形相关系数
#         ltas_db       长期平均频谱的距离（音色像不像）
#         mel_l1_db     log-mel 频谱的距离（听感像不像）
#         stereo_corr   左右声道相关性
#
#   【怎么读这些指标】
#     准确率类：越大越好。
#     距离类（ltas_db / mel_l1_db）：越小越好（0 = 完全一样）。
#     snr_db：越大越好。
# ══════════════════════════════════════════════════════════════════════════════
"""Eval metrics: token accuracy against the minted codes, and audio-domain distances.

LTAS is *not* in the community release (it was computed offline by the head's
author), so it is implemented here from the definition: dB distance between the
Welch long-term average spectra of the mono mixes.
"""
# ↑ 英文 docstring 翻译：
#   评估指标：对着"铸造"出来的标准 token 算准确率，以及音频域上的各种距离。
#   LTAS 这个指标社区版代码里没有（原作者是离线算的），
#   所以这里按定义自己实现了一遍：两个单声道混音的 Welch 长期平均频谱之间的 dB 距离。

from __future__ import annotations

# math：数学函数（log10 等）
import math

# numpy：这里只用于 repeat_rate / unique_ratio 里的数组操作
import numpy as np
# torch：PyTorch
import torch


# @torch.no_grad()：这个函数不需要梯度（只是算指标），关掉求导省显存。
@torch.no_grad()
def token_acc(lg: torch.Tensor, y: torch.Tensor, nbr_idx: torch.Tensor):
    """(top1, top5, top1-or-neighbour, count) over the non-padded frames (train_v2.py:37-45)."""
    # 函数作用：算 token 预测的准确率。返回 4 个数：
    #   top1        猜对第 1 名的个数
    #   top5        正确答案在前 5 名里的个数
    #   nbr         "猜对第 1 名" 或 "第 1 名是正确答案的近邻" 的个数（宽松版准确率）
    #   count       一共算了多少个位置（分母）
    #   调用方自己把这 4 个数累加起来，最后再相除得到比例。
    #
    #   参数：
    #     lg      [N, 32768] 模型的打分
    #     y       [N]        正确答案
    #     nbr_idx [32768, 16] 每个 token 的 16 个近邻编号（Neighbors.idx）
    #
    #   为什么要 .float()：打分可能是 bf16，转成 32 位再排序更稳妥
    lg = lg.float()
    # 掩码：y != -100 的位置才有效（-100 是"没有答案"的占位符）
    mask = y != -100
    # topk(5, -1)：沿最后一维找出最大的 5 个值，返回它们的"下标"（.indices）
    #   t5 形状 [N, 5]
    t5 = lg.topk(5, -1).indices
    # p1：第 1 名（最大的那个）的下标。t5[..., 0] 是"所有行、第 0 列" → [N]
    p1 = t5[..., 0]
    # clamp(min=0)：把 y 里的 -100 变成 0。
    #   为什么要这么做：下面要用 y 去查 nbr_idx 这个表，负数下标会从表尾往回数，
    #   得到乱七八糟的结果。变 0 只是为了让查表不出错，
    #   反正这些位置后面被 mask 过滤掉了，不影响结果。
    yy = y.clamp(min=0)
    # top1：(p1 == y) 得到每个位置"第 1 名猜对了没有"（True/False），
    #   [mask] 只保留有效位置，.sum() 数个数，.item() 变成 Python 数字
    top1 = (p1 == y)[mask].sum().item()
    # top5：t5 == y[..., None]  →  y[..., None] 把 y 变成 [N, 1]，
    #   和 [N, 5] 比较时自动"广播"（把 y 复制 5 份逐列比）→ [N, 5] 的 True/False
    #   .any(-1)：只要 5 个里有一个 True 就是 True → [N]
    top5 = (t5 == y[..., None]).any(-1)[mask].sum().item()
    # nbr（宽松准确率）：
    #   nbr_idx[yy]        查表：每个正确答案的 16 个近邻 → [N, 16]
    #   == p1[..., None]   和第 1 名比较（p1 变成 [N, 1] 广播）→ [N, 16]
    #   .any(-1)           16 个里有一个匹配 → True → [N]
    #   (p1 == y) | (...)  "猜对了" 或者 "猜的是近邻" → [N]
    nbr = ((p1 == y) | (nbr_idx[yy] == p1[..., None]).any(-1))[mask].sum().item()
    # 返回 4 个数（count 是有效位置总数）
    return top1, top5, nbr, int(mask.sum().item())


def repeat_rate(idx) -> float:
    """Share of adjacent frames carrying the same code (community: 9.3% -> 3.0%)."""
    # 函数作用："相邻帧重复率"—— 有多少比例的相邻两帧是同一个 token。
    #   比如序列 [5, 5, 7, 7, 7, 2]：相邻对有 5 对，其中 3 对相同 → 3/5 = 0.6
    #   为什么关心它：模型"卡住"时会一直输出同一个 token（像复读机）。
    #   社区版的经验数字是 9.3% → 3.0%（训练后重复率应该下降）。
    a = np.asarray(idx)
    # a[1:] 是"从第 2 个到最后一个"，a[:-1] 是"从第 1 个到倒数第 2 个"，
    #   两两比较正好是所有相邻对 → True/False 数组
    # .mean() 对 True/False 求平均 = True 的比例
    # float(...) 转成 Python 小数
    return float((a[1:] == a[:-1]).mean())


def unique_ratio(idx) -> float:
    # 函数作用："多样性"—— 这段序列用了多少种不同的 token，除以总长度。
    #   范围 0~1，越大说明用到的 token 越丰富（1 = 每个位置都不一样）。
    #   set(...) 去重，len 数个数；len(idx) 是总长度
    return len(set(np.asarray(idx).tolist())) / len(idx)


# ── audio domain ─────────────────────────────────────────────────────────────
# 分节标题：下面开始是"音频层面"的指标（比较两段声音）。
# 约定：音频张量的形状是 [声道数, 采样点数]（或 [采样点数]），采样率 48000。

def _mono(x: torch.Tensor) -> torch.Tensor:
    # 名字前缀下划线 = 内部小工具。
    # 功能：把多声道（立体声）混成单声道 —— 所有声道的对应采样点取平均。
    #   x.reshape(-1, x.shape[-1])：不管前面有几个声道维，把它们压成 2 维
    #     [-1, 采样点数]（-1 表示"这一维你自动算"，即 声道数×前面所有维）
    #   .mean(0)：沿第 0 维（声道）求平均 → [采样点数]
    return x.reshape(-1, x.shape[-1]).mean(0)


def _psd_db(x: torch.Tensor, n_fft: int, sr: int, fmin: float, fmax: float) -> torch.Tensor:
    # 功能：算一段声音的"功率谱密度"，并换算成分贝（dB）。
    #   直觉：把声音按频率拆开，看每个频率上有多强的能量 —— 就是"频谱"。
    #   参数：x 单声道波形；n_fft 每次分析多少个采样点；sr 采样率；
    #         fmin/fmax 只看这段频率范围（人耳能听到的 50Hz~16kHz）
    #
    # 1) 汉宁窗：分析时给每小段信号两头加个平滑的衰减，
    #    避免"截断"造成的频谱泄漏（否则高频会多出假的能量）
    w = torch.hann_window(n_fft, device=x.device)
    # 2) torch.stft：短时傅里叶变换 —— 把整段声音切成很多重叠的小段，
    #    每段算一次频谱（return_complex=True 返回复数）。
    #    .abs() 取模（复数的"大小"）；.pow(2) 平方 → 变成"功率"；
    #    .mean(-1) 对所有小段求平均 → "长期平均频谱"（LTAS）
    #    hop_length=n_fft//4：相邻小段重叠 75%
    spec = torch.stft(x, n_fft, hop_length=n_fft // 4, window=w, return_complex=True).abs().pow(2).mean(-1)
    # 3) 算出每个频点对应的频率（单位 Hz）。
    #    1.0 / sr 是"每个采样点代表多少秒"，rfftfreq 给出 0 到 sr/2 的各个频率
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sr, device=x.device)
    # 4) 只保留 [fmin, fmax] 范围内的频点（keep 是 True/False 数组）
    keep = (freqs >= fmin) & (freqs <= fmax)
    # 5) 换算成分贝：10·log10(功率)。+ 1e-12 防止功率恰好为 0 时 log10(0) 变成 -inf
    return 10 * torch.log10(spec[keep] + 1e-12)


@torch.no_grad()
def ltas_db(pred: torch.Tensor, ref: torch.Tensor, sr: int = 48000,
            n_fft: int = 4096, fmin: float = 50.0, fmax: float = 16000.0) -> float:
    """Mean |dB| distance between the long-term average spectra of the mono mixes."""
    # 函数作用：LTAS 距离 —— 两段声音的"长期平均频谱"平均差多少分贝。
    #   越小越像（0 = 频谱完全一样）。它反映"音色/响度分布"像不像。
    #   pred = 我们生成的声音；ref = 原声（参考）
    # n：两段声音长度可能不一样，取较短的，截齐了再比
    n = min(pred.shape[-1], ref.shape[-1])
    # 各自混成单声道，并截到 n
    a, b = _mono(pred[..., :n]), _mono(ref[..., :n])
    # 分别算频谱（dB），相减，取绝对值，再对所有频点求平均
    return float((_psd_db(a, n_fft, sr, fmin, fmax) - _psd_db(b, n_fft, sr, fmin, fmax)).abs().mean())


@torch.no_grad()
def mel_l1_db(pred: torch.Tensor, ref: torch.Tensor, sr: int = 48000) -> float:
    """log-mel L1 in dB, exactly joint_v6.py:216 (n_fft=2048, hop=480, 128 mels, power=1)."""
    # 函数作用：log-mel 距离 —— 另一个"听感像不像"的指标。
    #   【mel 是什么】人耳对频率的感知不是线性的：低频分辨得细，高频分辨得粗。
    #   mel 刻度就是按人耳的感受重新排列频率；"mel 频谱"更接近人听到的音色。
    #   做法：两段声音各自算 mel 频谱 → 取 log → 相减 → 绝对值 → 平均。
    #   参数和社区版 joint_v6.py:216 完全一致，保证数字可比。
    # torchaudio：音频处理库（在这里临时导入，因为它比较重，不是每个地方都需要）
    import torchaudio
    n = min(pred.shape[-1], ref.shape[-1])
    # 造一个"mel 频谱提取器"：
    #   sr=48000 采样率；n_fft=2048 每次分析 2048 个点；
    #   hop_length=480 相邻两帧隔 480 个点（正好 10 毫秒）；
    #   n_mels=128 分成 128 个 mel 频带；power=1.0 用幅度而不是功率
    mel = torchaudio.transforms.MelSpectrogram(
        sr, n_fft=2048, hop_length=480, n_mels=128, power=1.0).to(pred.device)
    a, b = _mono(pred[..., :n]), _mono(ref[..., :n])
    # torch.log(...) 是自然对数；乘 20/ln(10) 是把"自然对数的差"换算成"分贝的差"
    #   （因为 dB = 20·log10(x)，而 log10(x) = ln(x)/ln(10)）
    # + 1e-5 防止 log(0)
    return (20 / math.log(10)) * float((torch.log(mel(a) + 1e-5) - torch.log(mel(b) + 1e-5)).abs().mean())


@torch.no_grad()
def snr_db(pred: torch.Tensor, ref: torch.Tensor) -> float:
    # 函数作用：SNR（信噪比）= 参考信号的能量 ÷ 误差的能量，用 dB 表示。
    #   越大越好。直觉：生成的声音和原声差得越少，SNR 越高。
    #   公式：10·log10( mean(ref²) / mean((pred - ref)²) )
    n = min(pred.shape[-1], ref.shape[-1])
    a, b = pred[..., :n].float(), ref[..., :n].float()
    # b.pow(2).mean()      参考信号的平均能量（"信号"）
    # (a - b).pow(2).mean() 两者之差的平均能量（"噪声"/误差）
    # + 1e-12 防止除零
    return 10 * math.log10(b.pow(2).mean().item() / ((a - b).pow(2).mean().item() + 1e-12))


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    # 功能：算两个向量的"皮尔逊相关系数"，范围 -1~1。
    #   1 = 形状完全一样（成比例），0 = 毫不相干，-1 = 完全相反。
    #   公式：先各自减去自己的均值（只看"起伏的形状"，不受整体大小影响），
    #         再算 cos 夹角：点积 ÷ (两个模长相乘)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


@torch.no_grad()
def audio_metrics(pred: torch.Tensor, ref: torch.Tensor, sr: int = 48000) -> dict[str, float]:
    """`pred`/`ref` are [channels, samples] float32 @ 48 kHz (or [samples])."""
    # 函数作用：把上面几个音频指标一次算完，打包成字典返回。
    #   pred = 生成的声音，ref = 原声。形状 [声道, 采样点]（或 [采样点]），48 kHz。
    # n：长度截齐
    n = min(pred.shape[-1], ref.shape[-1])
    p, r = pred[..., :n].float(), ref[..., :n].float()
    # 字典：4 个指标
    out = {
        "snr_db": snr_db(p, r),                    # 信噪比
        "wave_corr": _corr(_mono(p), _mono(r)),    # 单声道波形相关
        "ltas_db": ltas_db(p, r, sr),              # 长期频谱距离
        "mel_l1_db": mel_l1_db(p, r, sr),          # log-mel 距离
    }
    # stereo_corr：左右声道之间的相关性。只有立体声（2 声道）才有意义；
    #   不是立体声就填 NaN（"not a number"，表示"这个指标不适用"）
    out["stereo_corr"] = _corr(p[0], p[1]) if p.shape[0] == 2 else float("nan")
    return out
