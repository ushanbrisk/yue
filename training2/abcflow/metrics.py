"""Eval metrics: token accuracy against the minted codes, and audio-domain distances.

LTAS is *not* in the community release (it was computed offline by the head's
author), so it is implemented here from the definition: dB distance between the
Welch long-term average spectra of the mono mixes.
"""
from __future__ import annotations

import math

import numpy as np
import torch


@torch.no_grad()
def token_acc(lg: torch.Tensor, y: torch.Tensor, nbr_idx: torch.Tensor):
    """(top1, top5, top1-or-neighbour, count) over the non-padded frames (train_v2.py:37-45)."""
    lg = lg.float()
    mask = y != -100
    t5 = lg.topk(5, -1).indices
    p1 = t5[..., 0]
    yy = y.clamp(min=0)
    top1 = (p1 == y)[mask].sum().item()
    top5 = (t5 == y[..., None]).any(-1)[mask].sum().item()
    nbr = ((p1 == y) | (nbr_idx[yy] == p1[..., None]).any(-1))[mask].sum().item()
    return top1, top5, nbr, int(mask.sum().item())


def repeat_rate(idx) -> float:
    """Share of adjacent frames carrying the same code (community: 9.3% -> 3.0%)."""
    a = np.asarray(idx)
    return float((a[1:] == a[:-1]).mean())


def unique_ratio(idx) -> float:
    return len(set(np.asarray(idx).tolist())) / len(idx)


# ── audio domain ─────────────────────────────────────────────────────────────

def _mono(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]).mean(0)


def _psd_db(x: torch.Tensor, n_fft: int, sr: int, fmin: float, fmax: float) -> torch.Tensor:
    w = torch.hann_window(n_fft, device=x.device)
    spec = torch.stft(x, n_fft, hop_length=n_fft // 4, window=w, return_complex=True).abs().pow(2).mean(-1)
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sr, device=x.device)
    keep = (freqs >= fmin) & (freqs <= fmax)
    return 10 * torch.log10(spec[keep] + 1e-12)


@torch.no_grad()
def ltas_db(pred: torch.Tensor, ref: torch.Tensor, sr: int = 48000,
            n_fft: int = 4096, fmin: float = 50.0, fmax: float = 16000.0) -> float:
    """Mean |dB| distance between the long-term average spectra of the mono mixes."""
    n = min(pred.shape[-1], ref.shape[-1])
    a, b = _mono(pred[..., :n]), _mono(ref[..., :n])
    return float((_psd_db(a, n_fft, sr, fmin, fmax) - _psd_db(b, n_fft, sr, fmin, fmax)).abs().mean())


@torch.no_grad()
def mel_l1_db(pred: torch.Tensor, ref: torch.Tensor, sr: int = 48000) -> float:
    """log-mel L1 in dB, exactly joint_v6.py:216 (n_fft=2048, hop=480, 128 mels, power=1)."""
    import torchaudio
    n = min(pred.shape[-1], ref.shape[-1])
    mel = torchaudio.transforms.MelSpectrogram(
        sr, n_fft=2048, hop_length=480, n_mels=128, power=1.0).to(pred.device)
    a, b = _mono(pred[..., :n]), _mono(ref[..., :n])
    return (20 / math.log(10)) * float((torch.log(mel(a) + 1e-5) - torch.log(mel(b) + 1e-5)).abs().mean())


@torch.no_grad()
def snr_db(pred: torch.Tensor, ref: torch.Tensor) -> float:
    n = min(pred.shape[-1], ref.shape[-1])
    a, b = pred[..., :n].float(), ref[..., :n].float()
    return 10 * math.log10(b.pow(2).mean().item() / ((a - b).pow(2).mean().item() + 1e-12))


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


@torch.no_grad()
def audio_metrics(pred: torch.Tensor, ref: torch.Tensor, sr: int = 48000) -> dict[str, float]:
    """`pred`/`ref` are [channels, samples] float32 @ 48 kHz (or [samples])."""
    n = min(pred.shape[-1], ref.shape[-1])
    p, r = pred[..., :n].float(), ref[..., :n].float()
    out = {
        "snr_db": snr_db(p, r),
        "wave_corr": _corr(_mono(p), _mono(r)),
        "ltas_db": ltas_db(p, r, sr),
        "mel_l1_db": mel_l1_db(p, r, sr),
    }
    out["stereo_corr"] = _corr(p[0], p[1]) if p.shape[0] == 2 else float("nan")
    return out
