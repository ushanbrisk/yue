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
import torch
import torch.nn.functional as F

from yue2.protocol import ABC_END, ABC_START, CODEC_OFFSET

from abcflow.common import VOCAB, WIN, WORK, held
from abcflow.data import (Prefixes, build_index, eval_windows, feat_window, latent_window,
                          load_stats, sem_window, shift_abc)
from abcflow.narflow import load_head, load_model, nar_velocity, prefix_kv, tail_ar

INIT = "/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors"
TS = (0.2, 0.5, 0.8)
FILLER = 198  # "\n"
dev = "cuda"
index = build_index(verbose=False)
model, tok = load_model(dev)
prefixes = Prefixes(tok)
stats = load_stats(index, f"{WORK}/cache/instnorm_stats.npz")
head = load_head(INIT, dev).eval()
ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]


def arms_of(pid: str) -> dict[str, list[int]]:
    full = prefixes.get(pid, "full")
    i, j = full.index(ABC_START), full.index(ABC_END)
    return {
        "off": prefixes.get(pid, "off"),
        "full": full,
        "shift": shift_abc(full),
        "pad": full[:i + 1] + [FILLER] * (j - i - 1) + full[j:],
        "noabc": full[:i + 1] + full[j:],
    }


val = [index[p] for p in sorted(index) if held(p)][:4]
acc: dict[tuple[str, str, float], list[float]] = {}
top1s = []
with torch.no_grad():
    for tr in val:
        pkv = {k: prefix_kv(model, torch.tensor(ids, device=dev)) for k, ids in arms_of(tr.pid).items()}
        for i, s in enumerate(eval_windows(tr, WIN)):
            x = torch.tensor(feat_window(tr.pid, s, WIN, stats)[None], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                idx = head(x)[0].float().argmax(-1)
            y = torch.tensor(sem_window(tr.pid, s, WIN), device=dev)
            top1s.append((idx == y).float().mean().item())
            x1 = torch.tensor(latent_window(tr.pid, s, WIN), device=dev)
            noise = torch.randn(WIN, 64, generator=torch.Generator(device="cpu").manual_seed(123 + i)).to(dev)
            embs = {"oracle": ecodec[y], "head": ecodec[idx],
                    "random": ecodec[torch.randint(0, VOCAB, (WIN,), device=dev)],
                    "zero": torch.zeros(WIN, 2048, device=dev, dtype=ecodec.dtype)}
            for arm, cache_kv in pkv.items():
                for name, e in embs.items():
                    cache = tail_ar(model, e, cache_kv)
                    for t in TS:
                        v = nar_velocity(model, cache, t * noise + (1 - t) * x1, t).float()
                        acc.setdefault((arm, name, t), []).append(F.mse_loss(v, noise - x1).item())
                    del cache
        del pkv
        torch.cuda.empty_cache()

n = len(top1s)
print(f"{n} windows from {len(val)} val tracks, head top1 {sum(top1s) / n:.3f}", flush=True)
print(f"{'arm':6s} {'tokens':7s} " + " ".join(f"t={t:<5}" for t in TS))
for arm in ("off", "full", "shift", "pad", "noabc"):
    for name in ("oracle", "head", "random", "zero"):
        row = " ".join(f"{sum(acc[(arm, name, t)]) / n:<7.4f}" for t in TS)
        print(f"{arm:6s} {name:7s} {row}")
