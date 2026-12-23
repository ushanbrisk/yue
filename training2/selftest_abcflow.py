#!/usr/bin/env python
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
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

from yue2.nar import CachedNAR, Chunk, attention as nar_attention
from yue2.protocol import (CODEC_OFFSET, INSTRUCTIONS, LATENT_END, LATENT_PAD, LATENT_START, MUSIC_END,
                           SongRequest, token_prefixes)
from yue2.tokenization_yue2 import YuE2TextTokenizer

from abcflow.common import CONTEXT, CORPUS, FEATS, VOCAB, WIN, WORK, snapshot
from abcflow.data import Prefixes, build_index, build_stats, feat_window, latent_window, load_stats, sem_window
from abcflow.narflow import (ar_tail_attention, flow_loss, flow_loss_naive, load_head, load_model,
                             nar_velocity, prefix_kv, st_embed, tail_ar)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} [{name}] {detail}", flush=True)


# ── data-side checks ─────────────────────────────────────────────────────────

def check_h(index) -> None:
    worst = max(index.values(), key=lambda t: t.prefix_len)
    need = worst.prefix_len + WIN + 1 + (WIN + 2)
    check("h", need <= CONTEXT, f"{len(index)} tracks, longest prefix {worst.prefix_len} ({worst.pid}) "
                                f"-> {need} <= {CONTEXT}")


def check_d(index, tok) -> None:
    rng = np.random.default_rng(0)
    pids = [str(p) for p in rng.choice(sorted(index), size=50, replace=False)]
    bad = []
    for pid in pids:
        r = json.load(open(f"{CORPUS}/{pid}/request.json"))
        abc = [int(v) for v in np.load(f"{CORPUS}/{pid}/abc_tokens.npy")]
        full = token_prefixes(SongRequest(style=r["style"], lyrics=r["lyrics"], cot="full", seed=r["seed"], id=pid),
                              tok, abc)
        if full != [int(v) for v in np.load(f"{CORPUS}/{pid}/prefix.npy")]:
            bad.append(pid)
    r = json.load(open(f"{CORPUS}/{pids[0]}/request.json"))
    off = token_prefixes(SongRequest(style=r["style"], lyrics=r["lyrics"], cot="off", seed=r["seed"], id=pids[0]), tok)
    full = [int(v) for v in np.load(f"{CORPUS}/{pids[0]}/prefix.npy")]
    ok = not bad and INSTRUCTIONS["off"] != INSTRUCTIONS["full"] and off != full[:len(off)]
    check("d", ok, f"{len(pids) - len(bad)}/{len(pids)} prefix.npy == token_prefixes(cot=full); "
                   f"off prefix {len(off)} tokens vs full {len(full)}, instruction differs: "
                   f"{INSTRUCTIONS['off'] != INSTRUCTIONS['full']}")


def check_e(index, path: str) -> None:
    st = load_stats(index, path)  # validates pid list, frame counts and 5 random tracks
    pid = sorted(index)[123]
    x = np.asarray(np.load(f"{FEATS}/{pid}.npy", mmap_mode="r")[3], dtype=np.float32)
    mean, std = st.of(pid)
    ok = bool(np.array_equal(x.mean(0), mean) and np.array_equal(x.std(0), std))
    check("e", ok, f"fresh whole-track pass on {pid} matches {os.path.basename(path)} (np.array_equal)")


# ── model-side checks ────────────────────────────────────────────────────────

def check_a(model, dev, index, prefixes, tol: float | None) -> None:
    """The cached path against both upstream velocity implementations.

    In bf16 the two references already disagree by ~2e-2 (different SDPA kernels),
    so the criterion is the reference-vs-reference floor unless `--fp32` pins it.
    """
    pid = sorted(index)[0]
    ids = prefixes.get(pid, "off")
    T = 64
    y = [int(v) for v in sem_window(pid, 0, T)]
    ar = ids + [c + CODEC_OFFSET for c in y] + [MUSIC_END]
    noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(7))

    engine = CachedNAR(model, Chunk(ar, noise))
    v_ref = engine.velocity(noise.to(dev, model.vae2llm.weight.dtype), 0.0).float()
    engine.close()

    ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
    with torch.no_grad():
        cache = tail_ar(model, ecodec[torch.tensor(y, device=dev)], prefix_kv(model, torch.tensor(ids, device=dev)))
        v_new = nar_velocity(model, cache, noise.to(dev), 0.5).float()

    S = len(ar) + T + 2
    tokens = torch.tensor([ar + [LATENT_START] + [LATENT_PAD] * T + [LATENT_END]], device=dev)
    ar_mask = torch.zeros(1, S, dtype=torch.bool, device=dev)
    ar_mask[0, :len(ar)] = True
    content = torch.zeros(1, S, dtype=torch.bool, device=dev)
    content[0, len(ar) + 1:len(ar) + 1 + T] = True
    v_dense = model.nar_velocity(tokens, ar_mask, ~ar_mask, content, noise.to(dev), 0.0).float()

    rel = lambda a, b: (a - b).norm().item() / b.norm().item()
    e1, e2, floor = rel(v_new, v_ref), rel(v_new, v_dense), rel(v_dense, v_ref)
    lim = tol if tol is not None else max(2e-3, 2 * floor)
    check("a", e1 < lim and e2 < lim,
          f"t=0.5, {T} frames, P={len(ids)}: new vs CachedNAR {e1:.2e}, new vs dense {e2:.2e}, "
          f"dense vs CachedNAR {floor:.2e} (limit {lim:.1e}, {model.vae2llm.weight.dtype})")


def check_b(model, dev, prefixes, pid) -> None:
    ids = prefixes.get(pid, "full")
    P = len(ids)
    t = torch.tensor(ids, device=dev)
    mine = prefix_kv(model, t)
    bb = model.model
    with torch.no_grad():
        x = bb.embed_tokens(t[None])
        cos, sin = bb.rotary_emb(torch.arange(P, device=dev)[None])
        ref = []
        for layer in bb.layers:
            q, k, v = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
            ref.append((k[0], v[0]))
            h = nar_attention(q[0], k[0], v[0], causal=True)
            x = x + layer.self_attn.o_proj(h.flatten(1)[None])
            x = x + layer.mlp(layer.post_attention_layernorm(x))
    ok = all(torch.equal(a, b) and torch.equal(c, d) for (a, c), (b, d) in zip(mine, ref))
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
    T = WIN
    ids = torch.tensor(prefixes.get(pid, cot), device=dev)
    x = torch.tensor(feat_window(pid, 0, T, stats)[None], device=dev)
    z = torch.tensor(latent_window(pid, 0, T), device=dev)
    noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(11)).to(dev)
    ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
    head.eval()  # dropout off, so both passes start from the same tokens
    losses, grads, toks = [], [], []
    for fn in (flow_loss, flow_loss_naive):
        head.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lg = head(x)[0]
        emb, idx = st_embed(lg, ecodec)
        toks.append(idx)
        loss = fn(model, ids, emb, z, 0.5, noise)
        loss.backward()
        losses.append(loss.item())
        grads.append(torch.cat([p.grad.flatten() for p in head.parameters() if p.grad is not None]).float())
        del loss, emb, lg
        torch.cuda.empty_cache()
    dl = abs(losses[0] - losses[1]) / losses[1]
    dg = (grads[0] - grads[1]).norm().item() / grads[1].norm().item()
    same = torch.equal(toks[0], toks[1])
    head.zero_grad(set_to_none=True)
    head.train()
    check("c", same and dl < tol[0] and dg < tol[1],
          f"P={len(ids)} T={T} cot={cot}: cached {losses[0]:.6f} vs naive {losses[1]:.6f} (rel {dl:.1e} < {tol[0]:.0e}); "
          f"head grad rel diff {dg:.1e} < {tol[1]:.0e}; argmax identical: {same}")


def check_f(dev) -> None:
    """fp32 with TF32 off, so the mask logic is tested without any slack."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        g = torch.Generator(device="cpu").manual_seed(3)
        P, Lq, Hq, Hkv, D = 37, 19, 16, 8, 128
        q = torch.randn(Lq, Hq, D, generator=g).to(dev)
        k = torch.randn(P + Lq, Hkv, D, generator=g).to(dev)
        v = torch.randn(P + Lq, Hkv, D, generator=g).to(dev)
        out = ar_tail_attention(q, k, v, P)
        kf, vf = k.repeat_interleave(Hq // Hkv, 1), v.repeat_interleave(Hq // Hkv, 1)
        keep = (torch.arange(P + Lq, device=dev)[None, :] <= torch.arange(Lq, device=dev)[:, None] + P)
        s = torch.einsum("qhd,khd->hqk", q, kf) / math.sqrt(D)
        ref = torch.einsum("hqk,khd->qhd", s.masked_fill(~keep[None], float("-inf")).softmax(-1), vf)
        e = (out - ref).norm().item() / ref.norm().item()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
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
    T = WIN
    ids = torch.tensor(prefixes.get(pid, "full"), device=dev)
    x = torch.tensor(feat_window(pid, 0, T, stats)[None], device=dev)
    z = torch.tensor(latent_window(pid, 0, T), device=dev)
    y = torch.tensor(sem_window(pid, 0, T), device=dev)
    noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(5)).to(dev)
    ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    head.eval()  # dropout off, so the curve is the gradient's doing
    with torch.no_grad():
        oracle = flow_loss(model, ids, ecodec[y], z, 0.5, noise).item()
    losses, top1, backbone_grads, gnorm = [], [], False, 0.0
    for i in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = head(x)[0]
        emb, idx = st_embed(lg, ecodec)
        top1.append((idx == y).float().mean().item())
        loss = flow_loss(model, ids, emb, z, 0.5, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 0:
            gnorm = torch.cat([p.grad.flatten() for p in head.parameters() if p.grad is not None]).norm().item()
        backbone_grads = backbone_grads or any(p.grad is not None for p in model.parameters())
        opt.step()
        losses.append(loss.item())
    head.train()
    check("j", losses[-1] < 0.95 * losses[0] and gnorm > 0 and not backbone_grads,
          f"flow loss {losses[0]:.4f} -> {losses[-1]:.4f} ({losses[-1] / losses[0]:.3f}x in {steps} steps at lr {lr:g}, "
          f"min {min(losses):.4f}) vs oracle {oracle:.4f}; head grad norm {gnorm:.2e}; "
          f"top1 {top1[0]:.3f} -> {top1[-1]:.3f}; backbone grads: {backbone_grads}")


# ── end-to-end arms ──────────────────────────────────────────────────────────

def check_gi() -> None:
    traces, info = {}, {}
    for cot in ("off", "full"):
        out = f"{WORK}/runs/selftest_{cot}"
        r = subprocess.run([sys.executable, f"{HERE}/train_abcflow.py", "--name", f"selftest_{cot}",
                            "--cot", cot, "--smoke", "--trace", "--out", out],
                           capture_output=True, text=True)
        print(r.stdout[-1500:], flush=True)
        if r.returncode != 0:
            check("g", False, f"{cot} arm crashed:\n{r.stderr[-3000:]}")
            check("i", False, f"{cot} arm crashed")
            return
        traces[cot] = json.load(open(f"{out}/trace.json"))
        res = re.search(r"RESULT .*?(\d+)s peak ([\d.]+)G", r.stdout)
        info[cot] = (float(res.group(1)) / 20, float(res.group(2))) if res else (float("nan"), float("nan"))
    check("g", traces["off"] == traces["full"] and len(traces["off"]) == 20,
          f"{len(traces['off'])} steps, both arms identical (pid, window, CE-batch crc)")
    worst_m = max(v[1] for v in info.values())
    check("i", worst_m < 22.0,
          " ".join(f"{cot} {t:.3f}s/step {m:.1f}G" for cot, (t, m) in info.items())
          + f" (8 longest prefixes in the corpus; peak {worst_m:.1f}G < 22G)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-smoke", action="store_true", help="skip g/i (the two 20-step subprocess runs)")
    ap.add_argument("--fp32", action="store_true",
                    help="load the backbone in fp32: a/c get tight tolerances (and c a short prefix); j is skipped")
    ap.add_argument("--stats", default=f"{WORK}/cache/instnorm_stats.npz")
    ap.add_argument("--init", default="/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = not args.fp32  # fp32 mode exists to pin tolerances
    t0 = time.time()

    if not args.skip_smoke:
        check_gi()

    index = build_index()
    check_h(index)
    tok = YuE2TextTokenizer(snapshot("YuE2-3B") + "/qwen.tiktoken")
    check_d(index, tok)
    if not os.path.exists(args.stats):
        build_stats(sorted(index), args.stats)
    check_e(index, args.stats)

    model, _ = load_model(dev, dtype=torch.float32 if args.fp32 else torch.bfloat16)
    head = load_head(args.init, dev)
    prefixes = Prefixes(tok)
    stats = load_stats(index, args.stats)
    pid = sorted(index)[1234]
    check_f(dev)
    check_a(model, dev, index, prefixes, 1e-4 if args.fp32 else None)
    check_b(model, dev, prefixes, pid)
    if args.fp32:  # short prefix keeps the one-pass reference cheap in fp32
        check_c(model, dev, head, prefixes, stats, pid, "off", (1e-4, 1e-3), amp=False)
    else:
        check_c(model, dev, head, prefixes, stats, pid, "full", (5e-2, 1e-1))
        check_j(model, dev, head, prefixes, stats, pid)

    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed in {time.time() - t0:.0f}s"
          + (f" — FAILED: {', '.join(bad)}" if bad else ""), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
