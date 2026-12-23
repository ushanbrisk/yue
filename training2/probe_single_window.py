"""What does flow-loss-only optimisation do to a single window?  (FINDINGS.md §2.1)

    python training2/probe_single_window.py     # ~2.5 min

Prints the flow MSE of head / oracle / random / zero-emb tokens on one window at
t=0.5, then flow-loss-only curves at three learning rates.  The head is reloaded
between curves, so they are independent.
"""
import torch

from yue2.protocol import CODEC_OFFSET

from abcflow.common import VOCAB, WIN, WORK
from abcflow.data import Prefixes, build_index, feat_window, latent_window, load_stats, sem_window
from abcflow.narflow import flow_loss, load_head, load_model, st_embed

INIT = "/M101/yue2/tok/full/tokenizer_head_joint_v9.safetensors"
dev = "cuda"
index = build_index(verbose=False)
model, tok = load_model(dev)
prefixes = Prefixes(tok)
stats = load_stats(index, f"{WORK}/cache/instnorm_stats.npz")
pid = sorted(index)[1234]
T = WIN
ids = torch.tensor(prefixes.get(pid, "full"), device=dev)
x = torch.tensor(feat_window(pid, 0, T, stats)[None], device=dev)
z = torch.tensor(latent_window(pid, 0, T), device=dev)
y = torch.tensor(sem_window(pid, 0, T), device=dev)
noise = torch.randn(T, 64, generator=torch.Generator(device="cpu").manual_seed(5)).to(dev)
ecodec = model.model.embed_tokens.weight[CODEC_OFFSET:CODEC_OFFSET + VOCAB]

head = load_head(INIT, dev).eval()
with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = head(x)[0]
    idx = lg.float().argmax(-1)
    top1 = (idx == y).float().mean().item()
    l_head = flow_loss(model, ids, ecodec[idx], z, 0.5, noise).item()
    l_oracle = flow_loss(model, ids, ecodec[y], z, 0.5, noise).item()
    l_rand = flow_loss(model, ids, ecodec[torch.randint(0, VOCAB, (T,), device=dev)], z, 0.5, noise).item()
    l_zero = flow_loss(model, ids, torch.zeros(T, 2048, device=dev, dtype=ecodec.dtype), z, 0.5, noise).item()
print(f"window {pid} t=0.5: head {l_head:.4f} (top1 {top1:.3f}) oracle {l_oracle:.4f} "
      f"random {l_rand:.4f} zero-emb {l_zero:.4f}", flush=True)

for lr, steps in ((1e-4, 100), (3e-4, 60), (1e-3, 40)):
    head = load_head(INIT, dev).eval()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    curve, first = [], None
    for i in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = head(x)[0]
        emb, idx = st_embed(lg, ecodec)
        if first is None:
            first = idx
        loss = flow_loss(model, ids, emb, z, 0.5, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        curve.append(loss.item())
        if i % 10 == 9:
            print(f"  lr {lr:g} step {i + 1:3d} loss {loss.item():.4f} "
                  f"top1 {(idx == y).float().mean().item():.3f}", flush=True)
    print(f"lr {lr:g}: {curve[0]:.4f} -> {curve[-1]:.4f} ({curve[-1] / curve[0]:.3f}x in {steps} steps, "
          f"min {min(curve):.4f}), top1 -> {(idx == y).float().mean().item():.3f}, "
          f"{int((idx != first).sum())}/{T} argmax tokens changed", flush=True)
