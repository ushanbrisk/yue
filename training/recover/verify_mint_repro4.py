"""Phase 4: how much token error can the reproduction tolerate?"""
import os, glob, json, time
import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/M101/yue2/hf")
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.nar import synthesize

PID = "mf-1-000000"
D = f"/M101/dataset/yue2-minted-corpus/tracks/{PID}"
snap = glob.glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]
prefix = np.load(f"{D}/prefix.npy").astype(np.int64).tolist()
codec = np.load(f"{D}/semantic.npy").astype(np.int64)
ref = np.load(f"{D}/latent.npy").astype(np.float32)
seed = int(json.load(open(f"{D}/request.json"))["seed"])
NB = np.load("/M101/yue2/tok/full/sem_nbr_idx.npy")

model = YuE2ForCausalLM.from_pretrained(
    snap, local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
).eval().to("cuda")


def run(tag, c):
    t0 = time.time()
    with torch.inference_mode():
        out = synthesize(model, prefix, c.tolist(), seed, steps=32).float().cpu().numpy()
    d = out - ref
    corr = np.mean([np.corrcoef(out[:, k], ref[:, k])[0, 1] for k in range(64)])
    print(f"[{tag:34s}] {time.time()-t0:3.0f}s  rel_fro {np.linalg.norm(d)/np.linalg.norm(ref):.3e}  corr {corr:.5f}", flush=True)


rng = np.random.default_rng(0)
T = len(codec)
for p in (0.01, 0.10, 0.50, 0.82):
    m = rng.random(T) < p
    c = codec.copy(); c[m] = NB[codec[m], 0]
    run(f"{int(p*100):2d}% frames -> nearest nbr", c)
    c = codec.copy(); c[m] = rng.integers(0, 32768, size=int(m.sum()))
    run(f"{int(p*100):2d}% frames -> random token", c)
print("DONE", flush=True)
