"""Verify: does synthesize(prefix.npy, semantic.npy, seed) reproduce the minted latent.npy?"""
import os, glob, json, time
import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/M101/yue2/hf")
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.nar import synthesize, song_chunks
from yue2.protocol import CODEC_OFFSET, MUSIC_END, ABC_END, MUSIC_START, CONTEXT

PID = "mf-1-000000"
D = f"/M101/dataset/yue2-minted-corpus/tracks/{PID}"
snap = glob.glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]

req = json.load(open(f"{D}/request.json"))
prefix = np.load(f"{D}/prefix.npy").astype(np.int64)
codec = np.load(f"{D}/semantic.npy").astype(np.int64)
ref = np.load(f"{D}/latent.npy").astype(np.float32)
seed = int(req["seed"])
print(f"pid {PID} seed {seed} cot {req['cot']} cfg_scale {req['cfg_scale']}")
print(f"prefix {prefix.shape} tail {prefix[-4:].tolist()} (ABC_END={ABC_END}, MUSIC_START={MUSIC_START})")
print(f"codec {codec.shape} range [{codec.min()},{codec.max()}]  latent {ref.shape}")
chunks = song_chunks(prefix.tolist(), codec.tolist(), seed)
print(f"chunks {[(c.ar_tokens[0], len(c.ar_tokens), c.noise.shape) for c in chunks]}")

model = YuE2ForCausalLM.from_pretrained(
    snap, local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
).eval().to("cuda")
print("model loaded", flush=True)


def cmp(tag, out):
    out = out.float().cpu().numpy()
    d = out - ref
    rel = np.linalg.norm(d) / np.linalg.norm(ref)
    corr = np.mean([np.corrcoef(out[:, k], ref[:, k])[0, 1] for k in range(ref.shape[1])])
    print(f"[{tag}] max|d| {np.abs(d).max():.3e}  mean|d| {np.abs(d).mean():.3e}  "
          f"rel_fro {rel:.3e}  mean per-dim corr {corr:.5f}", flush=True)
    return out


t0 = time.time()
with torch.inference_mode():
    out = synthesize(model, prefix.tolist(), codec.tolist(), seed, steps=32)
print(f"synthesize(seed={seed}) {time.time()-t0:.0f}s  out {tuple(out.shape)}", flush=True)
np.save("/tmp/repro_latent.npy", out.float().cpu().numpy())
o1 = cmp("correct seed", out)

t0 = time.time()
with torch.inference_mode():
    out2 = synthesize(model, prefix.tolist(), codec.tolist(), seed + 1, steps=32)
print(f"synthesize(seed={seed+1}) {time.time()-t0:.0f}s", flush=True)
o2 = cmp("wrong seed", out2)

# scale references
print(f"ref: mean|x| {np.abs(ref).mean():.4f}  std {ref.std():.4f}  fro {np.linalg.norm(ref):.2f}")
print(f"correct-seed vs wrong-seed: rel_fro {np.linalg.norm(o1-o2)/np.linalg.norm(ref):.3e}")
print("DONE", flush=True)
