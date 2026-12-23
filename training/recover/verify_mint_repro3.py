"""Phase 3: sensitivity — how much does ONE wrong token change the reproduced latent?"""
import os, glob, json, time
import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/M101/yue2/hf")
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.nar import synthesize

PID = "mf-1-000000"
D = f"/M101/dataset/yue2-minted-corpus/tracks/{PID}"
snap = glob.glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]
req = json.load(open(f"{D}/request.json"))
prefix = np.load(f"{D}/prefix.npy").astype(np.int64).tolist()
codec = np.load(f"{D}/semantic.npy").astype(np.int64)
ref = np.load(f"{D}/latent.npy").astype(np.float32)
seed = int(req["seed"])
NB = np.load("/M101/yue2/tok/full/sem_nbr_idx.npy")
base = np.load("/tmp/repro_latent.npy")

model = YuE2ForCausalLM.from_pretrained(
    snap, local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
).eval().to("cuda")


def run(tag, c):
    t0 = time.time()
    with torch.inference_mode():
        out = synthesize(model, prefix, c.tolist(), seed, steps=32).float().cpu().numpy()
    d = out - ref
    corr = np.mean([np.corrcoef(out[:, k], ref[:, k])[0, 1] for k in range(64)])
    loc = np.linalg.norm(d[2950:3050]) / np.linalg.norm(ref[2950:3050])
    far = np.linalg.norm(d[5000:6000]) / np.linalg.norm(ref[5000:6000])
    print(f"[{tag}] {time.time()-t0:.0f}s  rel_fro {np.linalg.norm(d)/np.linalg.norm(ref):.3e}  "
          f"corr {corr:.5f}  | local(2950:3050) {loc:.3e}  | far(5000:6000) {far:.3e}", flush=True)


print(f"baseline (no error): rel_fro {np.linalg.norm(base-ref)/np.linalg.norm(ref):.3e}", flush=True)
c1 = codec.copy(); c1[3000] = NB[codec[3000], 0]          # swap one token for its nearest neighbour
print(f"token 3000: {codec[3000]} -> nearest neighbour {c1[3000]}", flush=True)
run("1 token -> nearest neighbour", c1)
c2 = codec.copy(); c2[3000] = (codec[3000] + 12345) % 32768   # swap one token for an unrelated one
run("1 token -> unrelated", c2)
print("DONE", flush=True)
