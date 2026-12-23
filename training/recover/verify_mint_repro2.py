"""Phase 2: (a) is synthesize bit-deterministic on this machine? (b) does the reproduced latent decode to the shipped audio.flac?"""
import os, glob, json, time
import numpy as np
import torch
import soundfile as sf

os.environ.setdefault("HF_HOME", "/M101/yue2/hf")
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.nar import synthesize

PID = "mf-1-000000"
D = f"/M101/dataset/yue2-minted-corpus/tracks/{PID}"
snap = glob.glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]
vsnap = glob.glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-Vae/snapshots/*")[0]

req = json.load(open(f"{D}/request.json"))
prefix = np.load(f"{D}/prefix.npy").astype(np.int64).tolist()
codec = np.load(f"{D}/semantic.npy").astype(np.int64).tolist()
seed = int(req["seed"])
prev = np.load("/tmp/repro_latent.npy")

# ---- (a) determinism on this machine
model = YuE2ForCausalLM.from_pretrained(
    snap, local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
).eval().to("cuda")
t0 = time.time()
with torch.inference_mode():
    again = synthesize(model, prefix, codec, seed, steps=32).float().cpu().numpy()
print(f"[determinism] rerun {time.time()-t0:.0f}s  max|rerun-prev| {np.abs(again-prev).max():.3e}  "
      f"identical={bool(np.array_equal(again, prev))}", flush=True)
del model
torch.cuda.empty_cache()

# ---- (b) decode the reproduced latent and compare with the shipped flac
from yue2.modeling_vae import YuE2VAE
vae = YuE2VAE.from_pretrained(vsnap, decoder_only=True, device="cuda", local_files_only=True)
z = torch.tensor(prev).T[None].contiguous()          # [1,64,T]
t0 = time.time()
with torch.inference_mode():
    audio = vae.decode_tiled(z, core_frames=1024, halo_frames=16, output_device="cpu")
print(f"[decode] {time.time()-t0:.0f}s  audio {tuple(audio.shape)}", flush=True)
mine = audio[0].float().clamp(-1, 1).T.numpy()       # [S,2]
ref, sr = sf.read(f"{D}/audio.flac", dtype="float32")
print(f"shipped flac {ref.shape} sr {sr} | mine {mine.shape}")
n = min(len(ref), len(mine))
d = mine[:n] - ref[:n]
snr = 10 * np.log10((ref[:n] ** 2).sum() / max((d ** 2).sum(), 1e-20))
print(f"[audio] n {n} (len diff {len(ref)-len(mine)})  max|d| {np.abs(d).max():.4f}  "
      f"mean|d| {np.abs(d).mean():.5f}  SNR {snr:.2f} dB  corr {np.corrcoef(mine[:n].ravel(), ref[:n].ravel())[0,1]:.6f}")
print("DONE", flush=True)
