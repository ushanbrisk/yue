"""Verify (prefix, semantic token, seed) -> latent -> audio for ONE minted track.

usage:  verify_mint_repro_pid.py [PID]        # default mf-1-020657

Reads only /M101/dataset/yue2-minted-corpus/tracks/<PID>/ and the local HF snapshots; writes nothing.
Checks, in one go:
  1. synthesize(prefix.npy, semantic.npy, seed) vs the shipped latent.npy  (+ wrong-seed control)
  2. whether attention="sdpa" and attention="flash" give the same latent (bit-identical?)
  3. the reproduced latent, VAE-decoded, vs the shipped audio.flac
  4. the shipped latent.npy, VAE-decoded, vs the shipped audio.flac  (isolates the NAR step)
"""
import os, sys, glob, json, time
import numpy as np
import torch
import soundfile as sf

os.environ.setdefault("HF_HOME", "/M101/yue2/hf")
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.nar import synthesize, song_chunks
from yue2.modeling_vae import YuE2VAE

PID = sys.argv[1] if len(sys.argv) > 1 else "mf-1-020657"
D = f"/M101/dataset/yue2-minted-corpus/tracks/{PID}"
snap = glob.glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-3B/snapshots/*")[0]
vsnap = glob.glob("/M101/yue2/hf/hub/models--m-a-p--YuE2-Vae/snapshots/*")[0]

req = json.load(open(f"{D}/request.json"))
cfg = json.load(open(f"{D}/config.json"))
res = json.load(open(f"{D}/result.json"))
prefix = np.load(f"{D}/prefix.npy").astype(np.int64).tolist()
codec = np.load(f"{D}/semantic.npy").astype(np.int64).tolist()
ref = np.load(f"{D}/latent.npy").astype(np.float32)
seed = int(req["seed"])
steps = cfg["generation"]["ode_steps"]
print(f"pid {PID} seed {seed} cot {req['cot']} cfg_scale {req['cfg_scale']} steps {steps} "
      f"method {cfg['generation']['ode_method']} attn(corpus) {res['timing']['semantic']['attention']}", flush=True)
print(f"prefix {len(prefix)} codec {len(codec)} latent {ref.shape}", flush=True)
print("chunks", [(len(c.ar_tokens), tuple(c.noise.shape)) for c in song_chunks(prefix, codec, seed)], flush=True)
print(f"ref latent: mean|x| {np.abs(ref).mean():.4f} std {ref.std():.4f} fro {np.linalg.norm(ref):.2f}", flush=True)

t0 = time.time()
model = YuE2ForCausalLM.from_pretrained(
    snap, local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
).eval().to("cuda")
print(f"model loaded {time.time()-t0:.0f}s", flush=True)


def cmp(tag, out):
    out = out.float().cpu().numpy()
    d = out - ref
    rel = np.linalg.norm(d) / np.linalg.norm(ref)
    corr = np.mean([np.corrcoef(out[:, k], ref[:, k])[0, 1] for k in range(ref.shape[1])])
    print(f"[{tag}] rel_fro {rel:.4e}  corr {corr:.6f}  mean|d| {np.abs(d).mean():.4e}  "
          f"max|d| {np.abs(d).max():.4e}", flush=True)
    return out


def run(tag, sd, attn):
    t0 = time.time()
    with torch.inference_mode():
        out = synthesize(model, prefix, codec, sd, steps=steps, attention=attn)
    print(f"  synthesize({tag}) {time.time()-t0:.0f}s", flush=True)
    return cmp(tag, out)


o_sdpa = run("correct seed, sdpa", seed, "sdpa")
try:
    o_flash = run("correct seed, flash", seed, "flash")
except Exception as e:
    print(f"  flash unavailable: {type(e).__name__}: {e}", flush=True)
    o_flash = None
run("wrong seed (seed+1), sdpa", seed + 1, "sdpa")
print(f"sdpa vs flash identical: {bool(o_flash is not None and np.array_equal(o_sdpa, o_flash))}", flush=True)
del model
torch.cuda.empty_cache()

vae = YuE2VAE.from_pretrained(vsnap, decoder_only=True, device="cuda", local_files_only=True)
refa, sr = sf.read(f"{D}/audio.flac", dtype="float32")
print(f"shipped flac {refa.shape} sr {sr}", flush=True)


def dec(tag, lat):
    z = torch.tensor(lat).T[None].contiguous()          # [1,64,T]
    t0 = time.time()
    with torch.inference_mode():
        a = vae.decode_tiled(z, core_frames=cfg["vae_core_frames"], halo_frames=cfg["vae_halo_frames"],
                             output_device="cpu")
    mine = a[0].float().clamp(-1, 1).T.numpy()          # [S,2]
    n = min(len(refa), len(mine))
    d = mine[:n] - refa[:n]
    snr = 10 * np.log10((refa[:n] ** 2).sum() / max((d ** 2).sum(), 1e-20))
    print(f"[{tag}] {time.time()-t0:.0f}s  len diff {len(refa)-len(mine)}  max|d| {np.abs(d).max():.4f}  "
          f"mean|d| {np.abs(d).mean():.6f}  SNR {snr:.2f} dB  "
          f"corr {np.corrcoef(mine[:n].ravel(), refa[:n].ravel())[0,1]:.6f}", flush=True)
    return mine


m1 = dec("repro latent (sdpa) -> flac", o_sdpa)
if o_flash is not None:
    dec("repro latent (flash) -> flac", o_flash)
m2 = dec("shipped latent.npy -> flac", ref)
n = min(len(m1), len(m2))
print(f"repro-audio vs shipped-latent-audio: max|d| {np.abs(m1[:n]-m2[:n]).max():.4f} "
      f"mean|d| {np.abs(m1[:n]-m2[:n]).mean():.6f}", flush=True)
print("DONE", flush=True)
