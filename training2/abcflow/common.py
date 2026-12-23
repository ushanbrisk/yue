"""Shared paths, constants and checkpoint IO for the abcflow trainer.

`load_ckpt` is copied verbatim from the community release
`/M101/yue2/scripts/ckpt_io.py` so head checkpoints load exactly as they do there.
"""
from __future__ import annotations

import glob
import hashlib
import os

os.environ.setdefault("HF_HOME", "/M101/yue2/hf")

import torch

CORPUS = os.environ.get("ABCFLOW_CORPUS", "/M101/dataset/yue2-minted-corpus/tracks")
FEATS = os.environ.get("ABCFLOW_FEATS", "/M101/yue2/tok/full/feats")
WORK = os.environ.get("ABCFLOW_WORK", "/M101/yue2/abcflow")
NBR_IDX = os.environ.get("ABCFLOW_NBR_IDX", "/M101/yue2/tok/full/sem_nbr_idx.npy")
NBR_COS = os.environ.get("ABCFLOW_NBR_COS", "/M101/yue2/tok/full/sem_nbr_cos.npy")

# head geometry (community tokenizer_head_joint_v9: 8-layer d=512 TransformerEncoder)
VOCAB = 32768
WIN = 512
D, L, H = 512, 8, 8
MERT_DIM = 1024
LATENT_DIM = 64
CONTEXT = 24576


def snapshot(name: str) -> str:
    """First local snapshot of an m-a-p model (same selection rule as the community scripts)."""
    matches = sorted(glob.glob(f"/M101/yue2/hf/hub/models--m-a-p--{name}/snapshots/*"))
    if not matches:
        raise FileNotFoundError(f"no local snapshot for m-a-p/{name}")
    return matches[0]


def held(pid: str) -> bool:
    """Community 5% minted hold-out rule (joint.py:197) — kept identical so arms stay comparable."""
    return int(hashlib.md5(pid.encode()).hexdigest(), 16) % 20 == 0


def load_ckpt(path, map_location="cpu"):
    """Copied verbatim from /M101/yue2/scripts/ckpt_io.py (community release)."""
    if not str(path).endswith(".safetensors"): return torch.load(path, map_location=map_location, weights_only=False)
    from safetensors.torch import load_file; from safetensors import safe_open
    t=load_file(path, device=str(map_location))
    with safe_open(path, "pt") as f: meta=f.metadata() or {}
    if any(k.endswith(".lora_A") for k in t):
        prefix="nar_" if any(".nar_self_attn." in k for k in t) else ""
        layers=sorted({int(k.split(".")[1]) for k in t if k.startswith("layers.")}); lora=[]
        for L_ in layers:
            for blk,proj in _mods(prefix): lora+=[t[f"layers.{L_}.{blk}.{proj}.lora_A"], t[f"layers.{L_}.{blk}.{proj}.lora_B"]]
        out={"lora":lora, "rank":int(meta.get("rank", lora[0].shape[0]))}
        if prefix: out["io"]={m:{k.split(".",1)[1]:v for k,v in t.items() if k.startswith(m+".")} for m in ("vae2llm","llm2vae")}
        return out
    return {"model":t, "cfg":{"instnorm": meta.get("input","").find("instnorm=true")>=0}}


def _mods(prefix):
    return [(f"{prefix}self_attn",n) for n in ("q_proj","k_proj","v_proj","o_proj")]+[(f"{prefix}mlp",n) for n in ("gate_proj","up_proj","down_proj")]
