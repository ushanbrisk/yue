#!/usr/bin/env python3
"""Step 3 - semantic tokens: waveform -> 32,768-way YuE2 semantic codes.

This is the one label YuE2 does **not** ship a tool for. The official
semantic tokenizer (MERT2 + CVQ-VAE + 32,768-entry codebook) was never
released; ``src/yue2/modeling_vae.py:496`` says so explicitly.

What this script uses instead is the community head published by Mothersuperior:

    MERT-v2-FullSong, hidden_states[20]  (24 kHz mono -> 25 Hz, 1024-d)
      -> per-track instance normalisation
      -> 8-layer TransformerEncoder (d=512, 8 heads, ffn=2048, norm_first, gelu)
      -> Linear(512 -> 32768)
      -> argmax  ==  one YuE2 semantic code per 40 ms frame

The head predicts the *official* code ids (same id space as the released
checkpoint), so the output can be fed straight into YuE2's embedding table.
It is not exact: measured top-1 against official tokens is ~17-19%.

usage:
    python make_semantic.py --labels data/labels [--device cuda]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (FRAME_RATE, MERT_SR, VOCAB_SIZE, iter_song_ids,  # noqa: E402
                    load_audio_48k, read_json, resample, write_json)

MERT_REPO = "m-a-p/MERT-v2-FullSong"
HEAD_REPO = "Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4"
HEAD_FILES = {
    "v9": "tokenizer_head_joint_v9.safetensors",
    "v8": "tokenizer_head_joint_v8.safetensors",
    "v5": "tokenizer_head_v5_30k.safetensors",
    "v4": "tokenizer_head_joint_v4.safetensors",
}
MERT_LAYER = 20          # hidden_states[20] == output of block 21
WINDOW = 512             # head context window, in 25 Hz frames
STRIDE = WINDOW // 2
TRIM = WINDOW // 4
HEAD_DIM = 1024
HEAD_D = 512
HEAD_LAYERS = 8
HEAD_HEADS = 8


def build_head(device):
    """Instantiate the community tokenizer head and load its published weights."""
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file

    class TokenizerHead(nn.Module):
        def __init__(self, din):
            super().__init__()
            self.inp = nn.Linear(din, HEAD_D)
            self.pos = nn.Parameter(torch.zeros(1, WINDOW, HEAD_D))
            layer = nn.TransformerEncoderLayer(
                HEAD_D, HEAD_HEADS, 4 * HEAD_D, dropout=0.1, batch_first=True,
                norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, HEAD_LAYERS)
            self.norm = nn.LayerNorm(HEAD_D)
            self.head = nn.Linear(HEAD_D, VOCAB_SIZE)

        def forward(self, x):
            return self.head(self.norm(self.enc(self.inp(x) + self.pos[:, :x.shape[1]])))

    path = head_weights()
    state = load_file(path, device=str(device))
    model = TokenizerHead(HEAD_DIM).to(device).eval()
    model.load_state_dict(state)
    return model


def head_weights() -> Path:
    """Locate (and download once) the published tokenizer-head weights."""
    from huggingface_hub import hf_hub_download
    import os
    filename = os.environ.get("YUE2_SEMANTIC_HEAD", HEAD_FILES["v9"])
    if Path(filename).is_file():
        return Path(filename)
    return Path(hf_hub_download(HEAD_REPO, filename, repo_type="model"))


def mert_features(mono24, processor, mert, device):
    """MERT-v2 layer-20 features at exactly 25 Hz for one track."""
    import torch

    chunk = MERT_SR * 30
    pieces = [mono24[s:s + chunk] for s in range(0, len(mono24), chunk)]
    pieces = [p for p in pieces if len(p) >= MERT_SR]
    full = [p for p in pieces if len(p) == chunk]
    tail = [p for p in pieces if len(p) < chunk]

    features = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for group in ([full] if full else []) + [[t] for t in tail]:
            batch = processor([g.numpy() for g in group], sampling_rate=MERT_SR, return_tensors="pt")
            batch = {k: v.to(device) for k, v in batch.items()}
            hidden = mert(**batch, output_hidden_states=True).hidden_states[MERT_LAYER]
            features.append(hidden.reshape(-1, HEAD_DIM))

    if not features:
        raise ValueError("track shorter than one second of audio")
    stacked = torch.cat(features, 0).float()

    frames = int(round(len(mono24) / MERT_SR * FRAME_RATE))
    resampled = torch.nn.functional.interpolate(
        stacked.T[None], size=frames, mode="linear", align_corners=False)[0].T
    return resampled.cpu().numpy()


def instance_normalise(features):
    """Per-track, per-dimension standardisation (the head's declared input mode)."""
    x = features.astype(np.float32)
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-5)


def predict_tokens(head, features, device):
    """Windowed argmax decoding, identical to the community's ar_prep.py."""
    import torch

    total = len(features)
    out = np.zeros(total, dtype=np.int64)
    starts = list(range(0, max(1, total - WINDOW + 1), STRIDE))
    if starts[-1] + WINDOW < total:
        starts.append(max(0, total - WINDOW))

    with torch.inference_mode():
        for start in starts:
            window = features[start:start + WINDOW]
            length = len(window)
            if length < WINDOW:
                window = np.pad(window, ((0, WINDOW - length), (0, 0)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(torch.tensor(window[None], device=device))[0, :length]
            predicted = logits.float().argmax(-1).cpu().numpy()
            low = start + (0 if start == 0 else TRIM)
            high = start + length - (0 if start + length >= total else TRIM)
            out[low:high] = predicted[low - start:high - start]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    processor = AutoFeatureExtractor.from_pretrained(MERT_REPO, trust_remote_code=True)
    mert = AutoModel.from_pretrained(MERT_REPO, trust_remote_code=True).to(args.device).eval()
    head = build_head(args.device)
    print(f"MERT + tokenizer head ready on {args.device}", flush=True)

    song_ids = list(iter_song_ids(args.labels))
    if args.limit:
        song_ids = song_ids[:args.limit]

    done = failed = 0
    for song_id in song_ids:
        directory = args.labels / song_id
        target = directory / "semantic.npy"
        if target.is_file():
            continue
        meta = read_json(directory / "meta.json")
        try:
            mono48, sr = load_audio_48k(meta["source_path"])
            mono24 = resample(mono48, sr, MERT_SR)
            features = mert_features(mono24, processor, mert, args.device)
            tokens = predict_tokens(head, instance_normalise(features), args.device)
            if tokens.min() < 0 or tokens.max() >= VOCAB_SIZE:
                raise ValueError("token id outside the 32,768 codebook")
            np.save(target, tokens.astype(np.int32))
            write_json(directory / "semantic.json", {
                "shape": list(tokens.shape),
                "dtype": "int32",
                "id_range": [0, VOCAB_SIZE - 1],
                "source": f"{HEAD_REPO} tokenizer head on {MERT_REPO} layer {MERT_LAYER}",
                "frame_rate": FRAME_RATE,
            })
            done += 1
            print(f"{song_id}: semantic {tokens.shape} ({tokens.shape[0] * 0.04:.1f}s)", flush=True)
        except Exception as exc:
            failed += 1
            write_json(directory / "semantic_error.json", {"error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {song_id}: {exc}", file=sys.stderr)

    print(f"semantic tokens done: {done} written, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
