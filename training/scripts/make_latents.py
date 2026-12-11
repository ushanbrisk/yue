#!/usr/bin/env python3
"""Step 2 - VAE encoder: waveform -> acoustic latent [T, 64].

This is the label the NAR (flow-matching) branch regresses. It uses the
released ``m-a-p/YuE2-Vae`` encoder, so it is exact - no approximation, no
community model in the loop.

Contract (src/yue2/modeling_vae.py:488):

  * input  : FP32 stereo ``[B, 2, S]`` at 48 kHz
  * output : FP32 ``[B, 64, T]`` where ``T = S // 1920`` (25 Hz)
  * the posterior *mean* is used (``sample=False``) so the result is
    reproducible; ``sample=True`` draws from the posterior instead.

usage:
    python make_latents.py --labels data/labels [--device cuda] [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (DOWNSAMPLE, expected_frames, iter_song_ids, load_audio_48k,  # noqa: E402
                    read_json, snapshot, to_stereo_tensor, write_json)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Label root produced by prepare_audio.py")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-seconds", type=float, default=60.0,
                        help="Encode in chunks of this length to bound peak memory")
    parser.add_argument("--limit", type=int, help="Only process the first N songs")
    args = parser.parse_args()

    import torch
    from yue2.modeling_vae import YuE2VAE

    vae = YuE2VAE.from_pretrained(snapshot("m-a-p/YuE2-Vae"), decoder_only=False,
                                   device=args.device, local_files_only=True)
    print(f"VAE encoder ready on {args.device}", flush=True)

    song_ids = list(iter_song_ids(args.labels))
    if args.limit:
        song_ids = song_ids[:args.limit]

    done = failed = 0
    for song_id in song_ids:
        directory = args.labels / song_id
        target = directory / "latent.npy"
        if target.is_file():
            continue
        meta = read_json(directory / "meta.json")
        try:
            mono, sr = load_audio_48k(meta["source_path"])
            chunk = int(round(args.chunk_seconds * sr))
            if chunk % DOWNSAMPLE:
                raise ValueError(f"--chunk-seconds must be a multiple of 0.04 s, got {args.chunk_seconds}")
            pieces = []
            with torch.inference_mode():
                for start in range(0, len(mono), chunk):
                    segment = mono[start:start + chunk]
                    if len(segment) < DOWNSAMPLE:
                        break
                    latent = vae.encode(to_stereo_tensor(segment))
                    pieces.append(latent[0].T.contiguous().cpu())
            latent = torch.cat(pieces, dim=0).numpy().astype(np.float32)
            want = expected_frames(len(mono))
            if latent.shape[0] != want:
                raise ValueError(f"frame count {latent.shape[0]} != expected {want}")
            np.save(target, latent)
            write_json(directory / "latent.json", {
                "shape": list(latent.shape),
                "dtype": "float32",
                "source": "YuE2-Vae encoder posterior mean",
                "frame_rate": 25,
            })
            done += 1
            print(f"{song_id}: latent {latent.shape} ({latent.shape[0] * 0.04:.1f}s)", flush=True)
        except Exception as exc:
            failed += 1
            write_json(directory / "latent_error.json", {"error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {song_id}: {exc}", file=sys.stderr)

    print(f"latents done: {done} written, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
