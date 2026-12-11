#!/usr/bin/env python3
"""Step 0 - index raw recordings and record their provenance.

The pipeline never rewrites the source audio. This script only measures each
file and writes ``meta.json`` into ``<out>/<song_id>/`` so the later label
steps know where the audio lives, how long it is, and whether it is lossless.

Why lossless matters: the community traced a permanent high-frequency "veil"
in their generations back to MP3-sourced training data. Compression artefacts
get learned in and are almost impossible to remove afterwards, so MP3 inputs
are reported here and can be filtered out at manifest time.

usage:
    python prepare_audio.py --src /path/to/music --out data/labels
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DOWNSAMPLE, TARGET_SR, expected_frames, write_json  # noqa: E402

AUDIO_SUFFIXES = {".mp3", ".flac", ".wav", ".aiff", ".aif", ".ogg", ".m4a", ".opus", ".wma"}
LOSSLESS_SUFFIXES = {".flac", ".wav", ".aiff", ".aif"}


def song_id_for(path: Path, root: Path) -> str:
    """Derive a filename-safe song id (SongRequest requires [A-Za-z0-9][A-Za-z0-9_.-]{0,179})."""
    relative = path.relative_to(root)
    raw = "__".join(relative.with_suffix("").parts)
    safe = "".join(c if (c.isalnum() and c.isascii()) or c in "_.-" else "_" for c in raw)
    safe = safe.strip("_") or "song"
    return safe[:180]


def probe(path: Path):
    import soundfile as sf
    info = sf.info(path)
    return info.samplerate, info.channels, info.frames, info.format


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Directory holding the source recordings")
    parser.add_argument("--out", type=Path, required=True, help="Label root; one sub-directory per song")
    parser.add_argument("--min-seconds", type=float, default=30.0,
                        help="Drop recordings shorter than this (too short to transcribe)")
    parser.add_argument("--allow-lossy", action="store_true",
                        help="Keep MP3/OGG sources. Off by default because of the compression-artefact red line.")
    args = parser.parse_args()

    if not args.src.is_dir():
        raise SystemExit(f"--src is not a directory: {args.src}")
    args.out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.src.rglob("*")
                   if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        raise SystemExit(f"No audio files found under {args.src}")

    kept = skipped = lossy = 0
    for path in files:
        try:
            sr, channels, frames, fmt = probe(path)
        except Exception as exc:                      # unreadable file
            print(f"SKIP {path.name}: {exc}", file=sys.stderr)
            skipped += 1
            continue

        seconds = frames / sr
        is_lossless = path.suffix.lower() in LOSSLESS_SUFFIXES
        if seconds < args.min_seconds:
            print(f"SKIP {path.name}: {seconds:.1f}s < {args.min_seconds}s")
            skipped += 1
            continue
        if not is_lossless and not args.allow_lossy:
            print(f"SKIP {path.name}: lossy source ({path.suffix}); pass --allow-lossy to keep it")
            skipped += 1
            continue

        song_id = song_id_for(path, args.src)
        directory = args.out / song_id
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "meta.json", {
            "song_id": song_id,
            "source_path": str(path.resolve()),
            "source_format": fmt,
            "source_suffix": path.suffix.lower(),
            "lossless": is_lossless,
            "sample_rate": sr,
            "channels": channels,
            "frames": frames,
            "seconds": round(seconds, 3),
            "expected_latent_frames": expected_frames(frames),
            "target_sample_rate": TARGET_SR,
        })
        kept += 1
        lossy += 0 if is_lossless else 1

    print(f"indexed {kept} songs ({lossy} lossy) into {args.out}; skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
