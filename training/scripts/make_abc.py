#!/usr/bin/env python3
"""Step 1 - ABC score: waveform -> ABC notation, using SheetSage2.

SheetSage2 (m-a-p/SheetSage2) is the released audio->notation model. It is
what the YuE2 "cover" workflow uses, and it is the tool that produces the
``s`` (score) label of the AR branch.

Two modes:

  --task melody   vocal + instrumental melody, no chord symbols
                  (melody_only=True; matches YuE2's cot="melody")
  --task full     melody + chord symbols
                  (matches YuE2's cot="full")

This script MUST run in its own environment: SheetSage2 pins torch 2.8,
transformers 4.45.2 and numpy 1.24.3, which conflict with the YuE2 runtime.
Exchange files, not Python objects.

usage:
    python make_abc.py --labels data/labels --task melody
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import iter_song_ids, read_json, snapshot, write_json  # noqa: E402

PROMPTS = {
    "melody": ("timestamp", "downbeat_meter", "structure", "key", "melody_full"),
    "vocal": ("timestamp", "downbeat_meter", "structure", "key", "melody_vocal"),
    "full": ("timestamp", "downbeat_meter", "structure", "key", "chord_full", "melody_full"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--task", choices=("melody", "vocal", "full"), default="melody")
    parser.add_argument("--model", default="m-a-p/SheetSage2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--local-files-only", action="store_true",
                        help="Forbid any network access. Note: SheetSage2 pins an exact "
                             "revision of m-a-p/MERT-v2-FullSong as its backbone; that "
                             "revision must already be in the HF cache.")
    args = parser.parse_args()

    import torch
    from transformers import AutoModel

    device = args.device
    # Always load from the local snapshot: SheetSage2 ships its modeling code
    # in the repo, and trust_remote_code needs the files next to the weights.
    model_path = str(snapshot(args.model)) if "/" in args.model else args.model
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True,
                                      local_files_only=args.local_files_only).eval().to(device)
    prompts = PROMPTS[args.task]
    melody_only = args.task in ("melody", "vocal")
    print(f"SheetSage2 ready on {device}; prompts={prompts} melody_only={melody_only}", flush=True)

    song_ids = list(iter_song_ids(args.labels))
    if args.limit:
        song_ids = song_ids[:args.limit]

    done = failed = 0
    for song_id in song_ids:
        directory = args.labels / song_id
        target = directory / "score.abc"
        if target.is_file():
            continue
        meta = read_json(directory / "meta.json")
        try:
            result = model.transcribe(
                meta["source_path"],
                output_dir=str(directory / "sheetsage2"),
                prompts=prompts,
                dtype=args.dtype,
                melody_only=melody_only,
            )
            abc = result.get("abc")
            if result.get("abc_error") or not abc:
                raise ValueError(f"no usable ABC: {result.get('abc_error')}")
            target.write_text(abc, encoding="utf-8")
            write_json(directory / "abc.json", {
                "task": args.task,
                "melody_only": melody_only,
                "prompts": list(prompts),
                "warnings": result.get("warnings", []),
                "model": args.model,
            })
            done += 1
            print(f"{song_id}: score.abc ({len(abc)} chars)", flush=True)
        except Exception as exc:
            failed += 1
            write_json(directory / "abc_error.json", {"error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {song_id}: {exc}", file=sys.stderr)

    print(f"abc done: {done} written, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
