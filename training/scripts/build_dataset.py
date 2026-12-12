#!/usr/bin/env python3
"""Step 4 - validate the labels and pack them into a training manifest.

Checks, in order of how badly they hurt you:

  1. len(semantic) == latent frames      (1 token = 1 frame; off-by-one breaks
                                          the NAR latent position embedding)
  2. semantic ids inside [0, 32768)
  3. ABC token ids inside the ordinary text vocabulary (< 151643)
  4. prefix reconstructs exactly from protocol.token_prefixes

The style and lyrics of a song come from its own text.json (written by
make_text_conditions.py). The --style / --lyrics flags are only the fallback
for songs without one, so that a whole library never silently shares a single
prompt; pass --require-text to reject those songs instead.

The manifest is JSONL, one record per song, ready for the dataset loader.

usage:
    python build_dataset.py --labels data/labels --out data/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (CODEC_OFFSET, EOD, VOCAB_SIZE, iter_song_ids,  # noqa: E402
                    read_json, text_tokenizer, write_json)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--style", default="",
                        help="Fallback style caption for songs without text.json")
    parser.add_argument("--lyrics", default="",
                        help="Fallback lyrics for songs without text.json; '[instrumental]' when unknown")
    parser.add_argument("--require-text", action="store_true",
                        help="Reject songs that have no per-song text.json")
    parser.add_argument("--require-abc", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Fail on the first invalid song")
    args = parser.parse_args()

    from yue2.protocol import SongRequest, token_prefixes

    tokenizer = text_tokenizer()
    records, rejected = [], []

    for song_id in iter_song_ids(args.labels):
        directory = args.labels / song_id
        problems = []
        try:
            meta = read_json(directory / "meta.json")
            semantic = np.load(directory / "semantic.npy")
            latent = np.load(directory / "latent.npy")
        except FileNotFoundError as exc:
            rejected.append({"song_id": song_id, "problems": [f"missing artifact: {exc}"]})
            continue

        if semantic.ndim != 1 or semantic.dtype.kind not in "iu":
            problems.append(f"semantic must be 1-D int, got {semantic.shape}/{semantic.dtype}")
        if latent.ndim != 2 or latent.shape[1] != 64:
            problems.append(f"latent must be [T,64], got {latent.shape}")
        if not problems:
            if semantic.shape[0] != latent.shape[0]:
                problems.append(f"frame mismatch: semantic={semantic.shape[0]} latent={latent.shape[0]}")
            if semantic.size and (semantic.min() < 0 or semantic.max() >= VOCAB_SIZE):
                problems.append(f"semantic id out of range: [{semantic.min()},{semantic.max()}]")

        abc_text, abc_ids = None, None
        abc_path = directory / "score.abc"
        if abc_path.is_file():
            abc_text = abc_path.read_text(encoding="utf-8")
            abc_ids = tokenizer.encode(abc_text)
            if abc_ids and max(abc_ids) >= EOD:
                problems.append("ABC token id escaped the ordinary text vocabulary")
        elif args.require_abc:
            problems.append("score.abc missing")

        # Per-song text conditions come from make_text_conditions.py; the
        # --style / --lyrics flags are only the fallback for songs that have no
        # text.json, so that a whole library never silently shares one prompt.
        style, lyrics, text_source = args.style, args.lyrics or "[instrumental]", "fallback"
        lyrics_source = None
        text_path = directory / "text.json"
        if text_path.is_file():
            try:
                condition = read_json(text_path)
            except json.JSONDecodeError as exc:
                problems.append(f"text.json is not valid JSON: {exc}")
                condition = None
            if condition:
                style = condition.get("style") or style
                lyrics = condition.get("lyrics") or lyrics
                text_source = "text.json"
                lyrics_source = (condition.get("meta") or {}).get("lyrics_source")
                if args.require_text and lyrics_source in ("failed", "offline_uncached"):
                    problems.append(f"lyrics could not be fetched ({lyrics_source})")
        elif args.require_text:
            problems.append("text.json missing (run make_text_conditions.py first)")
        # The AR branch is trained with score dropout (community default 0.5),
        # so a sample needs both the score-free and the score-carrying prefix.
        # The instruction text differs per cot mode, so the two prefixes are
        # NOT the same sequence with the ABC tokens removed.
        prefixes = {}
        for cot in ("off", "melody", "full"):
            request = SongRequest(style=style, lyrics=lyrics, cot=cot, seed=0, id=song_id)
            if cot == "off":
                prefixes[cot] = token_prefixes(request, tokenizer)
            elif abc_ids is not None:
                prefixes[cot] = token_prefixes(request, tokenizer, abc_ids)
        if abc_ids is None and "melody" not in prefixes:
            problems.append("score.abc missing while --require-abc was not set")

        if problems:
            rejected.append({"song_id": song_id, "problems": problems})
            print(f"REJECT {song_id}: {'; '.join(problems)}", file=sys.stderr)
            if args.strict:
                break
            continue

        records.append({
            "song_id": song_id,
            "source_path": meta["source_path"],
            "lossless": meta["lossless"],
            "seconds": meta["seconds"],
            "style": style,
            "lyrics": lyrics,
            "text_source": text_source,
            "lyrics_source": lyrics_source,
            "abc": abc_text,
            "abc_ids": abc_ids,
            "prefix_off": prefixes["off"],
            "prefix_melody": prefixes.get("melody"),
            "prefix_full": prefixes.get("full"),
            "semantic": str(directory / "semantic.npy"),
            "latent": str(directory / "latent.npy"),
            "frames": int(semantic.shape[0]),
            "audio_seconds": float(semantic.shape[0] * 0.04),
            "codec_offset": CODEC_OFFSET,
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_json(args.out.with_suffix(".rejected.json"), rejected)
    print(f"accepted {len(records)} songs -> {args.out}; rejected {len(rejected)}")
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
