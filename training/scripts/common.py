"""Shared helpers for the YuE2 training-label pipeline.

Everything here is dependency-light on purpose: ``prepare_audio.py`` and
``build_dataset.py`` must run in a plain environment, while ``make_latents.py``
and ``make_semantic.py`` additionally need torch/transformers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# YuE2 works at 48 kHz stereo; the semantic tokenizer works at 24 kHz mono.
TARGET_SR = 48000
MERT_SR = 24000
FRAME_RATE = 25          # semantic tokens per second == latent frames per second
DOWNSAMPLE = 1920        # 48000 / 25
VOCAB_SIZE = 32768       # semantic codebook


def expected_frames(num_samples: int) -> int:
    """Latent frames the VAE encoder produces for ``num_samples`` 48 kHz samples.

    The encoder pads with ``ceil(stride/2)``, so the frame count is
    ``ceil(S / 1920)`` rather than ``S // 1920``; a 155.5 s track gives 3888
    frames, and the decoder returns ``T * 1920 - 64`` samples.
    """
    return -(-int(num_samples) // DOWNSAMPLE)

CODEC_OFFSET = 151853    # semantic ids inside the LM vocabulary
EOD = 151643             # ordinary text vocabulary ends here


def hub_dir() -> Path:
    return Path(os.environ.get("HF_HOME", "/ssd/.cache/huggingface")) / "hub"


def snapshot(repo: str) -> Path:
    """Return the local snapshot directory of a Hugging Face repo id.

    Raises when the repo was never downloaded; every model this pipeline needs
    is expected to be present in the local cache.
    """
    folder = "models--" + repo.replace("/", "--")
    root = hub_dir() / folder / "snapshots"
    found = [p for p in root.glob("*") if p.is_dir()] if root.is_dir() else []
    if not found:
        raise FileNotFoundError(
            f"No local snapshot for {repo} under {root}. "
            f"Download it first (huggingface-cli download {repo}).")
    return max(found, key=lambda p: p.stat().st_mtime)


def text_tokenizer():
    """The frozen Qwen3 tiktoken BPE that ships inside the YuE2 checkpoint."""
    from yue2.tokenization_yue2 import YuE2TextTokenizer
    return YuE2TextTokenizer(snapshot("m-a-p/YuE2-3B") / "qwen.tiktoken")


def resample(waveform, orig_sr: int, target_sr: int):
    """Resample a 1-D float32 torch tensor."""
    import torch
    if orig_sr == target_sr:
        return waveform
    try:
        import torchaudio.functional as AF
        return AF.resample(waveform, orig_sr, target_sr)
    except ImportError:  # pragma: no cover - fallback for envs without torchaudio
        import math
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(orig_sr, target_sr)
        out = resample_poly(waveform.numpy(), target_sr // g, orig_sr // g)
        return torch.from_numpy(out).to(waveform.dtype)


def load_audio_48k(path):
    """Load a recording as float32 stereo at 48 kHz.

    Returns ``(waveform, sample_rate)`` where ``waveform`` is a 1-D torch
    tensor of the mono mix. Mono sources are duplicated to stereo later; the
    YuE2 VAE encoder itself requires two channels.
    """
    import soundfile as sf
    import torch

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = torch.from_numpy(audio.mean(axis=1)).contiguous()
    return resample(mono, sr, TARGET_SR), TARGET_SR


def to_stereo_tensor(mono):
    """Duplicate a mono waveform into the ``[B, 2, S]`` layout the VAE wants."""
    import torch
    return torch.stack((mono, mono), dim=0)[None]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def label_dir(root: Path, song_id: str) -> Path:
    return Path(root) / song_id


def iter_song_ids(root: Path):
    for path in sorted(Path(root).iterdir()):
        if path.is_dir() and (path / "meta.json").is_file():
            yield path.name


def check_frames(song_id: str, semantic_len: int, latent_frames: int) -> list[str]:
    """Return the list of frame-alignment problems for one song.

    The single most important invariant of YuE2 training data is
    ``len(semantic) == latent_frames``: one semantic token per acoustic frame.
    """
    problems = []
    if semantic_len != latent_frames:
        problems.append(f"frame mismatch: semantic={semantic_len} latent={latent_frames}")
    return problems
