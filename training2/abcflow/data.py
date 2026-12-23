"""Corpus index, prefix access and lazily-read windows.

Everything is read through mmap so a training step touches ~1 MB of features per
window instead of holding ~40 GB of layer-20 features in RAM (which is what the
community `joint.py::load_m` does). Per-track instance-norm statistics are the
one thing that needs a whole-track pass, so they are built once and cached.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from yue2.protocol import ABC_END, ABC_START, MUSIC_START, SongRequest, token_prefixes

from .common import CONTEXT, CORPUS, FEATS, MERT_DIM, WIN, held

REQUIRED = ("prefix.npy", "abc_tokens.npy", "score.abc", "latent.npy", "semantic.npy", "request.json")


@dataclass(frozen=True)
class Track:
    pid: str
    frames: int
    prefix_len: int


def build_index(root: str = CORPUS, feats: str = FEATS, win: int = WIN, verbose: bool = True) -> dict[str, Track]:
    """Scan the corpus and validate the invariants the trainer relies on."""
    t0 = time.time()
    pids = sorted(p for p in __import__("os").listdir(root) if not p.startswith("."))
    index: dict[str, Track] = {}
    for pid in pids:
        d = f"{root}/{pid}"
        for name in REQUIRED:
            if not __import__("os").path.exists(f"{d}/{name}"):
                raise FileNotFoundError(f"{pid}: missing {name}")
        sem = np.load(f"{d}/semantic.npy", mmap_mode="r")
        lat = np.load(f"{d}/latent.npy", mmap_mode="r")
        pre = np.load(f"{d}/prefix.npy", mmap_mode="r")
        feat = np.load(f"{feats}/{pid}.npy", mmap_mode="r")
        if sem.ndim != 1 or lat.ndim != 2 or lat.shape[1] != 64:
            raise ValueError(f"{pid}: bad semantic/latent shapes {sem.shape} {lat.shape}")
        n = sem.shape[0]
        if lat.shape[0] != n:
            raise ValueError(f"{pid}: latent frames {lat.shape[0]} != semantic {n}")
        if feat.ndim == 3:
            if feat.shape[0] != 4 or feat.shape[1] != n or feat.shape[2] != MERT_DIM:
                raise ValueError(f"{pid}: bad feature shape {feat.shape}")
        elif feat.ndim != 2 or feat.shape != (n, MERT_DIM):
            raise ValueError(f"{pid}: bad feature shape {feat.shape}")
        if n < win:
            raise ValueError(f"{pid}: only {n} frames (< window {win})")
        if pre.shape[0] < 4 or int(pre[-2]) != ABC_END or int(pre[-1]) != MUSIC_START:
            raise ValueError(f"{pid}: prefix does not end with [ABC_END, MUSIC_START]")
        if int(pre[-3]) < 0 or int(pre[-3]) >= 151643:
            raise ValueError(f"{pid}: last ABC token escaped the text vocabulary")
        if int(pre[0]) != 151643:
            raise ValueError(f"{pid}: prefix does not start with EOD")
        if pre.shape[0] + win + 1 + (win + 2) > CONTEXT:
            raise ValueError(f"{pid}: prefix {pre.shape[0]} + window overflows the {CONTEXT} context")
        index[pid] = Track(pid, int(n), int(pre.shape[0]))
    if verbose:
        n_val = sum(held(p) for p in pids)
        print(f"index: {len(index)} tracks ({len(index) - n_val} train / {n_val} val) in {time.time() - t0:.1f}s", flush=True)
    return index


class Prefixes:
    """Per-(pid, cot) AR prefix ids.

    `full` is the corpus `prefix.npy` verbatim — bit-exact with what generated the
    latent. `off` is rebuilt from request.json exactly like joint.py:368-370.
    """

    def __init__(self, tok):
        self.tok = tok
        self._cache: dict[tuple[str, str], list[int]] = {}

    def get(self, pid: str, cot: str) -> list[int]:
        key = (pid, cot)
        if key not in self._cache:
            if cot == "full":
                ids = [int(v) for v in np.load(f"{CORPUS}/{pid}/prefix.npy")]
            elif cot == "off":
                r = json.load(open(f"{CORPUS}/{pid}/request.json"))
                ids = token_prefixes(SongRequest(style=r["style"], lyrics=r["lyrics"], cot="off",
                                                 seed=r["seed"], id=pid), self.tok)
            else:
                raise ValueError(f"cot must be off or full, got {cot!r}")
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[key] = ids
        return self._cache[key]


def shift_abc(prefix: list[int], frac: float = 0.5) -> list[int]:
    """Circularly shift the ABC block of a `cot=full` prefix (diagnostic only)."""
    i, j = prefix.index(ABC_START), prefix.index(ABC_END)
    abc = prefix[i + 1:j]
    k = int(len(abc) * frac) % max(1, len(abc))
    return prefix[:i + 1] + abc[k:] + abc[:k] + prefix[j:]


# ── instance-norm statistics ────────────────────────────────────────────────

def build_stats(pids: list[str], path: str, feats: str = FEATS, verbose: bool = True) -> None:
    """Whole-track per-dimension mean/std of MERT layer 20, matching joint.py:201-205."""
    t0 = time.time()
    mean = np.zeros((len(pids), MERT_DIM), np.float32)
    std = np.zeros_like(mean)
    n = np.zeros(len(pids), np.int32)
    for i, pid in enumerate(pids):
        x = np.asarray(np.load(f"{feats}/{pid}.npy", mmap_mode="r")[3], dtype=np.float32)
        mean[i], std[i], n[i] = x.mean(0), x.std(0), len(x)
        if verbose and (i + 1) % 500 == 0:
            print(f"stats {i + 1}/{len(pids)} {time.time() - t0:.0f}s", flush=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, pids=np.array(pids), mean=mean, std=std, n=n)
    __import__("os").replace(tmp, path)
    if verbose:
        print(f"stats written {path} ({time.time() - t0:.0f}s)", flush=True)


class Stats:
    def __init__(self, pids, mean, std, n):
        self.pids = list(pids)
        self.mean, self.std, self.n = mean, std, n
        self._row = {p: i for i, p in enumerate(self.pids)}

    def of(self, pid: str):
        i = self._row[pid]
        return self.mean[i], self.std[i]


def load_stats(index: dict[str, Track], path: str, feats: str = FEATS, check: int = 5) -> Stats:
    z = np.load(path)
    st = Stats([str(p) for p in z["pids"]], z["mean"], z["std"], z["n"])
    pids = sorted(index)
    if st.pids != pids:
        raise ValueError("stats cache does not match the current corpus index; rebuild with --build-stats")
    for p in pids:
        if int(st.n[st._row[p]]) != index[p].frames:
            raise ValueError(f"stats cache frame count mismatch for {p}; rebuild with --build-stats")
    rng = np.random.default_rng(0)
    for p in rng.choice(pids, size=min(check, len(pids)), replace=False):
        x = np.asarray(np.load(f"{feats}/{p}.npy", mmap_mode="r")[3], dtype=np.float32)
        i = st._row[p]
        if not (np.array_equal(x.mean(0), st.mean[i]) and np.array_equal(x.std(0), st.std[i])):
            raise ValueError(f"stats cache disagrees with a fresh pass on {p}; rebuild with --build-stats")
    return st


# ── window readers ──────────────────────────────────────────────────────────

@lru_cache(maxsize=64)
def _feats(pid: str, feats: str = FEATS):
    return np.load(f"{feats}/{pid}.npy", mmap_mode="r")


@lru_cache(maxsize=64)
def _latent(pid: str, root: str = CORPUS):
    return np.load(f"{root}/{pid}/latent.npy", mmap_mode="r")


@lru_cache(maxsize=64)
def _semantic(pid: str, root: str = CORPUS):
    return np.load(f"{root}/{pid}/semantic.npy", mmap_mode="r")


def _layer20(pid: str, feats: str = FEATS) -> np.ndarray:
    a = _feats(pid, feats)
    return a[3] if a.ndim == 3 else a


def feat_window(pid: str, s: int, win: int, stats: Stats) -> np.ndarray:
    """[win, 1024] fp32, instance-normalised with the fp16 round-trip joint.py applies."""
    mean, std = stats.of(pid)
    x = np.asarray(_layer20(pid)[s:s + win], dtype=np.float32)
    return ((x - mean) / (std + 1e-5)).astype(np.float16).astype(np.float32)


def feat_track(pid: str, stats: Stats) -> np.ndarray:
    mean, std = stats.of(pid)
    x = np.asarray(_layer20(pid), dtype=np.float32)
    return ((x - mean) / (std + 1e-5)).astype(np.float16).astype(np.float32)


def latent_window(pid: str, s: int, win: int) -> np.ndarray:
    return np.asarray(_latent(pid)[s:s + win], dtype=np.float32)


def sem_window(pid: str, s: int, win: int) -> np.ndarray:
    return np.asarray(_semantic(pid)[s:s + win], dtype=np.int64)


def ce_batch(tracks: list[Track], rng, mb: int, win: int, stats: Stats):
    """Community `mbatch`: random track, random window, no padding (all tracks >= win)."""
    xs, ys = [], []
    for _ in range(mb):
        tr = rng.choice(tracks)
        s = rng.randrange(0, tr.frames - win + 1)
        xs.append(feat_window(tr.pid, s, win, stats))
        ys.append(sem_window(tr.pid, s, win))
    return np.stack(xs), np.stack(ys)


def eval_windows(track: Track, win: int = WIN) -> list[int]:
    """Fixed window starts (joint_v6.py:224 clamps so the window stays inside the track)."""
    n = track.frames
    return [min(int(n * f), n - win) for f in (0.25, 0.5, 0.75)]
