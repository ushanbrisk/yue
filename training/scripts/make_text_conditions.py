#!/usr/bin/env python3
"""Step 4a - build a per-song text condition (style + lyrics) for every song.

``build_dataset.py`` needs two text fields per song: ``style`` and ``lyrics``.
Slapping one global caption on the whole library teaches the model that every
song has the same prompt, so this script produces one condition per song and
writes it to ``labels/<song_id>/text.json``.

Where the two fields come from:

* **lyrics** - the NetEase LRC of the song, fetched by NetEase song id. LRC
  carries per-line timestamps, so the same data also yields ``lyric_lines``
  with frame indices (25 Hz, the semantic-token frame rate). That is the
  signal the community calls "lyric cursor" (they reach it with Demucs +
  forced alignment; the LRC timestamps give line-level timing for free).
  A song with no lyrics becomes ``[instrumental]``.
* **style** - assembled from the playlist category of the song (mapped to
  English tags through ``CATEGORY_STYLE``), plus tempo/key/vocal presence read
  out of the SheetSage2 ``score.abc`` that Step 1 already produced.

The NetEase endpoints used here are public and need no login:

    GET https://music.163.com/api/song/lyric?id=<id>&lv=1&kv=1&tv=-1
    GET https://music.163.com/api/song/detail?ids=[<id>]

Both responses are cached on disk, so a 200k-song library is fetched once and
re-runs are offline.

The song index maps a label directory name to a NetEase song id. It is a JSONL
file with one record per line::

    {"song_id": "101394", "netease_id": "101394", "category": "酒吧"}

``netease_id`` may be omitted when ``song_id`` is the NetEase id already (the
common case: the downloaded files are named ``<netease_id>.mp3``).

usage:
    python make_text_conditions.py --labels data/labels --index data/song_index.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import FRAME_RATE, read_json, write_json  # noqa: E402

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
REFERER = "https://music.163.com/"

# Playlist categories used by the local NetEase library, mapped to the kind of
# comma-separated tags YuE2 style prompts use ("mandarin pop, female vocal").
CATEGORY_STYLE = {
    "酒吧": "bar, jazzy, late night",
    "运动": "energetic, driving, workout",
    "后摇": "post-rock, ambient, instrumental",
    "学习": "focus, lo-fi, calm",
    "旅行": "travel, uplifting, acoustic",
    "古典": "classical, orchestral",
    "地铁": "commute, calm, electronic",
    "午休": "chill, acoustic, relaxed",
    "古风": "chinese traditional, guofeng, erhu",
    "散步": "walking, gentle, acoustic",
    "驾车": "driving, energetic, electronic",
    "夜晚": "night, chill, lo-fi",
    "粤语": "cantonese, mandarin pop",
    "伤感": "sad, melancholic, ballad",
    "孤独": "lonely, melancholic, piano",
    "思念": "nostalgic, warm, ballad",
    "放松": "relaxed, ambient, lo-fi",
    "清新": "fresh, light pop, acoustic",
    "治愈": "healing, warm, gentle",
    "怀旧": "nostalgic, retro, warm",
    "感动": "emotional, orchestral, ballad",
    "下午茶": "chill, acoustic, jazzy pop",
    "清晨": "morning, fresh, light pop",
    "安静": "quiet, ambient, minimal",
    "民谣": "folk, acoustic, storytelling",
    "工作": "focus, lo-fi, minimal",
    "浪漫": "romantic, strings, ballad",
    "英伦": "british pop, indie, retro",
    "快乐": "happy, upbeat, pop",
    "乡村": "country, folk, acoustic",
    "兴奋": "exciting, energetic, driving",
}

LRC_TIME = re.compile(r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]")
LRC_META = re.compile(r"^\[[a-zA-Z]+:")
WORD_TAG = re.compile(r"<\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?>")
NOTE_NAMES = set("abcdefg")

# NetEase LRC files often start with the credits ("作词 : 姚若龙"). Those lines
# are metadata, not lyrics, and would teach the model to sing the songwriter.
CREDIT_LINE = re.compile(
    r"^\s*(作词|作曲|编曲|制作人|制作|混音|母带|录音|监制|策划|出品|发行|和声|吉他|贝斯|鼓手|"
    r"弦乐|键盘|统筹|封面|推广|企划|工程|词|曲|演唱|歌手|OP|SP|"
    r"lyrics?|composed?|arranged?|mixed?|produced?|recorded?|mastered?)\s*[:：]",
    re.IGNORECASE)

# LRC section markers, rewritten into the "[Verse]" form YuE2 expects.
SECTION_MARKER = re.compile(
    r"^[\[(]?\s*(verse|chorus|pre-?chorus|bridge|intro|outro|hook|rap|interlude|"
    r"instrumental|inst|break|refrain|tag)\s*(\d+)?\s*[\])]?$",
    re.IGNORECASE)

SECTION_NAMES = {
    "verse": "Verse", "chorus": "Chorus", "prechorus": "PreChorus", "pre-chorus": "PreChorus",
    "bridge": "Bridge", "intro": "Intro", "outro": "Outro", "hook": "Hook", "rap": "Rap",
    "interlude": "Interlude", "instrumental": "Instrumental", "inst": "Instrumental",
    "break": "Interlude", "refrain": "Chorus", "tag": "Outro",
}


# --------------------------------------------------------------------------- #
# score.abc -> tempo / key / sections / vocal presence
# --------------------------------------------------------------------------- #
def parse_abc_signals(abc_text: str) -> dict:
    """Read the tempo, key, section names and vocal presence out of an ABC score.

    SheetSage2 writes ``Q:1/4=88`` for the tempo, ``K:D`` for the key and
    ``% intro`` style comments for the song structure.
    """
    signals = {"tempo": None, "key": None, "sections": [], "has_vocal": False}

    in_vocal_voice = False
    for raw in abc_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Q:"):
            tempo = line.split("=", 1)[-1].strip()
            try:
                signals["tempo"] = float(tempo)
            except ValueError:
                pass
        elif line.startswith("K:"):
            signals["key"] = line.split(":", 1)[1].strip()
        elif line.startswith("%"):
            section = line.lstrip("%").strip()
            if section and section not in signals["sections"]:
                signals["sections"].append(section)
        elif line.startswith("V:"):
            # "V: Vocal ..." opens the vocal voice, "V: Ins ..." the instrumental one.
            in_vocal_voice = "vocal" in line.lower() and "ins" not in line.lower()
        elif in_vocal_voice and any(char in NOTE_NAMES for char in line):
            signals["has_vocal"] = True

    return signals


# --------------------------------------------------------------------------- #
# LRC -> lyrics text + timestamped lines
# --------------------------------------------------------------------------- #
def parse_lrc(lrc_text: str) -> list[dict]:
    """Turn raw LRC into ``[{"start": seconds, "text": ...}, ...]``.

    Handles several timestamps on one line, the ``[mm:ss.xx]`` / ``[mm:ss.xxx]``
    fraction widths, and enhanced-LRC word tags.
    """
    entries = []
    for raw in lrc_text.splitlines():
        line = raw.strip()
        if not line or LRC_META.match(line):
            continue

        stamps = list(LRC_TIME.finditer(line))
        if not stamps:
            continue

        text = WORD_TAG.sub("", line[stamps[-1].end():]).strip()
        for stamp in stamps:
            minutes, seconds, fraction = stamp.group(1), stamp.group(2), stamp.group(3)
            start = int(minutes) * 60 + int(seconds)
            if fraction:
                start += int(fraction) / (10 ** len(fraction))
            entries.append({"start": round(start, 3), "text": text})

    entries.sort(key=lambda item: item["start"])
    return entries


def normalise_line(text: str) -> str | None:
    """Clean up one LRC line.

    Returns the rewritten text, or ``None`` when the line is a credit ("作词 : ...")
    and should be dropped. Section markers become the ``[Verse]`` form YuE2 uses.
    """
    # LRC files pad with non-breaking spaces; the BPE tokenizer would see them
    # as separate tokens.
    text = text.replace("\xa0", " ").strip()
    if not text:
        return None
    if CREDIT_LINE.match(text):
        return None
    marker = SECTION_MARKER.match(text)
    if marker:
        return f"[{SECTION_NAMES[marker.group(1).lower()]}]"
    return text


def lyrics_from_entries(entries: list[dict], frame_limit: int | None = None) -> tuple[str, list[dict]]:
    """Return the plain lyrics string and the timestamped lines with frame indices.

    A line ends where the next one starts; the last line runs for a few seconds.
    Frames use the 25 Hz semantic-token rate, so ``frame_start`` indexes
    directly into ``semantic.npy``. ``frame_limit`` (the song's frame count)
    drops the lines that start past the end of the audio and clamps the rest.
    """
    lines = []
    for entry in entries:
        if not entry["text"]:
            continue
        text = normalise_line(entry["text"])
        if text is None:
            continue
        lines.append({"start": entry["start"], "text": text})
    if not lines:
        return "[instrumental]", []

    timed = []
    for position, entry in enumerate(lines):
        end = lines[position + 1]["start"] if position + 1 < len(lines) else entry["start"] + 3.0
        frame_start = int(round(entry["start"] * FRAME_RATE))
        frame_end = int(round(end * FRAME_RATE))
        if frame_limit is not None:
            if frame_start >= frame_limit:
                break                       # the LRC is longer than the audio
            frame_end = min(frame_end, frame_limit)
        timed.append({
            "start": entry["start"],
            "end": round(end, 3),
            "frame_start": frame_start,
            "frame_end": frame_end,
            "text": entry["text"],
        })

    if not timed:
        return "[instrumental]", []

    # The lyrics text is built from the clipped lines so that the condition and
    # the timeline describe the same thing.
    return "\n".join(entry["text"] for entry in timed), timed


# --------------------------------------------------------------------------- #
# NetEase
# --------------------------------------------------------------------------- #
def _get(url: str, retries: int = 3, timeout: float = 20.0):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Referer": REFERER})
    last_error = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise last_error


def fetch_song(netease_id: str, cache_dir: Path | None) -> dict:
    """Return ``{"lrc": str, "detail": {...}}`` for one NetEase song.

    Cached on disk so the network is touched once per song ever. The cache keeps
    only the fields that are used: the raw LRC text and the name/artist/album.
    The full song-detail response is three times bigger and mostly boilerplate
    (privileges, album art urls), which adds up over a 200k-song library.
    """
    cache_path = cache_dir / f"{netease_id}.json" if cache_dir else None
    if cache_path is not None and cache_path.is_file():
        try:
            return read_json(cache_path)
        except json.JSONDecodeError:
            pass  # corrupt cache entry, refetch

    lyric_body = _get(f"https://music.163.com/api/song/lyric?id={netease_id}&lv=1&kv=1&tv=-1")
    payload = {
        "lrc": (lyric_body.get("lrc") or {}).get("lyric", ""),
        "detail": describe_detail(_get(f"https://music.163.com/api/song/detail?ids=%5B{netease_id}%5D")),
    }
    if cache_path is not None:
        write_json(cache_path, payload)
    return payload


def describe_detail(detail: dict) -> dict:
    """Pull name / artist / album out of a song-detail response."""
    songs = (detail or {}).get("songs") or []
    if not songs:
        return {}
    song = songs[0]
    artists = [a.get("name", "") for a in song.get("artists") or [] if a.get("name")]
    return {
        "title": song.get("name", ""),
        "artist": ", ".join(artists),
        "album": (song.get("album") or {}).get("name", ""),
    }


# --------------------------------------------------------------------------- #
# style assembly
# --------------------------------------------------------------------------- #
def build_style(category: str | None, signals: dict, prefix: str = "", use_abc: bool = True) -> str:
    """Assemble the per-song style prompt.

    Tags, in order: an optional global prefix, the playlist category tags, the
    vocal type, then tempo and key when the ABC score exposes them.
    """
    parts = []
    if prefix:
        parts.append(prefix.strip())
    if category:
        parts.append(CATEGORY_STYLE.get(category, category))
    parts.append("vocal" if signals.get("has_vocal") else "instrumental")
    if use_abc:
        tempo = signals.get("tempo")
        if tempo:
            parts.append(f"{tempo:g} bpm")
        key = signals.get("key")
        if key:
            parts.append(f"key {key}")
    return ", ".join(part for part in parts if part)


# --------------------------------------------------------------------------- #
# index
# --------------------------------------------------------------------------- #
def load_index(path: Path) -> dict:
    """Load the song index into ``{song_id: record}``."""
    index = {}
    if path.suffix == ".jsonl":
        records = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else list(data.values())

    for record in records:
        song_id = str(record.get("song_id", ""))
        if song_id:
            index[song_id] = record
    return index


def netease_id_for(song_id: str, record: dict | None) -> str | None:
    if record and record.get("netease_id"):
        return str(record["netease_id"])
    return song_id if song_id.isdigit() else None


# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True, help="Label root produced by prepare_audio.py")
    parser.add_argument("--index", type=Path, help="JSONL mapping song_id -> NetEase song id / category")
    parser.add_argument("--cache", type=Path, help="Directory for the NetEase response cache")
    parser.add_argument("--offline", action="store_true", help="Use only the cache, never hit the network")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent NetEase requests")
    parser.add_argument("--limit", type=int, help="Only process the first N songs")
    parser.add_argument("--style_prefix", default="", help="Global style tags prepended to every song")
    parser.add_argument("--no_abc_signals", action="store_true",
                        help="Do not read tempo/key/vocal from score.abc")
    parser.add_argument("--dry_run", action="store_true", help="Print what would be written and stop")
    args = parser.parse_args()

    index = load_index(args.index) if args.index else {}
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)

    song_ids = sorted(path.name for path in args.labels.iterdir()
                      if path.is_dir() and (path / "meta.json").is_file())
    if args.limit:
        song_ids = song_ids[:args.limit]
    if not song_ids:
        raise SystemExit(f"No labelled songs under {args.labels}")

    def process(song_id: str) -> tuple[str, dict | None, str | None]:
        directory = args.labels / song_id
        record = index.get(song_id)
        netease_id = netease_id_for(song_id, record)

        # The LRC of a full song can be longer than the recording, so the lyric
        # timeline has to be cut to the frames this recording actually has.
        frame_limit = None
        try:
            meta = read_json(directory / "meta.json")
            frame_limit = meta.get("expected_latent_frames") or int(meta["seconds"] * FRAME_RATE)
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            pass

        signals = {"tempo": None, "key": None, "sections": [], "has_vocal": False}
        abc_path = directory / "score.abc"
        if abc_path.is_file() and not args.no_abc_signals:
            try:
                signals = parse_abc_signals(abc_path.read_text(encoding="utf-8"))
            except OSError:
                pass

        payload = {"lrc": "", "detail": {}}
        error = None
        lyrics_source = "none"
        if netease_id:
            cache_path = args.cache / f"{netease_id}.json" if args.cache else None
            if args.offline and not (cache_path and cache_path.is_file()):
                # Silently turning an uncached song into "[instrumental]" would
                # put the wrong condition on the data.
                error = "offline and not cached"
                lyrics_source = "offline_uncached"
            else:
                try:
                    payload = fetch_song(netease_id, args.cache)
                except Exception as exc:                   # network / parse failure
                    error = f"{type(exc).__name__}: {exc}"
                    lyrics_source = "failed"
        else:
            error = "no NetEase song id for this song"
            lyrics_source = "failed"

        entries = parse_lrc(payload.get("lrc") or "")
        lyrics, timed = lyrics_from_entries(entries, frame_limit)
        detail = payload.get("detail") or {}

        # Having lyrics is the stronger signal: SheetSage2 sometimes transcribes
        # an instrumental voice only even for songs that clearly have vocals.
        signals["has_vocal"] = bool(signals.get("has_vocal")) or bool(timed)

        category = (record or {}).get("category")
        condition = {
            "song_id": song_id,
            "style": build_style(category, signals, args.style_prefix, not args.no_abc_signals),
            "lyrics": lyrics,
            "lyric_lines": timed,
            "meta": {
                "netease_id": netease_id,
                "category": category,
                "playlist_name": (record or {}).get("playlist_name"),
                "title": detail.get("title"),
                "artist": detail.get("artist"),
                "album": detail.get("album"),
                "tempo": signals.get("tempo"),
                "key": signals.get("key"),
                "sections": signals.get("sections"),
                "has_vocal": signals.get("has_vocal"),
                "lyrics_source": "netease_lrc" if timed else lyrics_source,
                "style_source": "category+abc" if category else "abc",
            },
        }
        if error:
            condition["meta"]["error"] = error
        return song_id, condition, error

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process, song_ids))

    written = 0
    lyric_songs = 0
    failed = 0
    for song_id, condition, error in results:
        if error:
            failed += 1
        if condition["lyric_lines"]:
            lyric_songs += 1
        if args.dry_run:
            print(f"{song_id}\t{condition['style']}\t{condition['lyrics'][:60]!r}")
            continue
        write_json(args.labels / song_id / "text.json", condition)
        written += 1

    if not args.dry_run:
        print(f"wrote {written} text conditions -> {args.labels}; "
              f"{lyric_songs} with lyrics, {failed} without NetEase data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
