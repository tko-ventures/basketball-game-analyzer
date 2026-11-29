"""Gold-leakage guard: no frame of a gold clip may appear in any training or validation set."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

#: Repository root; the gold list is ``data/labels/gold.json`` under it.
ROOT = Path(__file__).resolve().parents[3]


def _gold_games(gold_json: Path) -> list[dict]:
    return json.loads(gold_json.read_text())["games"]


def _ids_from_games(games: list[dict]) -> set[str]:
    ids: set[str] = set()
    for g in games:
        parts = g.get("clip", "").split("_")
        fallback = parts[1] if len(parts) > 1 else ""
        gid = str(g.get("youtube_id") or fallback).strip()
        if gid:
            ids.add(gid)
        ids.update(str(s).strip() for s in g.get("same_game_ids", []) if str(s).strip())
    return ids


def _resolved_variants(clip: str) -> tuple[str, ...]:
    path = Path(clip)
    try:
        if path.exists() or path.is_symlink():
            return (clip, str(path.resolve()))
    except OSError:
        pass
    return (clip,)


def gold_clips(gold_json: Path = ROOT / "data/labels/gold.json") -> set[str]:
    """List the label stems of every gold game, held out or not.

    Args:
        gold_json: the gold-set index.

    Returns:
        Label stems (``<date>_<youtube id>_<title>``).

    Examples:
        >>> "20250213_4XMD9FWmQws_PGE_Start_Dziki_Skrot_meczu" in gold_clips()
        True

    """
    return {g["clip"] for g in _gold_games(gold_json)}


def gold_ids(gold_json: Path = ROOT / "data/labels/gold.json") -> set[str]:
    """List the YouTube ids of every gold game and of every other upload of the same game.

    A game's own id is ``youtube_id``, else the second field of its label stem. ``same_game_ids`` names other
    uploads of that game, such as the highlights of a full-game recording, which show the same broadcast frames.

    Args:
        gold_json: the gold-set index.

    Returns:
        YouTube video ids.

    Examples:
        >>> "4XMD9FWmQws" in gold_ids()
        True
        >>> "Fulq9md9DZc" in gold_ids()  # the highlights of the full-game gold recording 1A79NXz9CFM
        True

    """
    return _ids_from_games(_gold_games(gold_json))


def assert_no_gold(clips: Iterable[str], gold_json: Path = ROOT / "data/labels/gold.json") -> None:
    """Raise if any clip (label stem, symlink, or path or name containing one) belongs to a gold game.

    A clip matches case-insensitively on its path/name/stem (both raw and symlink-resolved) matching a gold label stem,
    or on containing a gold YouTube id anywhere.

    Args:
        clips: label stems, video paths or file names.
        gold_json: optional path to the gold-set index.

    Raises:
        ValueError: listing the gold clips found, sorted.

    Examples:
        >>> assert_no_gold(["20251113_kW4HG-5MLNM_SKROT_Dziki_-_King_8._kolejka"])
        >>> assert_no_gold(["data/clips/20250213_4XMD9FWmQws_PGE_Start_Dziki_Skrot_meczu.mp4"])
        Traceback (most recent call last):
        ...
        ValueError: gold clips in a training manifest: ['data/clips/20250213_4XMD9FWmQws_...']

    """
    games = _gold_games(gold_json)
    gold_cf = {g["clip"].casefold() for g in games}
    ids_cf = {gid.casefold() for gid in _ids_from_games(games)}
    bad = sorted({
        c
        for c in clips
        if any(
            v.casefold() in gold_cf
            or Path(v).name.casefold() in gold_cf
            or Path(v).stem.casefold() in gold_cf
            or any(gid in v.casefold() for gid in ids_cf)
            for v in _resolved_variants(c)
        )
    })
    if bad:
        raise ValueError(f"gold clips in a training manifest: {bad}")


def manifest_clips(manifest: dict) -> set[str]:
    """Collect every clip a training manifest draws on, so gold clips can be refused.

    Frame clips and videos, keyframe clips and videos, and the clips and videos of appearance identities,
    number-crop tracklets and their strays.

    Args:
        manifest: a parsed training manifest (``frames``, ``keyframes``, ``identities`` or ``tracklets`` lists, and
            ``strays`` keyed by shot).

    Returns:
        The non-empty clip names and video paths.

    Examples:
        >>> frames = [{"clip": "a", "video": "data/clips/a.mp4"}, {"clip": "b"}]
        >>> manifest = {"frames": frames, "keyframes": [{"clip": "c", "video": "v_c.mp4"}]}
        >>> sorted(manifest_clips(manifest))
        ['a', 'b', 'c', 'data/clips/a.mp4', 'v_c.mp4']
        >>> sorted(manifest_clips({"tracklets": [{"clip": "d", "video": "v.mp4"}], "strays": {"s": {"clip": "e"}}}))
        ['d', 'e', 'v.mp4']

    """
    records = [
        *manifest.get("frames", []),
        *manifest.get("keyframes", []),
        *manifest.get("identities", []),
        *manifest.get("tracklets", []),
        *manifest.get("strays", {}).values(),
    ]
    clips: set[str] = set()
    for rec in records:
        clips |= {rec.get("clip", ""), rec.get("video", "")}
    return {c for c in clips if c}
