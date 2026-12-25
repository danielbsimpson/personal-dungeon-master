"""
Spoiler guard — limits the campaign book and NPC reference text surfaced to the
DM to only the scenes/acts the player has chronologically reached.

Public API
----------
revealed_text(scenes, progress) -> str
    Return the concatenated text of all scenes up to and including *progress*.
revealed_npc_notes(npc_notes, progress) -> str
    Return NPC guidance filtered to scenes/acts up to and including *progress*.
"""

from __future__ import annotations

import re

_SECTION_HEADING_RE = re.compile(r"^##\s+", re.MULTILINE)
_PROGRESS_MARKER = r"(?:Act|Scene|Chapter|Part)\s+(\d+)\b"
_NUMBERED_HEADING_RE = re.compile(rf"^##\s+{_PROGRESS_MARKER}", re.IGNORECASE)
_ROW_MARKER_RE = re.compile(rf"\b{_PROGRESS_MARKER}", re.IGNORECASE)


def revealed_text(scenes: list[str], progress: int) -> str:
    """
    Return the campaign book text up to and including the scene at *progress*.

    Parameters
    ----------
    scenes:
        Ordered list of scene text blocks (each element is the full text of
        one scene, including its heading).  Produced by
        :func:`src.campaign.parser.parse_campaign`.
    progress:
        Zero-based index of the current (most-recently-reached) scene.
        Values below 0 are treated as 0.  Values beyond the last scene index
        are clamped so that all scenes are returned.

    Returns
    -------
    str
        Concatenation of ``scenes[0]`` through ``scenes[progress]`` separated
        by double newlines.  Returns an empty string when *scenes* is empty.

    Examples
    --------
    >>> revealed_text(["Scene A", "Scene B", "Scene C"], progress=1)
    'Scene A\\n\\nScene B'
    >>> revealed_text([], progress=5)
    ''
    """
    if not scenes:
        return ""
    idx = min(max(progress, 0), len(scenes) - 1)
    return "\n\n".join(scenes[: idx + 1])


def _filter_quick_reference(block: str, base_num: int, max_progress: int) -> str:
    """Drop markdown table rows in a Quick Reference section beyond *max_progress*."""
    kept_lines: list[str] = []
    for line in block.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and not re.match(r"^\|\s*[-:]+", stripped):
            marker = _ROW_MARKER_RE.search(stripped)
            if marker and (int(marker.group(1)) - base_num) > max_progress:
                continue
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def revealed_npc_notes(npc_notes: str, progress: int) -> str:
    """
    Filter optional ``npcs.md`` guidance so numbered Act/Scene/Chapter/Part
    sections and Quick Reference table rows beyond *progress* stay hidden.

    If *npc_notes* contains no numbered ``## Act/Scene/Chapter/Part N``
    headings, it is returned unchanged for backward compatibility.
    """
    text = (npc_notes or "").strip()
    if not text:
        return ""

    matches = list(_SECTION_HEADING_RE.finditer(text))
    if not matches:
        return text

    sections: list[str] = []
    preamble = text[: matches[0].start()].strip()
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append(text[start:end].strip())

    parsed_sections = [
        (sec, int(m.group(1)) if (m := _NUMBERED_HEADING_RE.match(sec)) else None)
        for sec in sections
    ]
    numbered = [num for _, num in parsed_sections if num is not None]

    if not numbered:
        return text

    base_num = min(numbered)
    max_progress = max(progress, 0)

    kept: list[str] = []
    if preamble:
        kept.append(preamble)

    for sec, num in parsed_sections:
        if num is not None:
            if (num - base_num) <= max_progress:
                kept.append(sec)
        elif re.match(r"^##\s+Quick\s+Reference\b", sec, re.IGNORECASE):
            kept.append(_filter_quick_reference(sec, base_num, max_progress))
        else:
            kept.append(sec)

    return "\n\n".join(kept)
