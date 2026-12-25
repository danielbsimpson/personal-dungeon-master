"""
Campaign loader — scans the campaigns directory and returns validated Campaign metadata.

A valid campaign folder must contain:
  - README.md
  - character.md
  - creature.md
  - <folder-name>.txt  (the campaign book)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

if TYPE_CHECKING:
    from src.campaign.parser import ParsedCampaign

log = logging.getLogger(__name__)


_REQUIRED_FILES: frozenset[str] = frozenset({"README.md", "character.md", "creature.md"})


@dataclass(frozen=True)
class Campaign:
    """Lightweight metadata for a campaign folder."""

    name: str
    path: Path
    readme_path: Path
    character_path: Path
    creature_path: Path
    book_path: Path
    npcs_path: Path | None = None


def _find_book_file(folder: Path) -> Path | None:
    """Return the campaign book .txt file if it exists (must match the folder name)."""
    candidate = folder / f"{folder.name}.txt"
    return candidate if candidate.is_file() else None


def validate_party(markdown: str) -> None:
    """Raise :class:`ValueError` if *markdown* yields zero playable characters."""
    from src.campaign.parser import parse_characters

    if not parse_characters(markdown):
        raise ValueError("character.md contains no valid playable characters.")


def load_campaigns(campaigns_dir: Path | None = None) -> list[Campaign]:
    """
    Scan *campaigns_dir* for valid campaign folders.

    Returns a sorted list of :class:`Campaign` metadata objects.

    Raises
    ------
    FileNotFoundError
        If *campaigns_dir* does not exist.
    ValueError
        If no valid campaigns are found (includes per-folder error details).
    """
    from src.config import settings  # deferred to avoid circular imports at module level

    base = Path(campaigns_dir) if campaigns_dir is not None else settings.campaigns_dir

    if not base.exists():
        raise FileNotFoundError(f"Campaigns directory not found: {base}")

    campaigns: list[Campaign] = []
    errors: list[str] = []

    for entry in sorted(base.iterdir()):
        if not entry.is_dir():
            continue

        missing: list[str] = []

        for required in sorted(_REQUIRED_FILES):
            if not (entry / required).is_file():
                missing.append(required)

        book = _find_book_file(entry)
        if book is None:
            missing.append(f"{entry.name}.txt")

        if missing:
            errors.append(
                f"  '{entry.name}' is missing: {', '.join(missing)}"
            )
            continue

        try:
            validate_party((entry / "character.md").read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(f"  '{entry.name}' has invalid character.md: {exc}")
            continue

        npcs_candidate = entry / "npcs.md"
        campaigns.append(
            Campaign(
                name=entry.name,
                path=entry,
                readme_path=entry / "README.md",
                character_path=entry / "character.md",
                creature_path=entry / "creature.md",
                book_path=book,  # type: ignore[arg-type]  # never None here
                npcs_path=npcs_candidate if npcs_candidate.is_file() else None,
            )
        )

    if not campaigns:
        hint = ("\n" + "\n".join(errors)) if errors else ""
        raise ValueError(
            f"No valid campaigns found in '{base}'.{hint}"
        )

    return campaigns


async def enrich_campaign(
    parsed: "ParsedCampaign",
    embed_fn: Callable[[list[str]], Awaitable[list[list[float]]]],
    summarise_fn: Callable[[str], Awaitable[str]],
    memory_dir: Path,
    campaign_name: str | None = None,
) -> None:
    """
    Build (or load from cache) the semantic chunks and hierarchical index for
    *parsed* and attach them in place.

    This is called once per session startup, after the LLM and embedder are
    available.  Results are cached to disk so subsequent starts are fast.

    Args:
        parsed: A ParsedCampaign returned by parse_campaign().
        embed_fn: Async embedder — returns a vector per input string.
        summarise_fn: Async LLM function — returns a summary string.
        memory_dir: Base memory directory (e.g. settings.memory_dir).
        campaign_name: Optional canonical campaign folder name. Defaults to
            ``parsed.name`` (never derived from ``README.md`` content).
    """
    import pickle

    from src.campaign.chunker import semantic_chunk, semantic_chunk_scenes
    from src.campaign.index import build_or_load_index
    from src.config import settings as _settings

    cache_name = (campaign_name or parsed.name or "").strip()
    if not cache_name:
        raise ValueError(
            "enrich_campaign requires a canonical campaign name "
            "(pass campaign_name or set parsed.name)."
        )

    # Derive cache paths under the canonical campaign directory.
    cache_dir = memory_dir / cache_name
    chunks_cache = cache_dir / "campaign_chunks.pkl"
    index_cache = cache_dir / "campaign_index.pkl"
    rebuilt_chunks = False

    # ── Chunks (Phase A) ─────────────────────────────────────────────────────
    if chunks_cache.exists():
        log.info("Loading cached campaign chunks from '%s'.", chunks_cache)
        try:
            with open(chunks_cache, "rb") as f:
                loaded_chunks = pickle.load(f)  # noqa: S301 — trusted local file
            # Rebuild legacy caches missing scene_index when scenes are available.
            if parsed.scenes and any(
                getattr(c, "scene_index", None) is None for c in loaded_chunks
            ):
                log.info(
                    "Cached chunks lack scene_index metadata; rebuilding chunks and index."
                )
                parsed.chunks = []
            else:
                parsed.chunks = loaded_chunks
        except Exception as exc:
            log.warning("Failed to load cached chunks (%s); rebuilding.", exc)
            parsed.chunks = []

    if not parsed.chunks:
        log.info("Building semantic chunks for campaign '%s'...", cache_name)
        if parsed.scenes:
            parsed.chunks = await semantic_chunk_scenes(
                parsed.scenes,
                embed_fn,
                breakpoint_threshold=_settings.chunk_breakpoint_threshold,
                min_chunk_sentences=_settings.chunk_min_sentences,
                max_chunk_sentences=_settings.chunk_max_sentences,
            )
        else:
            parsed.chunks = await semantic_chunk(
                parsed.raw_book,
                embed_fn,
                breakpoint_threshold=_settings.chunk_breakpoint_threshold,
                min_chunk_sentences=_settings.chunk_min_sentences,
                max_chunk_sentences=_settings.chunk_max_sentences,
            )
        rebuilt_chunks = True
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(chunks_cache, "wb") as f:
            pickle.dump(parsed.chunks, f)
        log.info("Saved %d chunks to '%s'.", len(parsed.chunks), chunks_cache)

    if not parsed.chunks:
        log.warning("No chunks produced for campaign — hierarchical index skipped.")
        return

    # ── Hierarchical index (Phase C) ─────────────────────────────────────────
    if rebuilt_chunks and index_cache.exists():
        index_cache.unlink()

    parsed.index = await build_or_load_index(
        chunks=parsed.chunks,
        embed_fn=embed_fn,
        summarise_fn=summarise_fn,
        campaign_name=cache_name,
        cache_path=index_cache,
    )
