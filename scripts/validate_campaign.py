"""
Campaign validator — checks a campaign folder for structural correctness and
common authoring issues before running a session.

Uses the same required-file rules and parser functions as the runtime loader
and parser so validation accurately predicts whether a campaign will play
cleanly.

Usage
-----
    python scripts/validate_campaign.py campaigns/my-campaign
    python scripts/validate_campaign.py          # validates all campaigns/

Exit codes
----------
0   All checks passed (warnings are non-fatal).
1   One or more errors found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.campaign.loader import _REQUIRED_FILES, validate_party  # noqa: E402
from src.campaign.parser import (  # noqa: E402
    has_structured_scene_headings,
    parse_characters,
    parse_creatures,
    split_scenes,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_OK = "[OK]"
_WARN = "[WARN]"
_ERR = "[ERR]"

# Reasonable ability-score range for D&D 5e (includes racial bonuses & magic).
_SCORE_MIN = 1
_SCORE_MAX = 30

_PLURAL_MISMATCHES: dict[str, str] = {
    "character.md": "characters.md",
    "creature.md": "creatures.md",
}


def _print(tag: str, msg: str) -> None:
    print(f"  {tag}  {msg}")


# ---------------------------------------------------------------------------
# Per-file checks
# ---------------------------------------------------------------------------


def _check_required_files(folder: Path) -> list[str]:
    """Return error messages for any required file missing per loader rules."""
    errors: list[str] = []
    for required in sorted(_REQUIRED_FILES):
        if not (folder / required).is_file():
            plural = _PLURAL_MISMATCHES.get(required)
            if plural and (folder / plural).is_file():
                errors.append(
                    f"Missing required file: {required} "
                    f"(found '{plural}', but loader requires '{required}')"
                )
            else:
                errors.append(f"Missing required file: {required}")
    # Campaign book: must have a .txt whose stem matches the folder name.
    txt = folder / f"{folder.name}.txt"
    if not txt.is_file():
        errors.append(
            f"Missing campaign book: {folder.name}.txt  "
            "(must match the folder name)"
        )
    return errors


def _check_readme(folder: Path) -> list[str]:
    """Check README.md is non-empty and has at least a heading."""
    path = folder / "README.md"
    if not path.is_file():
        return []  # Already caught by required-files check.
    text = path.read_text(encoding="utf-8").strip()
    errors: list[str] = []
    if not text:
        errors.append("README.md is empty.")
    elif not re.search(r"^#\s+", text, re.MULTILINE):
        errors.append("README.md has no top-level heading (# ...).")
    return errors


def _check_npcs(folder: Path) -> list[str]:
    """Check optional npcs.md is non-empty when present."""
    path = folder / "npcs.md"
    if not path.is_file():
        return []
    if not path.read_text(encoding="utf-8").strip():
        return ["npcs.md is empty."]
    return []


def _check_character(folder: Path) -> tuple[list[str], list[str]]:
    """
    Validate character.md using the runtime ``parse_characters`` parser.

    Returns (errors, warnings).
    """
    path = folder / "character.md"
    if not path.is_file():
        return [], []
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    warnings: list[str] = []

    if not text.strip():
        errors.append("character.md is empty.")
        return errors, warnings

    try:
        validate_party(text)
    except ValueError as exc:
        errors.append(f"character.md: {exc}")
        return errors, warnings

    characters = parse_characters(text)

    for char in characters:
        label = char.name or "(unnamed)"
        if not char.name or char.name == "Unknown":
            errors.append("character.md: character is missing a valid name heading.")
        if not char.character_class.strip():
            errors.append(f"character.md: '{label}' is missing a Class field.")
        if char.level < 1:
            errors.append(f"character.md: '{label}' has invalid Level ({char.level}).")
        if char.hit_points <= 0:
            errors.append(
                f"character.md: '{label}' has invalid Hit Points ({char.hit_points}); "
                "must be > 0."
            )
        if char.armor_class <= 0:
            errors.append(
                f"character.md: '{label}' has invalid Armor Class ({char.armor_class})."
            )

        ab = char.ability_scores
        for stat_name, score in (
            ("STR", ab.strength),
            ("DEX", ab.dexterity),
            ("CON", ab.constitution),
            ("INT", ab.intelligence),
            ("WIS", ab.wisdom),
            ("CHA", ab.charisma),
        ):
            if not (_SCORE_MIN <= score <= _SCORE_MAX):
                warnings.append(
                    f"character.md: '{label}' {stat_name} score {score} is outside "
                    f"the valid D&D 5e range ({_SCORE_MIN}–{_SCORE_MAX})."
                )

    return errors, warnings


def _check_creatures(folder: Path) -> tuple[list[str], list[str]]:
    """
    Validate creature.md using the runtime ``parse_creatures`` parser.

    Returns (errors, warnings).
    """
    path = folder / "creature.md"
    if not path.is_file():
        return [], []

    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    warnings: list[str] = []

    if not text.strip():
        errors.append("creature.md is empty.")
        return errors, warnings

    creatures = parse_creatures(text)
    if not creatures:
        warnings.append(
            "creature.md: no creature stat blocks could be parsed."
        )
        return errors, warnings

    for creature in creatures:
        if creature.hit_points <= 0:
            warnings.append(
                f"creature.md: creature '{creature.name}' has no valid HP value."
            )
        if creature.ac <= 0:
            warnings.append(
                f"creature.md: creature '{creature.name}' has no valid AC value."
            )

    return errors, warnings


def _check_campaign_book(folder: Path) -> tuple[list[str], list[str]]:
    """
    Check the campaign .txt book using runtime scene splitting and creature parity.

    Returns (errors, warnings).
    """
    txt = folder / f"{folder.name}.txt"
    if not txt.is_file():
        return [], []

    text = txt.read_text(encoding="utf-8")
    errors: list[str] = []
    warnings: list[str] = []

    if not text.strip():
        errors.append(f"{folder.name}.txt is empty.")
        return errors, warnings

    if not has_structured_scene_headings(text):
        warnings.append(
            f"{folder.name}.txt: no structured scene/act headings found.\n"
            "    The spoiler guard splits on '## SCENE N — Title' or "
            "'### Act N — Title' headings."
        )
    else:
        _titles, scenes = split_scenes(text)
        _print(_OK, f"{folder.name}.txt: {len(scenes)} scene(s) parsed.")

    # Creature name parity using parsed creature names
    creatures_path = folder / "creature.md"
    if creatures_path.is_file():
        creature_text = creatures_path.read_text(encoding="utf-8")
        book_lower = text.lower()
        for creature in parse_creatures(creature_text):
            if creature.name.lower() not in book_lower:
                warnings.append(
                    f"Creature '{creature.name}' is defined in creature.md but "
                    f"not mentioned in {folder.name}.txt."
                )

    return errors, warnings


# ---------------------------------------------------------------------------
# Campaign validator
# ---------------------------------------------------------------------------


def validate_campaign(folder: Path) -> bool:
    """
    Run all checks against a single campaign folder.

    Returns ``True`` if no errors were found (warnings are non-fatal).
    """
    print(f"\n{'─' * 60}")
    print(f"  Campaign: {folder.name}")
    print(f"  Path:     {folder}")
    print(f"{'─' * 60}")

    all_errors: list[str] = []
    all_warnings: list[str] = []

    # Required files
    file_errors = _check_required_files(folder)
    if file_errors:
        all_errors.extend(file_errors)
    else:
        _print(_OK, "All required files present.")

    # README
    readme_errors = _check_readme(folder)
    all_errors.extend(readme_errors)
    if not readme_errors:
        _print(_OK, "README.md looks good.")

    # Optional npcs.md
    npc_errors = _check_npcs(folder)
    all_errors.extend(npc_errors)
    if not npc_errors and (folder / "npcs.md").is_file():
        _print(_OK, "npcs.md looks good.")

    # Character
    char_errors, char_warnings = _check_character(folder)
    all_errors.extend(char_errors)
    all_warnings.extend(char_warnings)
    if not char_errors and not char_warnings:
        _print(_OK, "character.md looks good.")

    # Creatures
    creature_errors, creature_warnings = _check_creatures(folder)
    all_errors.extend(creature_errors)
    all_warnings.extend(creature_warnings)
    if not creature_errors and not creature_warnings:
        _print(_OK, "creature.md looks good.")

    # Campaign book
    book_errors, book_warnings = _check_campaign_book(folder)
    all_errors.extend(book_errors)
    all_warnings.extend(book_warnings)

    # Report
    for w in all_warnings:
        _print(_WARN, w)
    for e in all_errors:
        _print(_ERR, e)

    if not all_errors and not all_warnings:
        print(f"\n  All checks passed for '{folder.name}'.\n")
    elif not all_errors:
        print(
            f"\n  '{folder.name}' passed with {len(all_warnings)} warning(s). "
            "Review warnings above.\n"
        )
    else:
        print(
            f"\n  '{folder.name}' failed with {len(all_errors)} error(s) "
            f"and {len(all_warnings)} warning(s).\n"
        )

    return len(all_errors) == 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = sys.argv[1:]

    # Determine which folders to validate.
    if args:
        folders = [Path(a) for a in args]
    else:
        # Default: validate all subfolders of campaigns/
        campaigns_root = Path(__file__).resolve().parent.parent / "campaigns"
        if not campaigns_root.exists():
            print(f"[ERR]  campaigns/ directory not found at {campaigns_root}")
            sys.exit(1)
        folders = [p for p in sorted(campaigns_root.iterdir()) if p.is_dir()]
        if not folders:
            print(f"[WARN]  No campaign folders found in {campaigns_root}")
            sys.exit(0)

    passed = 0
    failed = 0
    for folder in folders:
        if not folder.is_dir():
            print(f"[ERR]  Not a directory: {folder}")
            failed += 1
            continue
        ok = validate_campaign(folder)
        if ok:
            passed += 1
        else:
            failed += 1

    print("=" * 60)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
