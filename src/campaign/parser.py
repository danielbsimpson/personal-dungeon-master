"""
Campaign parser — turns raw markdown and text files into structured Pydantic models.

Public API
----------
parse_character(markdown: str) -> Character
parse_characters(markdown: str) -> list[Character]
split_party(markdown: str) -> list[str]
parse_creatures(markdown: str) -> list[Creature]
split_scenes(raw_book: str) -> tuple[list[str], list[str]]
has_structured_scene_headings(raw_book: str) -> bool
parse_campaign(campaign: Campaign) -> ParsedCampaign
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from src.campaign.chunker import CampaignChunk
    from src.campaign.index import CampaignIndex
    from src.campaign.loader import Campaign


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

# Keys that appear as header rows in markdown tables and should be skipped
# when parsing tables as key-value pairs.
_TABLE_HEADER_KEYS: frozenset[str] = frozenset({
    "field", "save", "skill", "item", "stat",
    "element", "details", "bonus", "value", "notes",
    # ability score column headers in creature stat tables
    "str", "dex", "con", "int", "wis", "cha",
})


def _strip_bold(text: str) -> str:
    """Remove ``**…**`` markdown bold markers."""
    return re.sub(r"\*\*([^*]+)\*\*", r"\1", text).strip()


def _parse_int(text: str, default: int = 0) -> int:
    """Extract the first signed integer from *text* (handles '+2', '14 (desc)', '30 ft')."""
    m = re.search(r"-?\d+", text)
    return int(m.group()) if m else default


def _parse_kv_table(block: str) -> dict[str, str]:
    """
    Parse a two-column markdown table (``| Key | Value |``) into a plain dict.

    - Strips ``**…**`` bold markers from both key and value.
    - Skips separator rows (``|---|``) and known header-row keys.
    """
    result: dict[str, str] = {}
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or re.match(r"\|\s*[-:]+", line):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 2:
            key = _strip_bold(parts[0])
            val = _strip_bold(parts[1])
            if key and key.lower() not in _TABLE_HEADER_KEYS:
                result[key] = val
    return result


def _parse_bonus_table(block: str) -> dict[str, int]:
    """Parse a two-column markdown table of ``| Name | +N |`` into ``{name: n}``."""
    result: dict[str, int] = {}
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or re.match(r"\|\s*[-:]+", line):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 2:
            key = _strip_bold(parts[0])
            if key and key.lower() not in _TABLE_HEADER_KEYS:
                result[key] = _parse_int(parts[1])
    return result


def _parse_bullet_list(block: str) -> list[str]:
    """Extract items from a markdown bullet list (``- item`` or ``* item``)."""
    return [
        m.group(1).strip()
        for line in block.splitlines()
        if (m := re.match(r"^\s*[-*]\s+(.+)", line))
    ]


def _section(text: str, heading: str, level: int = 2) -> str:
    """
    Extract content beneath a markdown heading (at the given level), up to
    (but not including) the next heading of the same or higher level.

    Uses a prefix match so ``_section(text, "Skills", 2)`` matches
    ``## Skills (Proficient)`` and ``_section(text, "Features", 2)`` matches
    ``## Features & Traits``.

    Returns an empty string if the heading is not found.
    """
    hashes = "#" * level
    pattern = re.compile(
        rf"^{re.escape(hashes)}\s+{re.escape(heading)}.*?$",
        re.MULTILINE | re.IGNORECASE,
    )
    m = pattern.search(text)
    if not m:
        return ""
    start = m.end()
    next_h = re.compile(r"^#{1," + str(level) + r"}\s", re.MULTILINE)
    nm = next_h.search(text, start)
    return text[start : nm.start() if nm else len(text)].strip()


# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────


class AbilityScores(BaseModel):
    strength: int = 10
    dexterity: int = 10
    constitution: int = 10
    intelligence: int = 10
    wisdom: int = 10
    charisma: int = 10


class Character(BaseModel):
    name: str
    character_class: str
    subclass: str = ""
    level: int
    race: str = ""
    background: str = ""
    alignment: str = ""
    hit_points: int
    armor_class: int
    speed: int
    proficiency_bonus: int
    passive_perception: int
    ability_scores: AbilityScores
    saving_throws: dict[str, int] = {}
    skills: dict[str, int] = {}
    spellcasting_ability: str = ""
    spell_save_dc: int = 0
    spell_attack_bonus: int = 0
    cantrips: list[str] = []
    spells_prepared: list[str] = []
    spell_slots: dict[str, int] = {}   # e.g. {"1st": 3}
    equipment: list[dict[str, str]] = []
    features: list[dict[str, str]] = []  # [{name, description}]
    raw_markdown: str


class Creature(BaseModel):
    name: str
    encounter_location: str = ""
    flavor_text: str = ""
    creature_type: str = ""
    size: str = ""
    ac: int = 0
    hit_points_raw: str = ""
    hit_points: int = 0
    speed: str = ""
    challenge: str = ""
    ability_scores: AbilityScores | None = None
    saving_throws: list[str] = []
    damage_immunities: list[str] = []
    condition_immunities: list[str] = []
    senses: list[str] = []
    traits: list[dict[str, str]] = []    # [{name, description}]
    actions: list[dict[str, str]] = []   # [{name, description}]
    encounter_notes: str = ""
    raw_markdown: str


@dataclass
class ParsedCampaign:
    summary: str
    characters: list[Character]  # party order; [0] is the active/primary member
    creatures: list[Creature]
    scenes: list[str]        # each element is one scene's full text (including its header)
    scene_titles: list[str]  # e.g. ["Arrival in Millhaven", ...]
    raw_book: str
    name: str = ""
    npc_notes: str = ""
    # Phase A/C: populated by enrich_campaign() after initial parse
    chunks: list["CampaignChunk"] = field(default_factory=list)
    index: "CampaignIndex | None" = None

    @property
    def character(self) -> Character:
        """Active/primary party member — backward-compatible single-character accessor."""
        return self.characters[0]


# ─────────────────────────────────────────────────────────────────────────────
# Character parsing
# ─────────────────────────────────────────────────────────────────────────────


def _parse_class_field(raw: str) -> tuple[str, str]:
    """Split ``'Wizard (School of Divination)'`` → ``('Wizard', 'School of Divination')``."""
    m = re.match(r"^([^(]+?)\s*(?:\((.+)\))?$", raw.strip())
    if not m:
        return raw.strip(), ""
    return m.group(1).strip(), (m.group(2) or "").strip()


def _parse_core_stats(block: str) -> AbilityScores:
    """Parse the Core Stats table (``Stat | Score | Modifier`` columns)."""
    name_map = {
        "Strength": "strength",
        "Dexterity": "dexterity",
        "Constitution": "constitution",
        "Intelligence": "intelligence",
        "Wisdom": "wisdom",
        "Charisma": "charisma",
    }
    stats: dict[str, int] = {v: 10 for v in name_map.values()}
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or re.match(r"\|\s*[-:]+", line):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 2:
            key = _strip_bold(parts[0])
            if key in name_map:
                stats[name_map[key]] = _parse_int(parts[1])
    return AbilityScores(**stats)


def _parse_features(block: str) -> list[dict[str, str]]:
    """
    Parse ``**Name** — Description`` paragraphs (one feature per paragraph)
    into ``[{name, description}]``.
    """
    features: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for line in block.splitlines():
        m = re.match(r"^\*\*(.+?)\*\*\s*[—\-]+\s*(.*)", line)
        if m:
            if current:
                features.append(current)
            current = {
                "name": m.group(1).strip(),
                "description": m.group(2).strip(),
            }
        elif current:
            stripped = line.strip()
            if stripped:
                current["description"] += " " + stripped
            else:
                # Blank line ends the current feature
                features.append(current)
                current = None

    if current:
        features.append(current)
    return features


def parse_character(markdown: str) -> Character:
    """Parse a ``character.md`` file into a :class:`Character` model."""
    # Character name from first ## heading
    name_m = re.search(r"^##\s+(.+?)$", markdown, re.MULTILINE)
    name = name_m.group(1).strip() if name_m else "Unknown"

    # Character Overview (class, level, HP, AC, speed, etc.)
    overview = _parse_kv_table(_section(markdown, "Character Overview", 2))
    char_class, subclass = _parse_class_field(overview.get("Class", ""))

    # Core Stats
    ability_scores = _parse_core_stats(_section(markdown, "Core Stats", 2))

    # Saving Throws
    saving_throws = _parse_bonus_table(_section(markdown, "Saving Throws", 2))

    # Skills — heading may be "Skills (Proficient)"; _section uses prefix match
    skills = _parse_bonus_table(_section(markdown, "Skills", 2))

    # Spellcasting
    sc_block = _section(markdown, "Spellcasting", 2)
    sc_kv = _parse_kv_table(sc_block)
    spell_slots_raw = _parse_kv_table(_section(sc_block, "Spell Slots", 3))
    spell_slots: dict[str, int] = {}
    for k, v in spell_slots_raw.items():
        try:
            spell_slots[k] = int(v)
        except ValueError:
            pass
    cantrips = _parse_bullet_list(_section(sc_block, "Cantrips Known", 3))
    # Heading may be "Spells Prepared (4)"; _section uses prefix match
    spells_prepared = _parse_bullet_list(_section(sc_block, "Spells Prepared", 3))

    # Equipment — custom two-column parser (Item | Notes)
    equipment: list[dict[str, str]] = []
    for line in _section(markdown, "Equipment", 2).splitlines():
        line = line.strip()
        if not line.startswith("|") or re.match(r"\|\s*[-:]+", line):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 2 and parts[0].lower() not in {"item", "field"}:
            equipment.append({
                "item": _strip_bold(parts[0]),
                "notes": _strip_bold(parts[1]),
            })

    # Features & Traits — heading may be "Features & Traits"; _section uses prefix match
    features = _parse_features(_section(markdown, "Features", 2))

    return Character(
        name=name,
        character_class=char_class,
        subclass=subclass,
        level=_parse_int(overview.get("Level", "1"), default=1),
        race=overview.get("Race", ""),
        background=overview.get("Background", ""),
        alignment=overview.get("Alignment", ""),
        hit_points=_parse_int(overview.get("Hit Points", "0")),
        armor_class=_parse_int(overview.get("Armor Class", "10")),
        speed=_parse_int(overview.get("Speed", "30")),
        proficiency_bonus=_parse_int(overview.get("Proficiency Bonus", "2")),
        passive_perception=_parse_int(overview.get("Passive Perception", "10")),
        ability_scores=ability_scores,
        saving_throws=saving_throws,
        skills=skills,
        spellcasting_ability=sc_kv.get("Spellcasting Ability", ""),
        spell_save_dc=_parse_int(sc_kv.get("Spell Save DC", "0")),
        spell_attack_bonus=_parse_int(sc_kv.get("Spell Attack Bonus", "0")),
        cantrips=cantrips,
        spells_prepared=spells_prepared,
        spell_slots=spell_slots,
        equipment=equipment,
        features=features,
        raw_markdown=markdown,
    )


# Matches a single top-level H1 heading (``# Name``) but not ``## Section``.
_H1_HEADING = re.compile(r"^#(?!#)[ \t]+(.+?)\s*$", re.MULTILINE)


def split_party(markdown: str) -> list[str]:
    """
    Split a ``character.md`` file into one markdown block per party member.

    Party members are delimited by top-level H1 headings (``# Name``).  A file
    with fewer than two H1 headings is treated as a *single* character: a lone
    H1 is assumed to be a file title (the name comes from the first ``##``
    heading), keeping legacy single-character files unchanged.
    """
    matches = list(_H1_HEADING.finditer(markdown))
    if len(matches) < 2:
        return [markdown]
    blocks: list[str] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        blocks.append(markdown[start:end].strip())
    return blocks


def parse_characters(markdown: str) -> list[Character]:
    """
    Parse a ``character.md`` file into an ordered list of :class:`Character`.

    Single-character files (fewer than two H1 headings) yield a one-element
    list identical to :func:`parse_character`, or an empty list if *markdown*
    is blank or contains no heading, class, or HP.  Multi-character (party)
    files use each ``# Name`` H1 as the delimiter *and* the character's name.
    """
    if not markdown.strip():
        return []
    blocks = split_party(markdown)
    multi = len(blocks) > 1
    characters: list[Character] = []
    for block in blocks:
        char = parse_character(block)
        if multi:
            name_m = _H1_HEADING.match(block)
            if name_m:
                char = char.model_copy(update={"name": name_m.group(1).strip()})
        elif (
            char.name == "Unknown"
            and not char.character_class.strip()
            and char.hit_points <= 0
        ):
            continue
        characters.append(char)
    return characters


# ─────────────────────────────────────────────────────────────────────────────
# Creature parsing
# ─────────────────────────────────────────────────────────────────────────────


def _parse_creature_stats_table(block: str) -> AbilityScores | None:
    """
    Parse the ``| STR | DEX | CON | INT | WIS | CHA |`` table that appears in
    creature stat blocks.  Returns ``None`` if the table is not present.
    """
    stat_keys = {"STR", "DEX", "CON", "INT", "WIS", "CHA"}
    in_stats = False
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or re.match(r"\|\s*[-:]+", line):
            continue
        parts = [_strip_bold(p.strip()) for p in line.strip("|").split("|")]
        # Detect the header row
        if all(p in stat_keys for p in parts if p):
            in_stats = True
            continue
        if in_stats:
            vals = [_parse_int(p) for p in parts if p]
            if len(vals) >= 6:
                return AbilityScores(
                    strength=vals[0],
                    dexterity=vals[1],
                    constitution=vals[2],
                    intelligence=vals[3],
                    wisdom=vals[4],
                    charisma=vals[5],
                )
            in_stats = False
    return None


_CREATURE_SUBSECTIONS: frozenset[str] = frozenset({
    "stats",
    "saving throws",
    "damage immunities",
    "condition immunities",
    "senses",
    "traits",
    "actions",
    "bonus actions",
    "legendary actions",
    "reactions",
    "encounter notes",
    "non-combat resolution",
    "skills",
    "resistances",
    "languages",
})

_SIZE_WORDS = r"(Tiny|Small|Medium|Large|Huge|Gargantuan)"
_PIPE_SIZE_TYPE_RE = re.compile(rf"^{_SIZE_WORDS}\s+(.+)$", re.IGNORECASE)
_INLINE_ABILITY_SCORE_RE = re.compile(
    r"\b(STR|DEX|CON|INT|WIS|CHA)\s+(\d+)", re.IGNORECASE
)


def _clean_creature_heading(raw_heading: str) -> tuple[str, str]:
    """Extract ``(name, location)`` from a creature markdown heading.

    Strips trailing italic annotations (e.g. ``*(MM licence required)*``) and
    ``— Custom Stat Block`` suffixes while preserving ``Name (Location)``.
    """
    text = re.sub(r"\s*\*[^*]+\*\s*$", "", raw_heading).strip()
    text = re.sub(r"\s*[—–-]+\s*Custom Stat Block\s*$", "", text, flags=re.IGNORECASE).strip()
    m = re.match(r"^(.+?)(?:\s+\((.+?)\))?\s*$", text)
    if not m:
        return text or "Unknown", ""
    return m.group(1).strip(), (m.group(2) or "").strip()


def _parse_horizontal_stat_table(block: str) -> dict[str, str]:
    """Parse a horizontal table like ``| AC | HP | Speed |`` into a kv dict."""
    header_cells: list[str] | None = None
    for line in block.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            header_cells = None
            continue
        if re.match(r"\|\s*[-:]+", s):
            continue
        parts = [_strip_bold(p.strip()) for p in s.strip("|").split("|")]
        if header_cells is None:
            lowers = {p.lower() for p in parts}
            if len(parts) >= 2 and ({"ac", "hp"} <= lowers or {"ac", "hit points"} <= lowers or {"armor class", "hit points"} <= lowers):
                header_cells = parts
            continue
        if len(parts) >= len(header_cells):
            mapping: dict[str, str] = {}
            for key, val in zip(header_cells, parts):
                k = key.lower()
                if k in ("ac", "armor class"):
                    mapping["AC"] = val
                elif k in ("hp", "hit points"):
                    mapping["Hit Points"] = val
                elif k == "speed":
                    mapping["Speed"] = val
                elif k in ("cr", "challenge"):
                    mapping["Challenge"] = val
            return mapping
        header_cells = None
    return {}


def _parse_pipe_meta_line(block: str) -> dict[str, str]:
    """Parse metadata lines like ``[D&D Beyond](...) | CR 1/2 | Medium Beast | Unaligned``."""
    meta: dict[str, str] = {}
    for line in block.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("|") or s.startswith(">"):
            continue
        if "|" not in s:
            continue
        parts = [p.strip() for p in s.split("|")]
        if not any(re.match(r"^CR\s+", p, re.IGNORECASE) for p in parts):
            continue
        for part in parts:
            cr_m = re.match(r"^CR\s+(.+)$", part, re.IGNORECASE)
            if cr_m:
                meta["Challenge"] = cr_m.group(1).strip()
                continue
            st_m = _PIPE_SIZE_TYPE_RE.match(part)
            if st_m:
                meta["Size"] = st_m.group(1).strip()
                meta["Type"] = st_m.group(2).strip()
        return meta
    return meta


def _parse_inline_ability_scores(block: str) -> AbilityScores | None:
    """Parse ``**Ability Scores:** STR 3 (−4), DEX 13 (+1), ...``."""
    m = re.search(r"^\*\*Ability Scores:\*\*\s*(.+)$", block, re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    line = m.group(1)
    found = {abbr.upper(): int(val) for abbr, val in _INLINE_ABILITY_SCORE_RE.findall(line)}
    if len(found) < 6:
        return None
    return AbilityScores(
        strength=found["STR"],
        dexterity=found["DEX"],
        constitution=found["CON"],
        intelligence=found["INT"],
        wisdom=found["WIS"],
        charisma=found["CHA"],
    )


def _parse_inline_csv_field(block: str, *labels: str) -> list[str]:
    """Parse inline ``**Label:** a, b, c`` fields into a list of strings."""
    for label in labels:
        m = re.search(
            rf"^\*\*{re.escape(label)}:\*\*\s*(.+)$",
            block,
            re.MULTILINE | re.IGNORECASE,
        )
        if m:
            return [item.strip() for item in m.group(1).split(",") if item.strip()]
    return []


def _bold_section(block: str, heading_prefix: str) -> str:
    """Extract bullet lines beneath ``**Heading...:**`` up to the next block."""
    pattern = re.compile(
        rf"^\*\*{re.escape(heading_prefix)}[^*]*:\*\*\s*$",
        re.MULTILINE | re.IGNORECASE,
    )
    m = pattern.search(block)
    if not m:
        return ""
    rest = block[m.end() :]
    end_m = re.search(
        r"^(?:\*\*[^*]+:\*\*|>|---|#{1,3}\s)",
        rest,
        re.MULTILINE,
    )
    return rest[: end_m.start() if end_m else len(rest)].strip()


def _parse_campaign_role_blockquote(block: str) -> str:
    """Extract text from a ``> **Campaign Role:** ...`` blockquote."""
    lines: list[str] = []
    collecting = False
    for line in block.splitlines():
        if line.lstrip().startswith(">"):
            content = line.lstrip()[1:].strip()
            if not collecting:
                m = re.match(r"^\*\*Campaign Role:\*\*\s*(.*)$", content, re.IGNORECASE)
                if m:
                    collecting = True
                    if m.group(1).strip():
                        lines.append(m.group(1).strip())
            elif content:
                lines.append(content)
        elif collecting:
            break
    return " ".join(lines).strip()


def _is_creature_stat_block(creature: Creature) -> bool:
    """Return True if *creature* contains actual stat-block content."""
    return (
        creature.ac > 0
        or creature.hit_points > 0
        or bool(creature.actions)
        or bool(creature.traits)
        or creature.ability_scores is not None
    )


def _is_creature_subsection_heading(heading_text: str) -> bool:
    low = heading_text.strip().lower()
    return any(low == sub or low.startswith(sub + " ") or low.startswith(sub + ":") for sub in _CREATURE_SUBSECTIONS)


def _parse_named_abilities(block: str) -> list[dict[str, str]]:
    """
    Parse bullet items of the form ``- **Name** — description`` or
    ``- **Name.** description`` into ``[{name, description}]``.
    Preserves indented sub-bullets as part of the current ability.
    """
    items: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for line in block.splitlines():
        m = re.match(r"^[-*]\s+\*\*(.+?)\*\*[.\s]*(?:[—\-]\s*)?(.*)", line)
        if m:
            if current:
                items.append(current)
            current = {
                "name": m.group(1).strip().rstrip("."),
                "description": m.group(2).strip(),
            }
        elif current and re.match(r"^\s+[-*]\s+", line):
            sub = re.sub(r"^\s+[-*]\s+", "", line).strip()
            if sub:
                current["description"] = (
                    f"{current['description']} {sub}".strip()
                    if current["description"]
                    else sub
                )
        elif current and line.strip() and not line.strip().startswith("-"):
            current["description"] = f"{current['description']} {line.strip()}".strip()

    if current:
        items.append(current)
    return items


def _flavor_text(block: str) -> str:
    """
    Extract the flavor text paragraphs that precede the first markdown table
    (``|``), metadata/bold stat line, blockquote, or sub-section (``###``).
    """
    newline = block.find("\n")
    rest = block[newline + 1 :].strip() if newline != -1 else ""
    boundary = re.search(r"^(\||#{3}|\*\*|\[D&D Beyond|>)", rest, re.MULTILINE)
    return rest[: boundary.start()].strip() if boundary else rest.strip()


def _parse_creature_block(block: str, *, default_location: str = "") -> Creature:
    """Parse a single creature block (``##`` or ``###`` heading)."""
    header_m = re.match(r"^#{2,3}\s+(.+?)\s*$", block, re.MULTILINE)
    if header_m:
        name, location = _clean_creature_heading(header_m.group(1))
    else:
        name, location = "Unknown", ""
    if not location and default_location:
        location = default_location

    flavor = _flavor_text(block)

    # Key-value metadata: vertical table + horizontal table + pipe meta line.
    # Horizontal tables (e.g. | AC | HP | Speed |) override _parse_kv_table,
    # which would otherwise misread the header row as {"AC": "HP"}.
    kv = _parse_kv_table(block)
    horiz = _parse_horizontal_stat_table(block)
    kv.update(horiz)
    pipe_meta = _parse_pipe_meta_line(block)
    for k, v in pipe_meta.items():
        if k not in kv or not kv[k]:
            kv[k] = v

    # Ability scores — ### Stats table, full-block table, or inline line
    stats_section = _section(block, "Stats", 3)
    ability_scores = (
        _parse_creature_stats_table(stats_section)
        if stats_section
        else _parse_creature_stats_table(block)
    )
    if ability_scores is None:
        ability_scores = _parse_inline_ability_scores(block)

    # Subsections (### heading style OR inline **Label:** style)
    saving_throws = (
        _parse_bullet_list(_section(block, "Saving Throws", 3))
        or _parse_inline_csv_field(block, "Saves", "Saving Throws")
    )
    damage_immunities = (
        _parse_bullet_list(_section(block, "Damage Immunities", 3))
        or _parse_inline_csv_field(block, "Damage Immunities")
    )
    condition_immunities = (
        _parse_bullet_list(_section(block, "Condition Immunities", 3))
        or _parse_inline_csv_field(block, "Condition Immunities")
    )
    senses = (
        _parse_bullet_list(_section(block, "Senses", 3))
        or _parse_inline_csv_field(block, "Senses")
    )

    traits_block = _section(block, "Traits", 3) or _bold_section(block, "Traits")
    traits = _parse_named_abilities(traits_block)

    actions_block = _section(block, "Actions", 3) or _bold_section(block, "Actions")
    actions = _parse_named_abilities(actions_block)
    for extra_heading in ("Bonus Actions", "Legendary Actions", "Reactions"):
        extra_block = (
            _section(block, extra_heading, 3)
            or _bold_section(block, extra_heading)
        )
        if extra_block:
            actions.extend(_parse_named_abilities(extra_block))

    encounter_notes = (
        _section(block, "Encounter Notes", 3)
        or _section(block, "Non-Combat Resolution", 3)
        or _parse_campaign_role_blockquote(block)
    )

    hp_raw = kv.get("Hit Points", "")

    return Creature(
        name=name,
        encounter_location=location,
        flavor_text=flavor,
        creature_type=kv.get("Type", ""),
        size=kv.get("Size", ""),
        ac=_parse_int(kv.get("AC", "0")),
        hit_points_raw=hp_raw,
        hit_points=_parse_int(hp_raw),
        speed=kv.get("Speed", ""),
        challenge=kv.get("Challenge", ""),
        ability_scores=ability_scores,
        saving_throws=saving_throws,
        damage_immunities=damage_immunities,
        condition_immunities=condition_immunities,
        senses=senses,
        traits=traits,
        actions=actions,
        encounter_notes=encounter_notes,
        raw_markdown=block,
    )


def parse_creatures(markdown: str) -> list[Creature]:
    """Parse a ``creature.md`` file into a list of :class:`Creature` models.

    Supports both flat ``## Creature Name`` layouts (e.g. ``example-campaign``)
    and encounter-grouped ``## Section`` -> ``### Creature Name`` layouts
    (e.g. ``Anansi the Spider``), skipping non-stat-block sections such as
    ``## Quick Reference``.
    """
    boundaries = [
        m.start()
        for m in re.finditer(r"^##\s+\S", markdown, re.MULTILINE)
    ]
    if not boundaries:
        return []
    sections = [
        markdown[start : (boundaries[i + 1] if i + 1 < len(boundaries) else len(markdown))].strip()
        for i, start in enumerate(boundaries)
    ]

    creatures: list[Creature] = []
    for section in sections:
        h2_m = re.match(r"^##\s+(.+?)\s*$", section, re.MULTILINE)
        section_title = h2_m.group(1).strip() if h2_m else ""

        # Check for ### child headings that look like distinct creatures
        h3_matches = [
            m
            for m in re.finditer(r"^###\s+(.+?)\s*$", section, re.MULTILINE)
            if not _is_creature_subsection_heading(m.group(1))
        ]
        child_creatures: list[Creature] = []
        if h3_matches:
            # Find all ### boundaries (including subsection headings) so each
            # child stops at the next non-subsection ### heading or section end.
            for idx, m in enumerate(h3_matches):
                start = m.start()
                end = h3_matches[idx + 1].start() if idx + 1 < len(h3_matches) else len(section)
                child_block = section[start:end].strip()
                parsed_child = _parse_creature_block(
                    child_block, default_location=section_title
                )
                if _is_creature_stat_block(parsed_child):
                    child_creatures.append(parsed_child)

        if child_creatures:
            creatures.extend(child_creatures)
        else:
            parsed_top = _parse_creature_block(section)
            if _is_creature_stat_block(parsed_top):
                creatures.append(parsed_top)

    return creatures


# ─────────────────────────────────────────────────────────────────────────────
# Scene splitting
# ─────────────────────────────────────────────────────────────────────────────

_SCENE_MARKER_RE = re.compile(
    r"^(#{2,3}\s+SCENE\s+\d+\s*(?:[—\-–:]\s*(.+?))?\s*)$",
    re.MULTILINE | re.IGNORECASE,
)

_ACT_MARKER_RE = re.compile(
    r"^(#{2,3}\s+((?:ACT|CHAPTER|PART)\s+\d+(?:\s*[—\-–:]\s*.+?)?)\s*)$",
    re.MULTILINE | re.IGNORECASE,
)


def _find_scene_matches(raw_book: str) -> tuple[list[re.Match[str]], bool]:
    """Return ``(matches, is_scene_marker)`` for structured book headings."""
    scene_matches = list(_SCENE_MARKER_RE.finditer(raw_book))
    if scene_matches:
        return scene_matches, True
    act_matches = list(_ACT_MARKER_RE.finditer(raw_book))
    if act_matches:
        return act_matches, False
    return [], False


def has_structured_scene_headings(raw_book: str) -> bool:
    """Return True if *raw_book* has structured ``SCENE`` or ``ACT/CHAPTER/PART`` headings."""
    matches, _ = _find_scene_matches(raw_book)
    return bool(matches)


def split_scenes(raw_book: str) -> tuple[list[str], list[str]]:
    """
    Split the campaign book text into ``(scene_titles, scene_texts)``.

    Checks ``## / ### SCENE N — Title`` markers first, then falls back to
    ``## / ### Act N — Title`` (or ``Chapter`` / ``Part``) markers.  If no
    structured markers are found, the entire book is returned as a single scene.
    """
    matches, is_scene_marker = _find_scene_matches(raw_book)
    if not matches:
        return ["Scene 1"], [raw_book]

    titles: list[str] = []
    scenes: list[str] = []
    for i, m in enumerate(matches):
        if is_scene_marker:
            raw_title = (m.group(2) or "").strip()
            if not raw_title:
                raw_title = re.sub(r"^#{2,3}\s+", "", m.group(1)).strip()
            titles.append(raw_title)
        else:
            titles.append(m.group(2).strip())
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_book)
        scenes.append(raw_book[start:end].strip())

    preamble = raw_book[: matches[0].start()].strip()
    if preamble:
        scenes[0] = f"{preamble}\n\n{scenes[0]}"

    return titles, scenes


# Backward-compatible private alias
_split_scenes = split_scenes


# ─────────────────────────────────────────────────────────────────────────────
# Top-level entry point
# ─────────────────────────────────────────────────────────────────────────────


def parse_campaign(campaign: Campaign) -> ParsedCampaign:
    """Parse all files for *campaign* into a :class:`ParsedCampaign`."""

    summary = campaign.readme_path.read_text(encoding="utf-8")
    characters = parse_characters(campaign.character_path.read_text(encoding="utf-8"))
    if not characters:
        raise ValueError(
            f"Campaign '{campaign.name}' character.md contains no valid playable characters."
        )
    creatures = parse_creatures(campaign.creature_path.read_text(encoding="utf-8"))
    raw_book = campaign.book_path.read_text(encoding="utf-8")
    scene_titles, scenes = split_scenes(raw_book)
    npc_notes = ""
    if getattr(campaign, "npcs_path", None) is not None and campaign.npcs_path.is_file():
        npc_notes = campaign.npcs_path.read_text(encoding="utf-8")

    return ParsedCampaign(
        summary=summary,
        characters=characters,
        creatures=creatures,
        scenes=scenes,
        scene_titles=scene_titles,
        raw_book=raw_book,
        name=campaign.name,
        npc_notes=npc_notes,
    )
