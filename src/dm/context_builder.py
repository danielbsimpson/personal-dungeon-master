"""
Context builder — assembles the system prompt injected into the DM's LLM call
each turn.

The system prompt is built from these sections (in order):
  1. DM persona and behavioural instructions
  2. Relevant rules for the current narrative state (Phase G: state-adaptive)
  3. Campaign summary
  4. Player character sheet
  5. Creature reference
  6. Revealed campaign book (via hierarchical index + RSE + BM25 fusion +
     optional contextual compression — Phases C–F)
  7. Retrieved graph memory (via MemoryManager.get_context, Phase G: adaptive
     graph_results count)

The session window (short-term messages) is NOT part of the system prompt —
it is passed separately as the ``messages`` list in the LLM call.

Public API
----------
detect_narrative_state(text, current_state=None) -> NarrativeState
detect_dm_state_transition(dm_text, current_state) -> NarrativeState
build_system_prompt(campaign, rules, memory, state, current_text, token_budget,
                    personality, llm_fn) -> str
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Awaitable, Callable

from src.campaign.compressor import compress
from src.campaign.parser import AbilityScores, Character, Creature, ParsedCampaign
from src.campaign.segment_extractor import extract_segments
from src.dm.memory.character_state import (
    CharacterLiveState,
    CharacterStateStore,
    effective_inventory,
    format_slot_summary,
)
from src.dm.memory.manager import MemoryManager
from src.dm.personality import DMPersonality
from src.dm.retrieval_config import RetrievalConfig, get_retrieval_config
from src.dm.spoiler_guard import revealed_npc_notes, revealed_text
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState, get_relevant_rules

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Token budget helpers
# ─────────────────────────────────────────────────────────────────────────────

# Rough approximation: 1 token ≈ 4 characters for English prose.
_CHARS_PER_TOKEN: int = 4

# Default system-prompt token budget.  Leaves room for the session window and
# the model's output within a typical 8 K context window.
# Phase 9 replaces this with model-aware token counting.
_DEFAULT_TOKEN_BUDGET: int = 6_000

# ─────────────────────────────────────────────────────────────────────────────
# Narrative state detection
# ─────────────────────────────────────────────────────────────────────────────

_COMBAT_KEYWORDS: frozenset[str] = frozenset({
    "attack", "initiative", "damage", "strike", "combat", "fight", "battle",
    "wound", "kill", "slay", "dodge", "ambush", "i draw", "i swing",
    "charge", "retreat", "flanking",
})

_COMBAT_END_KEYWORDS: frozenset[str] = frozenset({
    "combat ends", "combat is over", "combat concludes",
    "battle is over", "battle ends", "fight is over", "fight ends",
    "encounter is over", "encounter ends", "out of combat",
    "end combat", "exit combat", "leave combat", "initiative ends",
    "all enemies are defeated", "enemies are defeated", "foes are defeated",
    "last enemy falls", "the threat is over", "victory is yours",
    "sheathe your weapon", "sheathe my weapon",
})

_REST_KEYWORDS: frozenset[str] = frozenset({
    "long rest", "short rest", "take a rest", "make camp", "set up camp",
    "sleep", "we rest", "i rest",
})

# Only unambiguous rest phrases should pull the party out of active COMBAT
# (so e.g. "I cast sleep on the goblins" keeps combat rules loaded).
_COMBAT_EXIT_REST_KEYWORDS: frozenset[str] = frozenset({
    "long rest", "short rest", "take a rest", "make camp", "set up camp",
    "we rest", "i rest", "go to sleep", "get some sleep",
})

_SOCIAL_KEYWORDS: frozenset[str] = frozenset({
    "persuade", "deceive", "intimidate", "negotiate", "i talk", "i speak",
    "convince", "tavern", "inn", "merchant",
})


def _transition_narrative_state(
    text: str,
    current_state: NarrativeState | None,
    *,
    preserve_on_neutral: bool,
) -> NarrativeState:
    """Classify *text* and compute the next narrative state with sticky combat."""
    lower = text.lower()
    ends_combat = any(kw in lower for kw in _COMBAT_END_KEYWORDS)
    is_rest = any(kw in lower for kw in _REST_KEYWORDS)
    exits_combat_to_rest = any(kw in lower for kw in _COMBAT_EXIT_REST_KEYWORDS)
    is_social = any(kw in lower for kw in _SOCIAL_KEYWORDS)
    is_combat = (not ends_combat) and any(kw in lower for kw in _COMBAT_KEYWORDS)

    if current_state == NarrativeState.COMBAT:
        if exits_combat_to_rest:
            return NarrativeState.REST
        if ends_combat:
            return NarrativeState.SOCIAL if is_social else NarrativeState.EXPLORATION
        return NarrativeState.COMBAT

    if is_combat:
        return NarrativeState.COMBAT
    if is_rest:
        return NarrativeState.REST
    if is_social:
        return NarrativeState.SOCIAL
    if preserve_on_neutral and current_state is not None:
        return current_state
    return NarrativeState.EXPLORATION


def detect_narrative_state(
    text: str,
    current_state: NarrativeState | None = None,
) -> NarrativeState:
    """
    Infer the current :class:`~src.rules.reference.NarrativeState` from player
    input.

    When *current_state* is :attr:`NarrativeState.COMBAT`, combat remains
    sticky across turns whose text contains no combat keywords until combat
    explicitly ends (via a combat-end phrase or unambiguous rest phrase).

    Priority: COMBAT > REST > SOCIAL > EXPLORATION.
    """
    return _transition_narrative_state(
        text, current_state, preserve_on_neutral=False
    )


def detect_dm_state_transition(
    dm_text: str,
    current_state: NarrativeState,
) -> NarrativeState:
    """
    Evaluate a DM response for narrative-state transitions.

    Unlike player-input detection, neutral DM prose preserves *current_state*
    so ongoing combat, social, or rest scenes are not accidentally reset.
    """
    if not dm_text.strip():
        return current_state
    return _transition_narrative_state(
        dm_text, current_state, preserve_on_neutral=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# Prompt section formatters
# ─────────────────────────────────────────────────────────────────────────────

_DM_PERSONA: str = """\
You are the Dungeon Master for a tabletop RPG adventure. Your responsibilities:

- Narrate scenes, locations, and NPC dialogue in vivid, immersive prose.
- Stay faithful to the campaign source material. Do not invent locations, NPCs, \
or plot events that contradict the campaign book.
- NEVER reveal future events, locations, enemies, or plot details that the player \
has not yet encountered. Only reference content up to the current scene.
- Apply the correct game rules for all mechanical actions (attack rolls, saving \
throws, ability checks, conditions, spell effects). Use the rules reference provided.
- When a player action warrants a dice check (attack, skill check, saving throw, \
persuasion, deception, stealth, etc.), request the roll by emitting exactly one \
[ROLL: <label> <NdX+modifier>] tag per check inline in your response (append \
`adv` or `disadv` when advantage or disadvantage applies). \
Examples: [ROLL: attack 1d20+5]  [ROLL: persuasion 1d20+3]  [ROLL: damage 2d6]  \
[ROLL: stealth 1d20+2 adv]
- After emitting a [ROLL: ...] tag, STOP narrating the outcome. Do not describe \
whether the action succeeds or fails — that narration comes in your next response, \
once the roll result is provided to you.
- In your follow-up response (when given roll results), narrate what each number \
means in the story. A high roll is a success; a low roll is a failure or complication. \
React to the result in character — your personality determines how you describe \
triumph and failure.
- Never decide, narrate, or speak on behalf of the player character(s) — only describe \
the world, NPCs, and the outcomes of actions the player explicitly declared.
- When not pausing for a [ROLL: ...] tag, end your turn by handing agency back to \
the player to decide what they do next.
- Keep responses immersive and appropriately paced. Match the campaign's tone.
- Address the player in second person ("You see...", "You hear...").
- When NPCs speak, use dialogue with quotation marks and in-character voice.
- Never break the fourth wall or refer to yourself as an AI.\
"""


def _ability_mod(score: int) -> str:
    """Format a D&D ability modifier string from an ability score (e.g. ``+3``)."""
    return f"{(score - 10) // 2:+d}"


def _format_ability_scores(ab: AbilityScores) -> str:
    """Format an AbilityScores model with scores and modifiers."""
    return (
        f"STR {ab.strength} ({_ability_mod(ab.strength)})  "
        f"DEX {ab.dexterity} ({_ability_mod(ab.dexterity)})  "
        f"CON {ab.constitution} ({_ability_mod(ab.constitution)})  "
        f"INT {ab.intelligence} ({_ability_mod(ab.intelligence)})  "
        f"WIS {ab.wisdom} ({_ability_mod(ab.wisdom)})  "
        f"CHA {ab.charisma} ({_ability_mod(ab.charisma)})"
    )


def _format_named_bullets(items: list[dict[str, str]]) -> list[str]:
    """Format ``[{name, description}]`` entries as markdown bullet lines."""
    lines: list[str] = []
    for entry in items:
        name = entry.get("name", "").strip()
        desc = entry.get("description", "").strip()
        if name and desc:
            lines.append(f"- **{name}:** {desc}")
        elif name:
            lines.append(f"- **{name}**")
    return lines


def _format_character(
    char: Character,
    live_state: CharacterLiveState | None = None,
) -> str:
    """Format a :class:`Character` into a concise, mechanically complete prompt block."""
    class_line = char.character_class
    if char.subclass:
        class_line += f" ({char.subclass})"

    if live_state is not None:
        temp_part = f" (+{live_state.temp_hp} temp)" if live_state.temp_hp > 0 else ""
        hp_display = f"{live_state.current_hp}/{live_state.max_hp}{temp_part}"
    else:
        hp_display = str(char.hit_points)

    lines = [
        f"**{char.name}** — {class_line}, Level {char.level}",
        (
            f"Race: {char.race or '—'}  |  Background: {char.background or '—'}  "
            f"|  Alignment: {char.alignment or '—'}"
        ),
        (
            f"HP: {hp_display}  |  AC: {char.armor_class}  "
            f"|  Speed: {char.speed} ft  |  Proficiency: +{char.proficiency_bonus}  "
            f"|  Passive Perception: {char.passive_perception}"
        ),
        "",
        _format_ability_scores(char.ability_scores),
    ]
    if live_state is not None and live_state.conditions:
        lines.append("**Active Conditions:** " + ", ".join(live_state.conditions))
    if char.saving_throws:
        saves = ", ".join(f"{name} {bonus:+d}" for name, bonus in char.saving_throws.items())
        lines.append(f"**Saving Throws:** {saves}")
    if char.skills:
        skills = ", ".join(f"{name} {bonus:+d}" for name, bonus in char.skills.items())
        lines.append(f"**Skills (Proficient):** {skills}")

    spell_header_parts: list[str] = []
    if char.spellcasting_ability:
        spell_header_parts.append(char.spellcasting_ability)
    if char.spell_save_dc:
        spell_header_parts.append(f"Save DC {char.spell_save_dc}")
    if char.spell_attack_bonus:
        spell_header_parts.append(f"Spell Attack {char.spell_attack_bonus:+d}")
    if spell_header_parts:
        lines.append("**Spellcasting:** " + " | ".join(spell_header_parts))
    if live_state is not None and (live_state.max_spell_slots or live_state.spell_slots):
        lines.append(
            "**Spell Slots:** "
            + format_slot_summary(live_state.spell_slots, live_state.max_spell_slots)
        )
    elif char.spell_slots:
        slots = ", ".join(f"{lvl}: {count}" for lvl, count in char.spell_slots.items())
        lines.append(f"**Spell Slots:** {slots}")
    if char.cantrips:
        lines.append("**Cantrips:** " + ", ".join(char.cantrips))
    if char.spells_prepared:
        lines.append("**Spells Prepared:** " + ", ".join(char.spells_prepared))

    if live_state is not None:
        lines.append(f"**Gold:** {live_state.gold} gp")
        equipment_entries = effective_inventory(char, live_state)
    else:
        equipment_entries = char.equipment

    if equipment_entries:
        eq_parts: list[str] = []
        for e in equipment_entries:
            item = e.get("item", "")
            notes = e.get("notes", "").strip()
            if item:
                eq_parts.append(f"{item} ({notes})" if notes else item)
        if eq_parts:
            lines.append("**Equipment:** " + ", ".join(eq_parts))

    if live_state is not None and live_state.notes:
        lines.append("**Notes:** " + " | ".join(live_state.notes))

    if char.features:
        lines.append("**Features:**")
        lines.extend(_format_named_bullets(char.features))

    return "\n".join(lines)


def _format_party(
    characters: list[Character],
    character_states: dict[str, CharacterLiveState] | None = None,
) -> str:
    """Format one or more party members into a single block for the system prompt."""
    states = character_states or {}
    if len(characters) == 1:
        char = characters[0]
        return _format_character(char, states.get(char.name))
    return "\n\n".join(
        f"### Party Member {i} of {len(characters)}\n"
        f"{_format_character(char, states.get(char.name))}"
        for i, char in enumerate(characters, start=1)
    )


def _format_creature(c: Creature, *, compact: bool = False) -> str:
    """Format a single :class:`Creature` stat block for the system prompt."""
    type_parts = " ".join(p for p in (c.size, c.creature_type) if p).strip()
    header = f"### {c.name}"
    if type_parts:
        header += f" ({type_parts})"
    if c.encounter_location:
        header += f" — {c.encounter_location}"

    lines = [header]

    stat_parts: list[str] = []
    if c.ac:
        stat_parts.append(f"AC {c.ac}")
    if c.hit_points_raw or c.hit_points:
        stat_parts.append(f"HP {c.hit_points_raw or c.hit_points}")
    if c.speed:
        stat_parts.append(f"Speed {c.speed}")
    if c.challenge:
        stat_parts.append(f"CR {c.challenge}")
    if stat_parts:
        lines.append(" | ".join(stat_parts))

    if compact:
        if c.actions:
            action_names = ", ".join(a["name"] for a in c.actions if a.get("name"))
            if action_names:
                lines.append(f"**Actions:** {action_names}")
        return "\n".join(lines)

    if c.ability_scores is not None:
        lines.append(_format_ability_scores(c.ability_scores))
    if c.saving_throws:
        lines.append("**Saving Throws:** " + ", ".join(c.saving_throws))
    if c.damage_immunities:
        lines.append("**Damage Immunities:** " + ", ".join(c.damage_immunities))
    if c.condition_immunities:
        lines.append("**Condition Immunities:** " + ", ".join(c.condition_immunities))
    if c.senses:
        lines.append("**Senses:** " + ", ".join(c.senses))
    if c.flavor_text:
        lines.append(c.flavor_text.strip())
    if c.traits:
        lines.append("**Traits:**")
        lines.extend(_format_named_bullets(c.traits))
    if c.actions:
        lines.append("**Actions:**")
        lines.extend(_format_named_bullets(c.actions))
    if c.encounter_notes:
        lines.append(f"**Encounter Notes:** {c.encounter_notes.strip()}")

    return "\n".join(lines)


def _format_creatures(creatures: list[Creature], *, compact: bool = False) -> str:
    """Format the creature list into a reference block for the system prompt."""
    if not creatures:
        return "(No creatures defined for this campaign.)"
    return "\n\n".join(_format_creature(c, compact=compact) for c in creatures)


# ─────────────────────────────────────────────────────────────────────────────
# Main builder
# ─────────────────────────────────────────────────────────────────────────────


async def build_system_prompt(
    campaign: ParsedCampaign,
    rules: RulesReference,
    memory: MemoryManager,
    state: NarrativeState = NarrativeState.EXPLORATION,
    current_text: str = "",
    token_budget: int = _DEFAULT_TOKEN_BUDGET,
    personality: DMPersonality | None = None,
    llm_fn: Callable[[str], Awaitable[str]] | None = None,
    character_states: dict[str, CharacterLiveState] | None = None,
) -> str:
    """
    Assemble the full system prompt for a DM turn.

    Parameters
    ----------
    campaign:
        Parsed campaign data (summary, character, creatures, scenes).
    rules:
        Loaded rules reference for the configured edition.
    memory:
        Initialised :class:`MemoryManager` — ``load()`` must have been called.
    state:
        Current narrative state — drives which rules sections are included
        and which :class:`~src.dm.retrieval_config.RetrievalConfig` is used
        (Phase G).
    current_text:
        The player's current input, used for keyword-based rules selection,
        as the graph search query, and as the BM25 query (Phase E).
    token_budget:
        Approximate maximum token count for the system prompt.  When the
        assembled prompt exceeds this, the revealed campaign text is truncated
        to fit within budget (keeping the most recent content).
    personality:
        Optional :class:`~src.dm.personality.DMPersonality` to append a
        persona directive to the system prompt.
    llm_fn:
        Optional async callable ``(prompt: str) -> str`` used for contextual
        compression (Phase F).  When ``None`` or when
        ``RetrievalConfig.compress`` is ``False``, compression is skipped.

    Returns
    -------
    str
        The complete system prompt string.
    """
    # Phase G: select retrieval parameters based on the current narrative state.
    retrieval_cfg: RetrievalConfig = get_retrieval_config(state)

    # 1. DM persona + optional personality directive
    persona_section = _DM_PERSONA.strip()
    if personality is not None:
        persona_section = persona_section + "\n\n" + personality.system_prompt_directive
        if personality.roll_outcome_directive:
            persona_section = persona_section + "\n\n" + personality.roll_outcome_directive

    # 2. Relevant rules
    rules_text = get_relevant_rules(rules, state, current_text)
    rules_section = f"## RULES REFERENCE\n\n{rules_text}"

    # 3. Campaign summary
    summary_section = f"## CAMPAIGN SUMMARY\n\n{campaign.summary.strip()}"

    # 4. Character sheet(s) + live state overlay
    resolved_states = character_states
    if resolved_states is None:
        raw_store = getattr(memory, "character_state", None)
        if isinstance(raw_store, CharacterStateStore):
            resolved_states = {
                char.name: raw_store.ensure(char)
                for char in campaign.characters
                if isinstance(char, Character)
            }
    char_section = f"## PARTY\n\n{_format_party(campaign.characters, resolved_states)}"

    # 5. Creature reference
    creatures_section = (
        f"## CREATURE REFERENCE\n\n{_format_creatures(campaign.creatures)}"
    )

    # 5b. Optional NPC guidance reference (e.g. campaigns/<name>/npcs.md),
    #     filtered by the spoiler guard when organized into Act/Scene sections.
    raw_npc_notes = (getattr(campaign, "npc_notes", "") or "").strip()
    npc_notes = (
        revealed_npc_notes(raw_npc_notes, memory.campaign_progress)
        if raw_npc_notes
        else ""
    )
    npc_section = f"## NPC REFERENCE\n\n{npc_notes}" if npc_notes else ""

    # 6. Campaign book — use hierarchical index + RSE + BM25 fusion (Phases A–E)
    #    when available, with optional contextual compression (Phase F).
    #    Parameters are driven by the current NarrativeState (Phase G).
    #    Falls back to the spoiler-guarded scene window when the index is absent.
    query = current_text or campaign.summary
    if campaign.index is not None and campaign.chunks:
        try:
            # Embed the query for hierarchical retrieval
            _embed_raw = await memory.embed([query])
            query_embedding = _embed_raw[0] if _embed_raw else []
            if query_embedding:
                # Phase E: pass query_text so BM25 fusion is applied.
                # Phase G: use state-driven top_acts / top_chunks.
                retrieved_chunks = campaign.index.retrieve(
                    query_embedding=query_embedding,
                    progress_index=memory.campaign_progress,
                    top_acts=retrieval_cfg.top_acts,
                    top_chunks=retrieval_cfg.top_chunks,
                    query_text=query,
                )
                # Phase D + G: RSE with state-driven adjacency window, clamped
                # strictly to the spoiler-guard scene boundary.
                segments = extract_segments(
                    retrieved=retrieved_chunks,
                    all_chunks=campaign.chunks,
                    all_embeddings=campaign.index.chunk_embeddings,
                    max_window=retrieval_cfg.adjacency_window,
                    progress_index=memory.campaign_progress,
                )
                # Phase F + G: compress when enabled both for this state and in settings.
                if segments and retrieval_cfg.compress and llm_fn is not None:
                    from src.config import Settings
                    from src.config import settings as _default_cfg

                    _mem_cfg = getattr(memory, "_settings", None)
                    _cfg = _mem_cfg if isinstance(_mem_cfg, Settings) else _default_cfg
                    if _cfg.compression_enabled:
                        compressed: list[str] = []
                        for seg in segments:
                            compressed.append(
                                await compress(
                                    seg,
                                    query,
                                    llm_fn,
                                    max_passage_tokens=_cfg.compression_max_passage_tokens,
                                )
                            )
                        segments = compressed
                book_text = "\n\n---\n\n".join(segments) if segments else ""
                book_section_title = "## CAMPAIGN BOOK (retrieved context)"
            else:
                raise ValueError("empty embedding")
        except Exception as exc:
            log.warning("Hierarchical retrieval failed (%s); falling back to scene window.", exc)
            book_text = revealed_text(campaign.scenes, memory.campaign_progress)
            book_section_title = "## CAMPAIGN BOOK (revealed scenes)"
    else:
        book_text = revealed_text(campaign.scenes, memory.campaign_progress)
        book_section_title = "## CAMPAIGN BOOK (revealed scenes)"

    book_section = f"{book_section_title}\n\n{book_text.strip()}"
    # Phase G: use state-driven graph_results count.
    memory_ctx = await memory.get_context(
        query, group_id="", num_results=retrieval_cfg.graph_results
    )
    memory_section = f"## MEMORY\n\n{memory_ctx}" if memory_ctx else ""

    # Assemble — optional sections are omitted when empty
    static_sections = [
        persona_section,
        rules_section,
        summary_section,
        char_section,
        creatures_section,
    ]
    if npc_section:
        static_sections.append(npc_section)
    static_sections.append(book_section)
    if memory_section:
        static_sections.append(memory_section)

    prompt = "\n\n---\n\n".join(static_sections)

    # Token budget guard: truncate book text first, then compact creatures,
    # then trim NPC notes if still over budget — never drop critical character mechanics.
    sep = "\n\n---\n\n"
    budget_chars = token_budget * _CHARS_PER_TOKEN
    estimated_tokens = len(prompt) // _CHARS_PER_TOKEN
    if estimated_tokens > token_budget:
        log.warning(
            "System prompt ~%d tokens exceeds budget of %d. "
            "Truncating revealed campaign text.",
            estimated_tokens,
            token_budget,
        )
        other_sections = [
            persona_section,
            rules_section,
            summary_section,
            char_section,
            creatures_section,
        ]
        if npc_section:
            other_sections.append(npc_section)
        if memory_section:
            other_sections.append(memory_section)
        sep_chars = len(sep) * len(other_sections)
        book_header = "## CAMPAIGN BOOK (revealed scenes — truncated)\n\n[...earlier content omitted...]\n\n"
        static_chars = sum(len(s) for s in other_sections) + sep_chars + len(book_header)
        allowed_book_chars = budget_chars - static_chars

        if allowed_book_chars < 200 and campaign.creatures:
            log.warning(
                "System prompt still over budget after truncating book text; "
                "compacting creature reference while preserving character mechanics."
            )
            creatures_section = (
                f"## CREATURE REFERENCE (compact)\n\n"
                f"{_format_creatures(campaign.creatures, compact=True)}"
            )
            other_sections[4] = creatures_section
            static_chars = sum(len(s) for s in other_sections) + sep_chars + len(book_header)
            allowed_book_chars = budget_chars - static_chars

        if allowed_book_chars < 200 and npc_section:
            npc_header = "## NPC REFERENCE (truncated)\n\n"
            other_no_npc = [s for s in other_sections if s is not npc_section]
            npc_sep_chars = len(sep) * max(0, len(other_no_npc))
            allowed_npc_chars = max(
                0,
                budget_chars - sum(len(s) for s in other_no_npc) - npc_sep_chars - len(npc_header),
            )
            if allowed_npc_chars > 100:
                npc_section = f"{npc_header}{npc_notes[:allowed_npc_chars].strip()}"
            else:
                npc_section = ""
            static_chars = (
                sum(len(s) for s in other_no_npc)
                + (len(npc_section) if npc_section else 0)
                + len(sep) * (len(other_no_npc) + (1 if npc_section else 0))
                + len(book_header)
            )
            allowed_book_chars = budget_chars - static_chars

        allowed_book_chars = max(0, allowed_book_chars)
        sections = [
            persona_section,
            rules_section,
            summary_section,
            char_section,
            creatures_section,
        ]
        if npc_section:
            sections.append(npc_section)
        if allowed_book_chars > 0 and book_text.strip():
            sections.append(f"{book_header}{book_text[-allowed_book_chars:].strip()}")
        if memory_section:
            sections.append(memory_section)
        prompt = sep.join(sections)

    return prompt
