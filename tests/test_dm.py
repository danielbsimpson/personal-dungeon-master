"""Tests for the DM agent core (Phase 6 + Phase 11)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.campaign.parser import AbilityScores, Character, Creature, ParsedCampaign
from src.dm.context_builder import build_system_prompt, detect_narrative_state
from src.dm.dungeon_master import DungeonMaster
from src.dm.personality import DEFAULT_PERSONALITY, PERSONALITIES, get_personality
from src.dm.spoiler_guard import revealed_text
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState

# ─────────────────────────────────────────────────────────────────────────────
# Shared test fixtures
# ─────────────────────────────────────────────────────────────────────────────


def _make_character() -> Character:
    return Character(
        name="Aldric",
        character_class="Fighter",
        level=1,
        hit_points=12,
        armor_class=16,
        speed=30,
        proficiency_bonus=2,
        passive_perception=11,
        ability_scores=AbilityScores(strength=16, dexterity=12, constitution=14),
        raw_markdown="",
    )


def _make_campaign() -> ParsedCampaign:
    return ParsedCampaign(
        summary="A brave hero ventures into the Dungeon of Dread.",
        characters=[_make_character()],
        creatures=[
            Creature(name="Goblin", creature_type="Humanoid", flavor_text="Small and cunning.", raw_markdown=""),
        ],
        scenes=[
            "## Scene One: The Village Gate\nYou arrive at the village gate.",
            "## Scene Two: The Forest Path\nA goblin steps out of the shadows.",
            "## Scene Three: The Dungeon\nThe ancient door creaks open.",
        ],
        scene_titles=["Scene One: The Village Gate", "Scene Two: The Forest Path", "Scene Three: The Dungeon"],
        raw_book=(
            "## Scene One: The Village Gate\nYou arrive at the village gate.\n\n"
            "## Scene Two: The Forest Path\nA goblin steps out of the shadows.\n\n"
            "## Scene Three: The Dungeon\nThe ancient door creaks open."
        ),
    )


def _make_rules() -> RulesReference:
    """Minimal RulesReference that satisfies get_relevant_rules without real files."""
    return RulesReference(
        edition="5e",
        sections={
            "core": "## Core Rules\nProficiency bonus: +2. Ability checks: d20 + modifier.",
            "combat": "## Combat\nInitiative: d20 + DEX modifier. Attack roll: d20 + mod.",
            "conditions": "## Conditions\nBlinded: can't see.",
            "equipment": "## Equipment\nLongsword: 1d8 slashing.",
        },
    )


def _make_memory(progress: int = 0, search_result: str = "") -> MagicMock:
    """Return a MagicMock MemoryManager with sensible async defaults."""
    memory = MagicMock()
    memory.campaign_progress = progress
    memory.get_context = AsyncMock(return_value=search_result)
    memory.record_turn = AsyncMock()
    memory.session_messages = MagicMock(return_value=[])
    return memory


# ─────────────────────────────────────────────────────────────────────────────
# TestSpoilerGuard
# ─────────────────────────────────────────────────────────────────────────────


class TestSpoilerGuard:
    def test_progress_zero_returns_only_first_scene(self):
        scenes = ["Scene A", "Scene B", "Scene C"]
        assert revealed_text(scenes, 0) == "Scene A"

    def test_returns_scenes_up_to_and_including_progress(self):
        scenes = ["Scene A", "Scene B", "Scene C"]
        result = revealed_text(scenes, 1)
        assert result == "Scene A\n\nScene B"
        assert "Scene C" not in result

    def test_clamps_progress_beyond_last_scene(self):
        scenes = ["Scene A", "Scene B"]
        assert revealed_text(scenes, 99) == "Scene A\n\nScene B"

    def test_empty_scenes_returns_empty_string(self):
        assert revealed_text([], 5) == ""

    def test_all_scenes_returned_at_last_index(self):
        scenes = ["A", "B", "C"]
        assert revealed_text(scenes, 2) == "A\n\nB\n\nC"


# ─────────────────────────────────────────────────────────────────────────────
# TestDetectNarrativeState
# ─────────────────────────────────────────────────────────────────────────────


class TestDetectNarrativeState:
    def test_combat_keywords_return_combat(self):
        assert detect_narrative_state("I attack the goblin with my sword") == NarrativeState.COMBAT

    def test_damage_keyword_returns_combat(self):
        assert detect_narrative_state("How much damage does it deal?") == NarrativeState.COMBAT

    def test_rest_keywords_return_rest(self):
        assert detect_narrative_state("We take a long rest in the cave") == NarrativeState.REST

    def test_social_keywords_return_social(self):
        assert detect_narrative_state("I try to persuade the innkeeper") == NarrativeState.SOCIAL

    def test_neutral_text_defaults_to_exploration(self):
        assert detect_narrative_state("I look around the room carefully") == NarrativeState.EXPLORATION

    def test_empty_string_defaults_to_exploration(self):
        assert detect_narrative_state("") == NarrativeState.EXPLORATION


# ─────────────────────────────────────────────────────────────────────────────
# TestBuildSystemPrompt
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildSystemPrompt:
    async def test_prompt_contains_persona_and_campaign_sections(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory()

        prompt = await build_system_prompt(campaign, rules, memory)

        assert "Dungeon Master" in prompt
        assert "A brave hero ventures" in prompt
        assert "Aldric" in prompt
        assert "Goblin" in prompt
        assert "RULES REFERENCE" in prompt

    def test_spoiler_guard_hides_future_scenes_at_progress_zero(self):
        """Sync wrapper so we can test the spoiler guard logic directly."""
        campaign = _make_campaign()
        # revealed_text at progress=0 should only have Scene One
        text = revealed_text(campaign.scenes, 0)
        assert "Scene One" in text
        assert "Scene Two" not in text
        assert "Scene Three" not in text

    async def test_spoiler_guard_reveals_scenes_up_to_current_progress(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory(progress=1)

        prompt = await build_system_prompt(campaign, rules, memory)

        assert "Scene One" in prompt
        assert "Scene Two" in prompt
        assert "Scene Three" not in prompt

    async def test_memory_context_included_when_non_empty(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory(search_result="## Remembered Context\n- The village elder is friendly.")

        prompt = await build_system_prompt(campaign, rules, memory)

        assert "village elder is friendly" in prompt
        assert "MEMORY" in prompt

    async def test_memory_context_omitted_when_empty(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory(search_result="")

        prompt = await build_system_prompt(campaign, rules, memory)

        assert "MEMORY" not in prompt

    async def test_combat_state_includes_combat_rules(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory()

        prompt = await build_system_prompt(
            campaign, rules, memory, state=NarrativeState.COMBAT
        )

        assert "COMBAT" in prompt.upper()

    async def test_example_campaign_prompt_includes_full_creature_stats_and_character_mechanics(self):
        from src.campaign.loader import load_campaigns
        from src.campaign.parser import parse_campaign

        meta = next(c for c in load_campaigns() if c.name == "example-campaign")
        campaign = parse_campaign(meta)
        rules = _make_rules()
        memory = _make_memory(progress=2)

        prompt = await build_system_prompt(
            campaign, rules, memory, state=NarrativeState.COMBAT
        )

        # Full creature mechanics (Coldstone's Warden & Vault Ooze)
        assert "AC 20" in prompt
        assert "60" in prompt
        assert "Speed 30 ft" in prompt
        assert "Lightning, Poison" in prompt
        assert "Blinded, Charmed" in prompt
        assert "Magic Resistance" in prompt
        assert "Spell Immunity" in prompt
        assert "Longsword" in prompt
        assert "+6 to hit" in prompt
        assert "DC 12 Insight" in prompt
        assert "AC 8" in prompt
        assert "Pseudopod" in prompt

        # Full character mechanics (Torben Ashford)
        assert "Arcana +5" in prompt
        assert "Intelligence +5" in prompt
        assert "Save DC 13" in prompt
        assert "Spell Attack +5" in prompt
        assert "1st: 3" in prompt
        assert "Mage Hand" in prompt
        assert "Quarterstaff (1d6 bludgeoning" in prompt
        assert "Portent" in prompt
        assert "7" in prompt and "14" in prompt

    async def test_prompt_includes_anti_godmoding_rules(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory()

        prompt = await build_system_prompt(campaign, rules, memory)
        lower = prompt.lower()
        assert "never decide" in lower
        assert "player character" in lower
        assert "next action" in lower or "what they do next" in lower

    async def test_tight_token_budget_preserves_character_mechanics_and_respects_budget(self):
        from src.campaign.loader import load_campaigns
        from src.campaign.parser import parse_campaign

        meta = next(c for c in load_campaigns() if c.name == "example-campaign")
        campaign = parse_campaign(meta)
        rules = _make_rules()
        memory = _make_memory(
            progress=2,
            search_result="## Remembered Context\n- " + ("Remember this fact. " * 20),
        )

        # Give a tight budget well below the full ~4676-token prompt that forces
        # book truncation and creature compaction while leaving room for core sections.
        tight_budget = 1_900
        prompt = await build_system_prompt(
            campaign,
            rules,
            memory,
            state=NarrativeState.EXPLORATION,
            token_budget=tight_budget,
        )

        # Character mechanics must remain intact.
        assert "Arcana +5" in prompt
        assert "Save DC 13" in prompt
        assert "Portent" in prompt
        # Truncated prompt should fit within the tight budget (allow small margin for headers).
        assert len(prompt) // 4 <= tight_budget + 50


# ─────────────────────────────────────────────────────────────────────────────
# TestDungeonMaster
# ─────────────────────────────────────────────────────────────────────────────


class TestDungeonMaster:
    def _make_dm(
        self,
        llm_response: str = "You enter the dungeon.",
        progress: int = 0,
        search_result: str = "",
    ) -> DungeonMaster:
        llm = MagicMock()
        llm.complete = MagicMock(return_value=llm_response)
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory(progress=progress, search_result=search_result)
        return DungeonMaster(llm, campaign, rules, memory)

    async def test_respond_returns_llm_response(self):
        dm = self._make_dm(llm_response="The torches flicker.")
        result = await dm.respond("I look around.")
        assert result == "The torches flicker."

    async def test_respond_calls_llm_with_system_prompt_and_player_input(self):
        dm = self._make_dm()
        await dm.respond("I search the chest.")
        call_args = dm._llm.complete.call_args
        messages = call_args[0][0]
        # First message must be the system prompt
        assert messages[0]["role"] == "system"
        assert "Dungeon Master" in messages[0]["content"]
        # Last message must be the player input
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "I search the chest."

    async def test_respond_records_turn_in_memory(self):
        dm = self._make_dm(llm_response="A goblin snarls.")
        await dm.respond("I attack!")
        dm._memory.record_turn.assert_called_once_with(
            "I attack!", "A goblin snarls.", 1, None
        )

    async def test_respond_increments_turn_counter(self):
        dm = self._make_dm()
        assert dm._turn == 0
        await dm.respond("First action.")
        assert dm._turn == 1
        await dm.respond("Second action.")
        assert dm._turn == 2

    async def test_start_campaign_returns_string_and_records_turn(self):
        dm = self._make_dm(llm_response="Welcome, adventurer!")
        result = await dm.start_campaign()
        assert result == "Welcome, adventurer!"
        dm._memory.record_turn.assert_called_once()

    async def test_respond_advances_progress_when_next_scene_title_in_response(self):
        dm = self._make_dm(
            llm_response="You step onto the Forest Path. Scene Two: The Forest Path begins.",
            progress=0,
        )
        await dm.respond("I leave the village.")
        dm._memory.advance_progress.assert_called_once_with(1)

    async def test_respond_does_not_advance_progress_without_next_scene_title(self):
        dm = self._make_dm(
            llm_response="Nothing interesting happens. You wait.",
            progress=0,
        )
        await dm.respond("I look around.")
        dm._memory.advance_progress.assert_not_called()

    async def test_respond_does_not_advance_past_last_scene(self):
        # progress=2 is the last scene (index 2 of 3)
        dm = self._make_dm(
            llm_response="The dungeon swallows you whole.",
            progress=2,
        )
        await dm.respond("I enter the dungeon.")
        dm._memory.advance_progress.assert_not_called()

    async def test_respond_uses_session_window_messages(self):
        dm = self._make_dm()
        prior = [{"role": "assistant", "content": "You see a door."}]
        dm._memory.session_messages = MagicMock(return_value=prior)
        await dm.respond("I open the door.")
        messages = dm._llm.complete.call_args[0][0]
        # session messages appear between system prompt and new user message
        assert messages[1] == prior[0]


# ─────────────────────────────────────────────────────────────────────────────
# Party support (Phase 15)
# ─────────────────────────────────────────────────────────────────────────────


def _make_party_campaign() -> ParsedCampaign:
    base = _make_campaign()
    aldric = base.character
    mira = aldric.model_copy(update={"name": "Mira", "character_class": "Wizard"})
    return ParsedCampaign(
        summary=base.summary,
        characters=[aldric, mira],
        creatures=base.creatures,
        scenes=base.scenes,
        scene_titles=base.scene_titles,
        raw_book=base.raw_book,
    )


class TestPartySupport:
    def _make_dm(self, llm_response: str = "The party advances.") -> DungeonMaster:
        llm = MagicMock()
        llm.complete = MagicMock(return_value=llm_response)
        return DungeonMaster(llm, _make_party_campaign(), _make_rules(), _make_memory())

    def test_active_character_defaults_to_first(self):
        dm = self._make_dm()
        assert dm.active_character_index == 0
        assert dm.active_character.name == "Aldric"

    def test_set_active_character_switches_member(self):
        dm = self._make_dm()
        dm.set_active_character(1)
        assert dm.active_character.name == "Mira"

    def test_set_active_character_out_of_range_raises(self):
        dm = self._make_dm()
        with pytest.raises(IndexError):
            dm.set_active_character(5)

    async def test_system_prompt_lists_all_party_members(self):
        dm = self._make_dm()
        await dm.respond("We look around.")
        system_prompt = dm._llm.complete.call_args[0][0][0]["content"]
        assert "## PARTY" in system_prompt
        assert "Aldric" in system_prompt
        assert "Mira" in system_prompt

    async def test_speaker_attribution_in_user_message(self):
        dm = self._make_dm()
        await dm.respond("I cast a spell.", speaker="Mira")
        user_msg = dm._llm.complete.call_args[0][0][-1]
        assert user_msg["content"] == "[Mira] I cast a spell."

    async def test_speaker_forwarded_to_record_turn(self):
        dm = self._make_dm()
        await dm.respond("I cast a spell.", speaker="Mira")
        dm._memory.record_turn.assert_called_once_with(
            "I cast a spell.", "The party advances.", 1, "Mira"
        )


# ─────────────────────────────────────────────────────────────────────────────
# TestDungeonMasterStream (Phase 10)
# ─────────────────────────────────────────────────────────────────────────────


class TestDungeonMasterStream:
    """Tests for DungeonMaster.respond_stream()."""

    def _make_streaming_dm(self, chunks: list[str], progress: int = 0) -> DungeonMaster:
        """Create a DM whose LLM streams the given list of string chunks."""
        llm = MagicMock()
        llm.complete = MagicMock(return_value="".join(chunks))
        llm.stream = MagicMock(return_value=iter(chunks))
        llm.context_window = 4096
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory(progress=progress)
        return DungeonMaster(llm, campaign, rules, memory)

    async def _collect(self, gen) -> list[str]:
        """Drain an async generator into a list."""
        result = []
        async for chunk in gen:
            result.append(chunk)
        return result

    async def test_stream_yields_multiple_chunks(self):
        """respond_stream yields incremental chunks from the LLM stream."""
        dm = self._make_streaming_dm(["The ", "torch ", "flickers."])
        chunks = await self._collect(dm.respond_stream("I look around."))
        assert "".join(chunks) == "The torch flickers."

    async def test_stream_records_turn_in_memory(self):
        """respond_stream records the full assembled response in memory."""
        dm = self._make_streaming_dm(["A goblin ", "snarls."])
        await self._collect(dm.respond_stream("I attack!"))
        dm._memory.record_turn.assert_called_once()
        call_args = dm._memory.record_turn.call_args[0]
        assert call_args[0] == "I attack!"
        assert call_args[1] == "A goblin snarls."

    async def test_stream_cancel_event_stops_early(self):
        """Setting the cancel_event mid-stream stops the generator."""
        import threading

        cancel_event = threading.Event()

        # Stream 5 chunks; cancel after the first by setting the event.
        emitted: list[str] = []
        call_count = 0

        def _side_effect_chunks(*_args, **_kwargs):
            nonlocal call_count
            for chunk in ["one", "two", "three", "four", "five"]:
                if call_count == 1:
                    cancel_event.set()
                call_count += 1
                yield chunk

        dm = self._make_streaming_dm([])
        dm._llm.stream = MagicMock(side_effect=_side_effect_chunks)

        async for chunk in dm.respond_stream("go", cancel_event=cancel_event):
            emitted.append(chunk)

        # The interrupted marker must appear.
        assert any("interrupted" in c for c in emitted)
        # Fewer than all 5 chunks should have been emitted before interruption.
        non_marker = [c for c in emitted if "interrupted" not in c]
        assert len(non_marker) < 5

    async def test_stream_roll_tag_buffered_across_chunks(self):
        """A [ROLL: ...] tag split across two chunks is resolved correctly."""
        dm = self._make_streaming_dm(["You swing! [ROLL: att", "ack 1d20+5] The blade bites."])

        chunks = await self._collect(dm.respond_stream("I attack."))
        full = "".join(chunks)

        # The raw tag must not appear verbatim — it should be resolved.
        assert "[ROLL: attack 1d20+5]" not in full
        # The resolved result should contain numeric dice output.
        assert "attack" in full.lower()

    async def test_stream_interrupted_response_still_recorded(self):
        """Even when cancelled early, the partial response is recorded in memory."""
        import threading

        cancel_event = threading.Event()
        cancel_event.set()  # Pre-cancel — immediately interrupted.

        dm = self._make_streaming_dm(["Never ", "seen."])
        await self._collect(dm.respond_stream("hello", cancel_event=cancel_event))

        # record_turn must still be called even with a pre-set cancel event.
        dm._memory.record_turn.assert_called_once()


class TestSplitSafeText:
    """Unit tests for DungeonMaster._split_safe_text (roll-tag buffering)."""

    def _split(self, buf: str) -> tuple[str, str, list]:
        results: list = []
        safe, remaining = DungeonMaster._split_safe_text(buf, results)
        return safe, remaining, results

    def test_no_roll_tag_yields_all(self):
        safe, remaining, _ = self._split("Hello world.")
        assert safe == "Hello world."
        assert remaining == ""

    def test_complete_roll_tag_is_resolved(self):
        safe, remaining, results = self._split("[ROLL: attack 1d20+5]")
        assert "[ROLL:" not in safe
        assert remaining == ""
        assert len(results) == 1

    def test_incomplete_roll_tag_is_buffered(self):
        safe, remaining, results = self._split("Before [ROLL: attack 1d20")
        assert safe == "Before "
        assert remaining == "[ROLL: attack 1d20"
        assert results == []

    def test_text_after_complete_tag_is_yielded(self):
        safe, remaining, results = self._split("[ROLL: attack 1d20+0] hits!")
        assert "hits!" in safe
        assert remaining == ""
        assert len(results) == 1

    def test_multiple_complete_tags_all_resolved(self):
        buf = "[ROLL: attack 1d20+3] and [ROLL: damage 1d8+0]"
        safe, remaining, results = self._split(buf)
        assert "[ROLL:" not in safe
        assert remaining == ""
        assert len(results) == 2


# ─────────────────────────────────────────────────────────────────────────────
# TestPersonality (Phase 11)
# ─────────────────────────────────────────────────────────────────────────────


class TestGetPersonality:
    def test_returns_personality_by_exact_name(self):
        p = get_personality("The Sage")
        assert p.name == "The Sage"

    def test_lookup_is_case_insensitive(self):
        assert get_personality("the bard") == get_personality("The Bard")
        assert get_personality("THE WARDEN") == get_personality("The Warden")

    def test_raises_for_unknown_name(self):
        with pytest.raises(ValueError, match="Unknown DM personality"):
            get_personality("The Robot")

    def test_error_message_lists_valid_options(self):
        with pytest.raises(ValueError, match="The Sage"):
            get_personality("nonexistent")

    def test_default_personality_is_the_sage(self):
        assert DEFAULT_PERSONALITY.name == "The Sage"

    def test_all_six_personalities_defined(self):
        names = {p.name for p in PERSONALITIES}
        assert names == {
            "The Sage",
            "The Chronicler",
            "The Bard",
            "The Tactician",
            "The Warden",
            "The Mentor",
        }

    def test_every_personality_has_non_empty_directive(self):
        for p in PERSONALITIES:
            assert p.system_prompt_directive.strip(), (
                f"{p.name} has an empty system_prompt_directive"
            )

    def test_directive_contains_personality_name(self):
        for p in PERSONALITIES:
            assert p.name in p.system_prompt_directive, (
                f"{p.name}'s directive does not reference its own name"
            )


class TestPersonalityInSystemPrompt:
    """Verify that personality directives are injected into the system prompt."""

    async def test_directive_appears_in_prompt(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory()

        for personality in PERSONALITIES:
            prompt = await build_system_prompt(
                campaign, rules, memory, personality=personality
            )
            # The directive header must be present.
            assert f"DM Personality — {personality.name}" in prompt, (
                f"Directive for '{personality.name}' missing from system prompt"
            )

    async def test_no_personality_omits_directive_block(self):
        campaign = _make_campaign()
        rules = _make_rules()
        memory = _make_memory()

        prompt = await build_system_prompt(campaign, rules, memory, personality=None)
        assert "DM Personality" not in prompt

    async def test_default_personality_applied_when_none_passed_to_dm(self):
        """DungeonMaster defaults to The Sage when no personality is supplied."""
        llm = MagicMock()
        llm.complete = MagicMock(return_value="Welcome!")
        llm.context_window = 4096
        dm = DungeonMaster(llm, _make_campaign(), _make_rules(), _make_memory())
        assert dm.personality.name == "The Sage"

    async def test_explicit_personality_stored_on_dm(self):
        bard = get_personality("The Bard")
        llm = MagicMock()
        llm.complete = MagicMock(return_value="Welcome!")
        llm.context_window = 4096
        dm = DungeonMaster(
            llm, _make_campaign(), _make_rules(), _make_memory(), personality=bard
        )
        assert dm.personality is bard

    async def test_set_personality_changes_active_personality(self):
        llm = MagicMock()
        llm.complete = MagicMock(return_value="Welcome!")
        llm.context_window = 4096
        dm = DungeonMaster(llm, _make_campaign(), _make_rules(), _make_memory())
        assert dm.personality.name == "The Sage"

        warden = get_personality("The Warden")
        dm.set_personality(warden)
        assert dm.personality is warden

    async def test_personality_directive_in_respond_system_prompt(self):
        """respond() passes the personality to the system prompt."""
        tactician = get_personality("The Tactician")
        llm = MagicMock()
        llm.complete = MagicMock(return_value="You proceed.")
        llm.context_window = 4096
        dm = DungeonMaster(
            llm, _make_campaign(), _make_rules(), _make_memory(), personality=tactician
        )
        await dm.respond("I look around.")
        messages = llm.complete.call_args[0][0]
        system_prompt = messages[0]["content"]
        assert "The Tactician" in system_prompt


# ─────────────────────────────────────────────────────────────────────────────
# TestTwoPhaseRolls (ACTION plan)
# ─────────────────────────────────────────────────────────────────────────────


class TestTwoPhaseRolls:
    """Tests for the player-driven two-phase dice roll flow."""

    def _make_dm(self, first_response: str, second_response: str = "") -> DungeonMaster:
        """DM whose LLM returns *first_response* on call 1, *second_response* on call 2."""
        llm = MagicMock()
        call_count = 0

        def _side_effect(messages, **_kwargs):
            nonlocal call_count
            call_count += 1
            return first_response if call_count == 1 else second_response

        llm.complete = MagicMock(side_effect=_side_effect)
        llm.context_window = 4096
        return DungeonMaster(llm, _make_campaign(), _make_rules(), _make_memory())

    async def test_respond_no_rolls_unchanged(self):
        """When no roll tags are present, respond() uses a single LLM call."""
        dm = self._make_dm(first_response="You find a potion on the shelf.")
        result = await dm.respond("I search the room.")

        assert dm._llm.complete.call_count == 1
        assert result == "You find a potion on the shelf."
        dm._memory.record_turn.assert_called_once_with(
            "I search the room.", "You find a potion on the shelf.", 1, None
        )

    async def test_respond_two_phase_with_rolls(self):
        """respond() auto-rolls and calls the LLM twice when tags are present."""
        dm = self._make_dm(
            first_response="You swing your sword! [ROLL: attack 1d20+5]",
            second_response="The blade strikes true!",
        )
        result = await dm.respond("I attack the goblin!")

        assert dm._llm.complete.call_count == 2
        assert result == "The blade strikes true!"

        # Verify second-pass message structure.
        second_call_msgs = dm._llm.complete.call_args_list[1][0][0]
        assert second_call_msgs[0]["role"] == "system"
        assert second_call_msgs[1]["role"] == "user"
        assert second_call_msgs[1]["content"] == "I attack the goblin!"
        assert second_call_msgs[2]["role"] == "assistant"
        assert "[Awaiting roll: attack]" in second_call_msgs[2]["content"]
        assert "[ROLL:" not in second_call_msgs[2]["content"]
        assert second_call_msgs[3]["role"] == "user"
        assert "Roll results:" in second_call_msgs[3]["content"]
        assert "Please narrate the outcome." in second_call_msgs[3]["content"]

    async def test_respond_two_phase_records_roll_footer(self):
        """respond_with_rolls() stores a roll summary footer in the recorded response."""
        from src.dice.die import Die, RollResult

        dm = self._make_dm(
            first_response="Persuade the guard. [ROLL: persuasion 1d20+3]",
            second_response="The guard lets you through.",
        )
        # Use first_pass + respond_with_rolls directly to supply a known result.
        _first, roll_requests = await dm.first_pass("I persuade the guard.")
        manual_result = RollResult(die=Die.D20, rolls=[14], modifier=3, total=17, label="persuasion")
        await dm.respond_with_rolls("I persuade the guard.", [manual_result])

        call_args = dm._memory.record_turn.call_args[0]
        recorded_response = call_args[1]
        assert "[Rolls this turn: Persuasion 17]" in recorded_response

    async def test_respond_two_phase_roll_result_in_second_pass_message(self):
        """The roll result value appears in the second-pass user message."""
        from src.dice.die import Die, RollResult

        dm = self._make_dm(
            first_response="Roll for stealth! [ROLL: stealth 1d20+2]",
            second_response="You slip past undetected.",
        )
        _first, roll_requests = await dm.first_pass("I sneak past the guard.")
        manual_result = RollResult(die=Die.D20, rolls=[16], modifier=2, total=18, label="stealth")
        await dm.respond_with_rolls("I sneak past the guard.", [manual_result])

        second_call_msgs = dm._llm.complete.call_args_list[1][0][0]
        roll_user_msg = second_call_msgs[3]["content"]
        assert "Stealth" in roll_user_msg
        assert "18" in roll_user_msg

    async def test_personality_directive_in_second_pass(self):
        """The active personality's roll_outcome_directive appears in the second-pass system prompt."""
        from src.dm.personality import get_personality

        sage = get_personality("The Sage")
        llm = MagicMock()
        call_count = 0

        def _side_effect(messages, **_kwargs):
            nonlocal call_count
            call_count += 1
            return (
                "Roll for it! [ROLL: attack 1d20+4]"
                if call_count == 1
                else "You land the blow."
            )

        llm.complete = MagicMock(side_effect=_side_effect)
        llm.context_window = 4096
        dm = DungeonMaster(
            llm, _make_campaign(), _make_rules(), _make_memory(), personality=sage
        )

        await dm.respond("I attack.")

        assert sage.roll_outcome_directive, "The Sage must have a roll_outcome_directive"
        second_call_msgs = llm.complete.call_args_list[1][0][0]
        system_prompt = second_call_msgs[0]["content"]
        assert sage.roll_outcome_directive[:40] in system_prompt

    async def test_finalize_no_roll_turn_records_turn(self):
        """finalize_no_roll_turn() records the turn and clears pending state."""
        dm = self._make_dm(first_response="Nothing happens.")
        _first, _reqs = await dm.first_pass("I wait.")

        assert dm._pending_player_input == "I wait."
        await dm.finalize_no_roll_turn("I wait.", "Nothing happens.")
        assert dm._pending_player_input is None
        dm._memory.record_turn.assert_called_once_with("I wait.", "Nothing happens.", 1, None)


# ─────────────────────────────────────────────────────────────────────────────
# TestSceneControl (Ticket #3)
# ─────────────────────────────────────────────────────────────────────────────


class TestSceneControl:
    def _make_dm(self, progress: int = 0) -> DungeonMaster:
        llm = MagicMock()
        llm.complete = MagicMock(return_value="ok")
        memory = _make_memory(progress=progress)

        def _adv(to_section: int) -> None:
            if to_section > memory.campaign_progress:
                memory.campaign_progress = to_section

        memory.advance_progress = MagicMock(side_effect=_adv)
        return DungeonMaster(llm, _make_campaign(), _make_rules(), memory)

    def test_get_scene_info_hides_locked_future_scene_titles(self):
        dm = self._make_dm(progress=0)
        info = dm.get_scene_info()
        assert info["index"] == 0
        assert info["number"] == 1
        assert info["total"] == 3
        assert "Village Gate" in info["title"]
        unlocked_titles = [s["title"] for s in info["unlocked_scenes"]]
        assert len(unlocked_titles) == 1
        assert all("Forest Path" not in t and "Dungeon" not in t for t in unlocked_titles)

    def test_advance_scene_next(self):
        dm = self._make_dm(progress=0)
        info = dm.advance_scene("next")
        assert info["advanced"] is True
        assert info["number"] == 2
        assert "Forest Path" in info["title"]
        assert "Dungeon" not in str(info["unlocked_scenes"])

    def test_advance_scene_by_number(self):
        dm = self._make_dm(progress=0)
        info = dm.advance_scene("3")
        assert info["advanced"] is True
        assert info["number"] == 3
        assert "Dungeon" in info["title"]

    def test_advance_scene_at_end(self):
        dm = self._make_dm(progress=2)
        info = dm.advance_scene("next")
        assert info["advanced"] is False
        assert info["at_end"] is True
        assert info["number"] == 3

    def test_advance_scene_rejects_backwards_and_out_of_range(self):
        dm = self._make_dm(progress=1)
        with pytest.raises(ValueError):
            dm.advance_scene("1")
        with pytest.raises(ValueError):
            dm.advance_scene("99")
        with pytest.raises(ValueError):
            dm.advance_scene("invalid")


# ─────────────────────────────────────────────────────────────────────────────
# TestStickyCombat (Ticket #5)
# ─────────────────────────────────────────────────────────────────────────────


class TestStickyCombat:
    def test_combat_remains_sticky_on_neutral_player_input(self):
        from src.dm.context_builder import detect_narrative_state

        assert (
            detect_narrative_state(
                "I drink a healing potion and duck behind a pillar.",
                current_state=NarrativeState.COMBAT,
            )
            == NarrativeState.COMBAT
        )
        assert (
            detect_narrative_state(
                "I cast sleep on the goblins.",
                current_state=NarrativeState.COMBAT,
            )
            == NarrativeState.COMBAT
        )

    def test_combat_exits_on_end_phrase_or_rest(self):
        from src.dm.context_builder import detect_narrative_state

        assert (
            detect_narrative_state(
                "The battle is over; I inspect the chest.",
                current_state=NarrativeState.COMBAT,
            )
            == NarrativeState.EXPLORATION
        )
        assert (
            detect_narrative_state(
                "Combat ends and I persuade the bandit leader to surrender.",
                current_state=NarrativeState.COMBAT,
            )
            == NarrativeState.SOCIAL
        )
        assert (
            detect_narrative_state(
                "We make camp and take a long rest.",
                current_state=NarrativeState.COMBAT,
            )
            == NarrativeState.REST
        )

    def test_dm_response_transition_enters_and_exits_combat_without_clobbering(self):
        from src.dm.context_builder import detect_dm_state_transition

        assert (
            detect_dm_state_transition(
                "An ambush! Roll initiative!",
                NarrativeState.EXPLORATION,
            )
            == NarrativeState.COMBAT
        )
        assert (
            detect_dm_state_transition(
                "The goblin raises its rusty shield and waits.",
                NarrativeState.COMBAT,
            )
            == NarrativeState.COMBAT
        )
        assert (
            detect_dm_state_transition(
                "All enemies are defeated and silence returns.",
                NarrativeState.COMBAT,
            )
            == NarrativeState.EXPLORATION
        )
        assert (
            detect_dm_state_transition(
                "The innkeeper smiles warmly.",
                NarrativeState.SOCIAL,
            )
            == NarrativeState.SOCIAL
        )

    async def test_dm_keeps_combat_rules_loaded_across_non_keyword_turns(self):
        llm = MagicMock()
        llm.complete = MagicMock(side_effect=[
            "The goblin snarls at you.",
            "You duck behind the cart and drink your potion.",
            "You stand up and inspect the room.",
        ])
        dm = DungeonMaster(llm, _make_campaign(), _make_rules(), _make_memory())

        # Turn 1 enters combat.
        await dm.respond("I attack the goblin!")
        assert dm.narrative_state == NarrativeState.COMBAT
        assert dm.in_combat is True

        # Turn 2 has no combat keywords — combat & condition rules must stay active.
        await dm.respond("I drink a healing potion and take cover.")
        assert dm.narrative_state == NarrativeState.COMBAT
        turn2_sys = llm.complete.call_args_list[1][0][0][0]["content"]
        assert "## Rules: COMBAT" in turn2_sys
        assert "## Rules: CONDITIONS" in turn2_sys

        # Manual exit via /combat end restores exploration.
        res = dm.set_combat_mode("end")
        assert res["in_combat"] is False
        assert dm.narrative_state == NarrativeState.EXPLORATION

        await dm.respond("I look around the quiet room.")
        turn3_sys = llm.complete.call_args_list[2][0][0][0]["content"]
        assert "## Rules: COMBAT" not in turn3_sys

    def test_set_combat_mode_variants_and_invalid(self):
        llm = MagicMock()
        llm.complete = MagicMock(return_value="ok")
        dm = DungeonMaster(llm, _make_campaign(), _make_rules(), _make_memory())

        assert dm.set_combat_mode("start") == {
            "state": "combat",
            "in_combat": True,
            "changed": True,
        }
        assert dm.set_combat_mode("start")["changed"] is False
        assert dm.set_combat_mode("toggle")["in_combat"] is False
        assert dm.set_combat_mode("")["in_combat"] is True
        assert dm.set_combat_mode("end")["in_combat"] is False

        with pytest.raises(ValueError, match="/combat"):
            dm.set_combat_mode("banana")


# ─────────────────────────────────────────────────────────────────────────────
# TestSplitPrerollSafe & TestStreamingTwoPhase (Ticket #6)
# ─────────────────────────────────────────────────────────────────────────────


class TestSplitPrerollSafe:
    def test_no_tag_yields_all(self):
        assert DungeonMaster._split_preroll_safe("Hello world.") == ("Hello world.", "", False)

    def test_ordinary_brackets_not_held_back(self):
        assert DungeonMaster._split_preroll_safe("You find [a key] on the table.") == (
            "You find [a key] on the table.",
            "",
            False,
        )

    def test_partial_roll_prefixes_buffered(self):
        for prefix in ("[", "[R", "[RO", "[ROL", "[ROLL", "[r", "[ro", "[rol", "[roll"):
            safe, rem, saw = DungeonMaster._split_preroll_safe(f"Before {prefix}")
            assert safe == "Before "
            assert rem == prefix
            assert saw is False

    def test_roll_tag_detected_case_insensitively(self):
        safe, rem, saw = DungeonMaster._split_preroll_safe("Swing! [roll: attack 1d20+5]")
        assert safe == "Swing! "
        assert rem == "[roll: attack 1d20+5]"
        assert saw is True

    def test_text_after_roll_tag_stays_buffered(self):
        safe, rem, saw = DungeonMaster._split_preroll_safe("A [ROLL: a 1d20] and [ROLL: b 1d6]")
        assert safe == "A "
        assert rem == "[ROLL: a 1d20] and [ROLL: b 1d6]"
        assert saw is True


class TestStreamingTwoPhase:
    def _make_dm(self, pass1_chunks: list[str], pass2_chunks: list[str] | None = None):
        llm = MagicMock()
        call_idx = 0

        def _stream(_messages, **_kwargs):
            nonlocal call_idx
            call_idx += 1
            chunks = pass1_chunks if call_idx == 1 else (pass2_chunks or [])
            return iter(chunks)

        llm.stream = MagicMock(side_effect=_stream)
        llm.complete = MagicMock(return_value="".join(pass1_chunks))
        llm.context_window = 4096
        return DungeonMaster(llm, _make_party_campaign(), _make_rules(), _make_memory())

    async def test_no_roll_turn_streams_and_commits(self):
        dm = self._make_dm(["The ", "lantern ", "flickers."])
        emitted = [c async for c in dm.stream_first_pass("I look around.")]
        assert emitted == ["The ", "lantern ", "flickers."]
        assert "".join(emitted) == "The lantern flickers."
        assert dm.pending_roll_requests == []
        assert dm.last_stream_interrupted is False
        dm._memory.record_turn.assert_called_once_with(
            "I look around.", "The lantern flickers.", 1, None
        )

    async def test_roll_turn_buffers_split_tag_and_streams_second_pass_digital_and_physical(self):
        from src.dice.die import Die, RollResult

        dm = self._make_dm(
            ["You lunge ", "forward. [R", "OLL: attack 1d20+5] ignored outcome"],
            ["Your blade ", "strikes true!"],
        )
        p1 = [c async for c in dm.stream_first_pass("I attack!", speaker="Mira")]
        assert "".join(p1) == "You lunge forward. "
        assert len(dm.pending_roll_requests) == 1
        assert dm.pending_roll_requests[0].label == "attack"
        dm._memory.record_turn.assert_not_called()

        # Digital roll result
        digital = RollResult(die=Die.D20, rolls=[15], modifier=5, total=20, label="attack")
        p2 = [c async for c in dm.stream_with_rolls("I attack!", [digital])]
        assert "".join(p2) == "Your blade strikes true!"
        assert dm.pending_roll_requests == []

        # Speaker attribution preserved in both LLM passes and memory.
        p1_user = dm._llm.stream.call_args_list[0][0][0][-1]["content"]
        p2_msgs = dm._llm.stream.call_args_list[1][0][0]
        assert p1_user == "[Mira] I attack!"
        assert p2_msgs[1]["content"] == "[Mira] I attack!"
        assert "[Awaiting roll: attack]" in p2_msgs[2]["content"]
        dm._memory.record_turn.assert_called_once()
        rec_args = dm._memory.record_turn.call_args[0]
        assert rec_args[0] == "I attack!"
        assert "Your blade strikes true!" in rec_args[1]
        assert "[Rolls this turn: Attack 20]" in rec_args[1]
        assert rec_args[3] == "Mira"

        # Physical roll result (rolls=[])
        dm2 = self._make_dm(["Check! [ROLL: stealth 1d20+2]"], ["You vanish."])
        _ = [c async for c in dm2.stream_first_pass("I hide.", speaker="Aldric")]
        phys = RollResult(die=Die.D20, rolls=[], modifier=2, total=17, label="stealth")
        p2_phys = [c async for c in dm2.stream_with_rolls("I hide.", [phys])]
        assert "".join(p2_phys) == "You vanish."
        assert "[Rolls this turn: Stealth 17]" in dm2._memory.record_turn.call_args[0][1]

    async def test_phase1_interrupt_records_only_emitted_text_not_partial_tag(self):
        import threading

        cancel_event = threading.Event()
        dm = self._make_dm([])

        def _chunks(_messages, **_kwargs):
            yield "Shadows "
            yield "creep [RO"
            cancel_event.set()
            yield "LL: stealth 1d20]"

        dm._llm.stream = MagicMock(side_effect=_chunks)
        emitted = [c async for c in dm.stream_first_pass("I peek.", cancel_event=cancel_event)]

        assert "".join(emitted) == "Shadows creep "
        assert dm.last_stream_interrupted is True
        assert dm.pending_roll_requests == []
        dm._memory.record_turn.assert_called_once_with(
            "I peek.", "Shadows creep ", 1, None
        )

    async def test_phase2_interrupt_records_only_emitted_outcome_text(self):
        import threading

        from src.dice.die import Die, RollResult

        cancel_event = threading.Event()
        dm = self._make_dm(["Roll! [ROLL: attack 1d20+3]"], [])

        call_idx = 0

        def _stream(_messages, **_kwargs):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                yield "Roll! [ROLL: attack 1d20+3]"
            else:
                yield "You swing "
                cancel_event.set()
                yield "and finish the goblin!"

        dm._llm.stream = MagicMock(side_effect=_stream)
        _ = [c async for c in dm.stream_first_pass("I attack!")]
        res = RollResult(die=Die.D20, rolls=[12], modifier=3, total=15, label="attack")
        p2 = [c async for c in dm.stream_with_rolls("I attack!", [res], cancel_event=cancel_event)]

        assert "".join(p2) == "You swing "
        assert dm.last_stream_interrupted is True
        recorded = dm._memory.record_turn.call_args[0][1]
        assert recorded.startswith("You swing ")
        assert "finish the goblin" not in recorded
        assert "[Rolls this turn: Attack 15]" in recorded

    async def test_legacy_respond_stream_attributes_speaker_and_excludes_unemitted_buffer(self):
        import threading

        cancel_event = threading.Event()
        dm = self._make_dm([])

        def _chunks(_messages, **_kwargs):
            yield "Start [ROLL: att"
            cancel_event.set()
            yield "ack 1d20]"

        dm._llm.stream = MagicMock(side_effect=_chunks)
        emitted = [
            c async for c in dm.respond_stream("go", cancel_event=cancel_event, speaker="Mira")
        ]
        assert any("interrupted" in c for c in emitted)
        assert dm._llm.stream.call_args[0][0][-1]["content"] == "[Mira] go"
        recorded = dm._memory.record_turn.call_args[0][1]
        assert recorded == "Start "
        assert "[ROLL:" not in recorded

    async def test_slow_blocking_stream_does_not_block_event_loop_and_cancels_promptly(self):
        import asyncio
        import threading
        import time

        cancel_event = threading.Event()
        first_chunk_seen = asyncio.Event()
        ticks = 0
        stop_ticker = asyncio.Event()

        def _slow_stream(_messages, **_kwargs):
            yield "Opening "
            # Simulate a 3-second blocking token gap in local inference.
            time.sleep(3.0)
            yield "late token"

        dm = self._make_dm([])
        dm._llm.stream = MagicMock(side_effect=_slow_stream)

        async def _ticker():
            nonlocal ticks
            while not stop_ticker.is_set():
                ticks += 1
                await asyncio.sleep(0.02)

        async def _consume():
            out = []
            async for chunk in dm.stream_first_pass("wait", cancel_event=cancel_event):
                out.append(chunk)
                first_chunk_seen.set()
            return out

        ticker_task = asyncio.create_task(_ticker())
        consume_task = asyncio.create_task(_consume())

        await asyncio.wait_for(first_chunk_seen.wait(), timeout=1.0)
        ticks_before = ticks
        await asyncio.sleep(0.1)
        assert ticks > ticks_before, "event loop was blocked during LLM stream gap"

        start_cancel = time.monotonic()
        cancel_event.set()
        emitted = await asyncio.wait_for(consume_task, timeout=1.0)
        elapsed = time.monotonic() - start_cancel
        stop_ticker.set()
        await ticker_task

        assert elapsed < 0.5
        assert "".join(emitted) == "Opening "
        assert dm.last_stream_interrupted is True
        dm._memory.record_turn.assert_called_once_with("wait", "Opening ", 1, None)

    async def test_cancel_pending_rolls_commits_emitted_preroll_and_clears_state(self):
        dm = self._make_dm(["Raise your shield! [ROLL: save 1d20+2] ignored"])
        emitted = [c async for c in dm.stream_first_pass("I brace.", speaker="Aldric")]
        assert "".join(emitted) == "Raise your shield! "
        assert len(dm.pending_roll_requests) == 1

        await dm.cancel_pending_rolls()

        assert dm.pending_roll_requests == []
        assert dm.last_stream_interrupted is True
        dm._memory.record_turn.assert_called_once_with(
            "I brace.", "Raise your shield! ", 1, "Aldric"
        )


# ─────────────────────────────────────────────────────────────────────────────
# TestSessionResumeAndReset (Ticket #9)
# ─────────────────────────────────────────────────────────────────────────────


class TestSessionResumeAndReset:
    def _make_dm(
        self,
        *,
        session_msgs: list[dict] | None = None,
        turn_count: int = 0,
        llm_reply: str = "Previously on your adventure, you met Bram at the Silver Sorn.",
    ) -> DungeonMaster:
        llm = MagicMock()
        llm.complete = MagicMock(return_value=llm_reply)
        llm.context_window = 4096
        memory = _make_memory(progress=0)
        memory.session_messages = MagicMock(return_value=list(session_msgs or []))
        memory.turn_count = turn_count
        memory.memo_store = None
        memory.full_reset = AsyncMock()
        return DungeonMaster(llm, _make_campaign(), _make_rules(), memory)

    async def test_fresh_campaign_delivers_opening_and_records_turn(self):
        dm = self._make_dm(session_msgs=[], llm_reply="Welcome to Millhaven!")
        assert dm.has_saved_session is False
        out = await dm.start_campaign()
        assert out == "Welcome to Millhaven!"
        assert dm.is_resumed is False
        dm._memory.record_turn.assert_called_once()
        assert dm._turn == 1

    async def test_saved_session_resumes_with_recap_without_recording_turn(self):
        history = [
            {"role": "user", "content": "I talk to Bram Kettler."},
            {"role": "assistant", "content": "Bram offers 50 gold for Mira's journals."},
        ]
        dm = self._make_dm(
            session_msgs=history,
            turn_count=4,
            llm_reply="You spoke with Bram Kettler about the flooded mill vault.",
        )
        assert dm.has_saved_session is True
        assert dm._turn == 4

        recap = await dm.start_campaign()
        assert dm.is_resumed is True
        assert recap.lower().lstrip("*# ").startswith("previously on")
        assert "Bram Kettler" in recap
        dm._memory.record_turn.assert_not_called()
        assert dm._turn == 4
        # Ensure we didn't send the Scene 1 opening instruction
        prompt_msgs = dm._llm.complete.call_args[0][0]
        assert "begin the adventure" not in prompt_msgs[-1]["content"].lower()

    async def test_resume_falls_back_deterministically_on_llm_error(self):
        history = [
            {"role": "user", "content": "I inspect the silk door."},
            {"role": "assistant", "content": "A spider silk thread gleams faintly."},
        ]
        dm = self._make_dm(session_msgs=history, turn_count=2)
        dm._llm.complete = MagicMock(side_effect=RuntimeError("LLM offline"))

        recap = await dm.start_campaign()
        assert dm.is_resumed is True
        assert "Previously on" in recap
        assert "silk door" in recap
        dm._memory.record_turn.assert_not_called()

    async def test_turn_number_continues_from_persisted_turn_count(self):
        dm = self._make_dm(
            session_msgs=[{"role": "assistant", "content": "Earlier."}],
            turn_count=6,
            llm_reply="You push open the heavy door.",
        )
        await dm.respond("I open the door.")
        assert dm._turn == 7
        dm._memory.record_turn.assert_called_once_with(
            "I open the door.", "You push open the heavy door.", 7, None
        )

    async def test_full_reset_resets_dm_state_and_character_overlay(self):
        dm = self._make_dm(
            session_msgs=[{"role": "user", "content": "Hi"}],
            turn_count=5,
        )
        dm._state = NarrativeState.COMBAT
        dm._resumed = True
        dm.update_hp("-5")
        await dm.full_reset()

        dm._memory.full_reset.assert_awaited_once()
        assert dm._turn == 0
        assert dm.narrative_state == NarrativeState.EXPLORATION
        assert dm.is_resumed is False
        assert dm.last_roll_results == []


# ─────────────────────────────────────────────────────────────────────────────
# TestRetryAndUndo (Ticket #12)
# ─────────────────────────────────────────────────────────────────────────────


class TestRetryAndUndo:
    def _make_dm(self, *, undo_return=None, llm_replies=None) -> DungeonMaster:
        llm = MagicMock()
        replies = list(llm_replies or ["Fresh narration."])
        idx = 0

        def _complete(_messages, **_kwargs):
            nonlocal idx
            val = replies[min(idx, len(replies) - 1)]
            idx += 1
            return val

        llm.complete = MagicMock(side_effect=_complete)
        llm.context_window = 4096
        memory = _make_memory(progress=0)
        memory.undo_last_turn = AsyncMock(return_value=undo_return)
        memory.turn_count = 2 if undo_return else 0
        return DungeonMaster(llm, _make_party_campaign(), _make_rules(), memory)

    async def test_undo_returns_none_when_no_prior_turn(self):
        dm = self._make_dm(undo_return=None)
        assert await dm.undo_last_turn() is None
        assert await dm.retry_last_turn() is None

    async def test_undo_decrements_turn_and_unwraps_speaker_prefix(self):
        dm = self._make_dm(
            undo_return={
                "player_input": "[Mira] I examine the lock.",
                "speaker": None,
                "dm_response": "Old reply.",
                "turn": None,
                "ingestion_cancelled": False,
            }
        )
        undone = await dm.undo_last_turn()
        assert undone is not None
        assert undone["speaker"] == "Mira"
        assert undone["player_input"] == "I examine the lock."

    async def test_retry_replays_player_input_and_speaker(self):
        dm = self._make_dm(
            undo_return={
                "player_input": "I search the altar.",
                "speaker": "Mira",
                "dm_response": "Hallucinated reply.",
                "turn": 2,
                "ingestion_cancelled": True,
            },
            llm_replies=["You notice a hidden latch beneath the cloth."],
        )
        result = await dm.retry_last_turn()
        assert result is not None
        assert result["response"] == "You notice a hidden latch beneath the cloth."
        assert result["ingestion_cancelled"] is True
        user_msg = dm._llm.complete.call_args[0][0][-1]["content"]
        assert user_msg == "[Mira] I search the altar."
        dm._memory.record_turn.assert_called_once_with(
            "I search the altar.",
            "You notice a hidden latch beneath the cloth.",
            2,
            "Mira",
        )


