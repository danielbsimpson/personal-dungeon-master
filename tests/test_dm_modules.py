"""Unit tests for modularized Dungeon Master collaborators."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.campaign.parser import AbilityScores, Character, Creature, ParsedCampaign
from src.config import Settings
from src.dice.die import Die, RollRequest, RollResult
from src.dm.personality import get_personality
from src.dm.turn_flow import (
    DeferredTurnCommit,
    PendingRollTurn,
    PendingTurnState,
    TwoPhaseTurnFlow,
    build_second_pass_messages,
    split_preroll_safe,
)
from src.dm.turn_pipeline import (
    PreparedTurn,
    TurnCommitResult,
    TurnPipeline,
    attribute_input,
    estimate_tokens,
)
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState


def _make_character(name: str = "Aldric", char_class: str = "Fighter") -> Character:
    return Character(
        name=name,
        character_class=char_class,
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
        characters=[_make_character("Aldric"), _make_character("Mira", "Wizard")],
        creatures=[
            Creature(
                name="Goblin",
                creature_type="Humanoid",
                flavor_text="Small and cunning.",
                raw_markdown="",
            ),
        ],
        scenes=[
            "## Scene One: The Village Gate\nYou arrive at the village gate.",
            "## Scene Two: The Forest Path\nA goblin steps out of the shadows.",
        ],
        scene_titles=["Scene One: The Village Gate", "Scene Two: The Forest Path"],
        raw_book="## Scene One: The Village Gate\n...\n## Scene Two: The Forest Path\n...",
    )


def _make_rules() -> RulesReference:
    return RulesReference(
        edition="5e",
        sections={
            "core": "## Core Rules\nAbility checks: d20 + modifier.",
            "combat": "## Combat\nInitiative: d20 + DEX.",
            "conditions": "## Conditions\nBlinded.",
        },
    )


def _make_memory(progress: int = 0, session_msgs: list[dict] | None = None) -> MagicMock:
    memory = MagicMock()
    memory.campaign_progress = progress
    memory.get_context = AsyncMock(return_value="")
    memory.record_turn = AsyncMock()
    memory.flush_pending = AsyncMock()
    memory.schedule_raptor_rebuild = MagicMock()
    memory.advance_progress = MagicMock()
    memory.session_messages = MagicMock(return_value=list(session_msgs or []))
    return memory


class TestTurnPipelineHelpers:
    def test_attribute_input_with_and_without_speaker(self) -> None:
        assert attribute_input("I look around.", None) == "I look around."
        assert attribute_input("I look around.", "") == "I look around."
        assert attribute_input("I cast light.", "Mira") == "[Mira] I cast light."

    def test_estimate_tokens_floors_at_one(self) -> None:
        assert estimate_tokens("") == 1
        assert estimate_tokens("hi") == 1
        assert estimate_tokens("abcd" * 5) == 5


class TestTurnPipeline:
    def _make_pipeline(
        self,
        *,
        context_window: object = 4_096,
        progress: int = 0,
        session_msgs: list[dict] | None = None,
        settings: Settings | None = None,
    ) -> tuple[TurnPipeline, MagicMock, MagicMock]:
        llm = MagicMock()
        llm.context_window = context_window
        llm.complete = MagicMock(return_value="ok")
        memory = _make_memory(progress=progress, session_msgs=session_msgs)
        cfg = settings or Settings(max_tokens=1_024, raptor_enabled=True, raptor_rebuild_every=2)
        pipeline = TurnPipeline(
            llm=llm,
            campaign=_make_campaign(),
            rules=_make_rules(),
            memory=memory,
            settings=cfg,
        )
        return pipeline, llm, memory

    def test_context_window_and_system_prompt_budget(self) -> None:
        pipeline, _llm, _mem = self._make_pipeline(
            context_window="not-a-number",
            settings=Settings(max_tokens=1_024),
        )
        assert pipeline.context_window() == 4_096
        assert pipeline.system_prompt_budget() == 4_096 - 1_024 - 256

        tight, _llm2, _mem2 = self._make_pipeline(
            context_window=1_200,
            settings=Settings(max_tokens=1_024),
        )
        assert tight.system_prompt_budget() == 1_000

    def test_trim_session_to_budget_drops_oldest_pairs(self) -> None:
        pipeline, _llm, _mem = self._make_pipeline(
            context_window=2_400,
            settings=Settings(max_tokens=1_024),
        )
        # budget = 2400 - 1024 - 256 = 1120 tokens
        big = "x" * 2_400  # 600 tokens each (pair = 1200+ > 1120)
        msgs = [
            {"role": "user", "content": f"old-u {big}"},
            {"role": "assistant", "content": f"old-a {big}"},
            {"role": "user", "content": "recent-u"},
            {"role": "assistant", "content": "recent-a"},
        ]
        trimmed = pipeline.trim_session_to_budget(msgs, "sys", "now")
        assert trimmed == [
            {"role": "user", "content": "recent-u"},
            {"role": "assistant", "content": "recent-a"},
        ]

    async def test_prepare_turn_flushes_detects_state_builds_prompt_and_trims(self) -> None:
        prior = [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "Welcome."},
        ]
        pipeline, _llm, memory = self._make_pipeline(session_msgs=prior)
        personality = get_personality("The Tactician")
        prepared = await pipeline.prepare_turn(
            "I attack the goblin!",
            current_state=NarrativeState.EXPLORATION,
            personality=personality,
            character_states={},
            speaker="Mira",
        )

        assert isinstance(prepared, PreparedTurn)
        memory.flush_pending.assert_awaited_once()
        assert prepared.narrative_state == NarrativeState.COMBAT
        assert prepared.player_input == "I attack the goblin!"
        assert prepared.speaker == "Mira"
        assert "The Tactician" in prepared.system_prompt
        assert prepared.session_messages == tuple(prior)
        assert prepared.messages[0] == {"role": "system", "content": prepared.system_prompt}
        assert prepared.messages[1:3] == prior
        assert prepared.messages[-1] == {"role": "user", "content": "[Mira] I attack the goblin!"}

    async def test_prepare_turn_preserves_sticky_combat(self) -> None:
        pipeline, _llm, _memory = self._make_pipeline()
        prepared = await pipeline.prepare_turn(
            "I drink a potion.",
            current_state=NarrativeState.COMBAT,
            personality=get_personality("The Sage"),
            character_states={},
        )
        assert prepared.narrative_state == NarrativeState.COMBAT

    async def test_commit_turn_records_roll_footer_advances_progress_and_schedules_raptor(
        self,
    ) -> None:
        pipeline, _llm, memory = self._make_pipeline(
            progress=0,
            settings=Settings(raptor_enabled=True, raptor_rebuild_every=2),
        )
        roll_res = RollResult(die=Die.D20, rolls=[15], modifier=3, total=18, label="stealth")
        result = await pipeline.commit_turn(
            "I sneak forward.",
            "You step onto Scene Two: The Forest Path. All enemies are defeated.",
            current_turn=1,
            current_state=NarrativeState.COMBAT,
            speaker="Aldric",
            roll_results=[roll_res],
        )

        assert isinstance(result, TurnCommitResult)
        assert result.turn == 2
        assert result.narrative_state == NarrativeState.EXPLORATION
        assert result.roll_results == [roll_res]
        rec_args = memory.record_turn.call_args[0]
        assert rec_args[0] == "I sneak forward."
        assert "[Rolls this turn: Stealth 18]" in rec_args[1]
        assert rec_args[2] == 2
        assert rec_args[3] == "Aldric"
        memory.advance_progress.assert_called_once_with(1)
        memory.schedule_raptor_rebuild.assert_called_once()

    async def test_commit_turn_respects_progress_and_raptor_flags(self) -> None:
        pipeline, _llm, memory = self._make_pipeline(
            progress=0,
            settings=Settings(raptor_enabled=True, raptor_rebuild_every=1),
        )
        result = await pipeline.commit_turn(
            "(campaign start)",
            "Opening mentions Scene Two: The Forest Path.",
            current_turn=0,
            current_state=NarrativeState.EXPLORATION,
            advance_progress=False,
            schedule_raptor=False,
        )
        assert result.turn == 1
        memory.advance_progress.assert_not_called()
        memory.schedule_raptor_rebuild.assert_not_called()

    async def test_commit_turn_propagates_record_turn_failure_without_side_effects(self) -> None:
        pipeline, _llm, memory = self._make_pipeline(
            progress=0,
            settings=Settings(raptor_enabled=True, raptor_rebuild_every=1),
        )
        memory.record_turn = AsyncMock(side_effect=OSError("disk full"))
        with pytest.raises(OSError, match="disk full"):
            await pipeline.commit_turn(
                "I step forward.",
                "Scene Two: The Forest Path appears.",
                current_turn=0,
                current_state=NarrativeState.EXPLORATION,
            )
        memory.advance_progress.assert_not_called()
        memory.schedule_raptor_rebuild.assert_not_called()

    async def test_build_prompt_delegates_to_build_system_prompt(self) -> None:
        pipeline, _llm, _memory = self._make_pipeline()
        with patch(
            "src.dm.turn_pipeline.build_system_prompt",
            new_callable=AsyncMock,
            return_value="built-prompt",
        ) as mock_build:
            prompt = await pipeline.build_prompt(
                state=NarrativeState.SOCIAL,
                current_text="hello",
                personality=get_personality("The Bard"),
                character_states={},
            )
        assert prompt == "built-prompt"
        assert mock_build.await_count == 1


# ─────────────────────────────────────────────────────────────────────────────
# Slice 2 — PendingTurnState & TwoPhaseTurnFlow
# ─────────────────────────────────────────────────────────────────────────────


def _make_pending_roll_turn(
    player_input: str = "I attack!",
    speaker: str | None = "Mira",
    roll_requests: tuple[RollRequest, ...] | None = None,
) -> PendingRollTurn:
    reqs = (
        roll_requests
        if roll_requests is not None
        else (RollRequest(label="attack", die=Die.D20, count=1, modifier=5),)
    )
    return PendingRollTurn(
        player_input=player_input,
        first_response="Swing! [ROLL: attack 1d20+5]",
        emitted_text="Swing! ",
        system_prompt="SYS",
        session_messages=({"role": "user", "content": "prev"},),
        speaker=speaker,
        roll_requests=reqs,
    )


class TestPendingTurnState:
    def test_initial_state_is_empty(self) -> None:
        state = PendingTurnState()
        assert state.is_empty is True
        assert state.has_pending_roll is False
        assert state.has_deferred_commit is False
        assert state.pending_roll is None
        assert state.deferred_commit is None
        assert state.roll_requests == []

    def test_setters_enforce_mutual_exclusion_and_copy_roll_requests(self) -> None:
        state = PendingTurnState()
        pending = _make_pending_roll_turn()
        state.set_pending_roll(pending)
        assert state.has_pending_roll is True
        assert state.has_deferred_commit is False
        assert state.is_empty is False
        reqs = state.roll_requests
        assert len(reqs) == 1
        reqs.clear()
        assert len(state.roll_requests) == 1

        deferred = DeferredTurnCommit(player_input="I wait.", emitted_text="Quiet.")
        state.set_deferred_commit(deferred)
        assert state.has_deferred_commit is True
        assert state.has_pending_roll is False
        assert state.pending_roll is None
        assert state.roll_requests == []

        state.set_pending_roll(pending)
        assert state.has_pending_roll is True
        assert state.has_deferred_commit is False
        assert state.deferred_commit is None

    def test_take_and_clear_reset_atomically(self) -> None:
        state = PendingTurnState()
        pending = _make_pending_roll_turn()
        state.set_pending_roll(pending)
        taken = state.take_pending_roll()
        assert taken == pending
        assert state.is_empty is True
        assert state.take_pending_roll() is None

        deferred = DeferredTurnCommit(player_input="I wait.", emitted_text="Quiet.")
        state.set_deferred_commit(deferred)
        taken_def = state.take_deferred_commit()
        assert taken_def == deferred
        assert state.is_empty is True
        assert state.take_deferred_commit() is None

        state.set_pending_roll(pending)
        state.clear()
        assert state.is_empty is True


class TestTurnFlowHelpers:
    def test_split_preroll_safe_cases(self) -> None:
        assert split_preroll_safe("Hello world.") == ("Hello world.", "", False)
        assert split_preroll_safe("You find [a key].") == ("You find [a key].", "", False)
        for prefix in ("[", "[R", "[RO", "[ROL", "[ROLL", "[r", "[ro", "[rol", "[roll"):
            assert split_preroll_safe(f"Before {prefix}") == ("Before ", prefix, False)
        assert split_preroll_safe("Swing! [roll: attack 1d20+5]") == (
            "Swing! ",
            "[roll: attack 1d20+5]",
            True,
        )
        assert split_preroll_safe("A [ROLL: a 1d20] and [ROLL: b 1d6]") == (
            "A ",
            "[ROLL: a 1d20] and [ROLL: b 1d6]",
            True,
        )

    def test_build_second_pass_messages_formats_digital_and_physical_rolls(self) -> None:
        rolls = [
            RollResult(die=Die.D20, rolls=[12], modifier=3, total=15, label="attack"),
            RollResult(die=Die.D20, rolls=[10], modifier=-2, total=8, label="stealth"),
            RollResult(die=Die.D6, rolls=[4], modifier=0, total=4, label="damage"),
            RollResult(die=Die.D20, rolls=[], modifier=2, total=17, label="insight"),
        ]
        msgs = build_second_pass_messages(
            "I act.",
            rolls,
            (
                "[ROLL: attack 1d20+3] [ROLL: stealth 1d20-2] "
                "[ROLL: damage 1d6] [ROLL: insight 1d20+2]"
            ),
            "SYS",
            [{"role": "assistant", "content": "Before."}],
            speaker="Aldric",
        )
        assert msgs[0] == {"role": "system", "content": "SYS"}
        assert msgs[1] == {"role": "assistant", "content": "Before."}
        assert msgs[2] == {"role": "user", "content": "[Aldric] I act."}
        assert "[ROLL:" not in msgs[3]["content"]
        assert "[Awaiting roll: attack]" in msgs[3]["content"]
        roll_msg = msgs[4]["content"]
        assert "Attack: rolled 12 + 3 = 15" in roll_msg
        assert "Stealth: rolled 10 - 2 = 8" in roll_msg
        assert "Damage: rolled 4 = 4" in roll_msg
        assert "Insight: total 17" in roll_msg


class TestTwoPhaseTurnFlow:
    def _make_flow(
        self,
        *,
        complete_replies: list[str] | None = None,
        stream_chunks: list[list[str]] | None = None,
    ) -> tuple[TwoPhaseTurnFlow, MagicMock, AsyncMock, AsyncMock]:
        llm = MagicMock()
        replies = list(complete_replies or ["Default reply."])
        c_idx = 0

        def _complete(_messages, **_kwargs):
            nonlocal c_idx
            val = replies[min(c_idx, len(replies) - 1)]
            c_idx += 1
            return val

        llm.complete = MagicMock(side_effect=_complete)

        chunks_list = list(stream_chunks or [])
        s_idx = 0

        def _stream(_messages, **_kwargs):
            nonlocal s_idx
            seq = chunks_list[s_idx] if s_idx < len(chunks_list) else []
            s_idx += 1
            return seq() if callable(seq) else iter(seq)

        llm.stream = MagicMock(side_effect=_stream)

        async def _prepare(player_input: str, speaker: str | None = None) -> PreparedTurn:
            return PreparedTurn(
                player_input=player_input,
                speaker=speaker,
                system_prompt="SYS",
                session_messages=({"role": "assistant", "content": "Prior."},),
                messages=[
                    {"role": "system", "content": "SYS"},
                    {"role": "assistant", "content": "Prior."},
                    {"role": "user", "content": attribute_input(player_input, speaker)},
                ],
                narrative_state=NarrativeState.EXPLORATION,
            )

        prepare_mock = AsyncMock(side_effect=_prepare)
        commit_mock = AsyncMock()
        flow = TwoPhaseTurnFlow(
            llm=llm,
            settings=Settings(dm_temperature=0.7, max_tokens=512),
            prepare_turn=prepare_mock,
            commit_turn=commit_mock,
        )
        return flow, llm, prepare_mock, commit_mock

    async def test_first_pass_caches_typed_pending_turn_and_finalize_clears(self) -> None:
        flow, _llm, _prep, commit = self._make_flow(complete_replies=["Quiet room."])
        flow.pending_state.set_deferred_commit(
            DeferredTurnCommit(player_input="stale", emitted_text="old")
        )

        text, reqs = await flow.first_pass("I wait.", speaker="Mira")
        assert text == "Quiet room."
        assert reqs == []
        assert flow.pending_turn is not None
        assert flow.pending_turn.player_input == "I wait."
        assert flow.pending_turn.speaker == "Mira"
        assert flow.deferred_commit is None

        await flow.finalize_no_roll_turn("I wait.", "Quiet room.", speaker="Mira")
        assert flow.pending_state.is_empty is True
        commit.assert_awaited_once_with(
            "I wait.", "Quiet room.", speaker="Mira", roll_results=[]
        )

    async def test_respond_no_rolls_and_with_auto_rolls(self) -> None:
        flow_plain, llm_plain, _p, commit_plain = self._make_flow(
            complete_replies=["Nothing stirs."]
        )
        assert await flow_plain.respond("I look.") == "Nothing stirs."
        assert llm_plain.complete.call_count == 1
        commit_plain.assert_awaited_once_with(
            "I look.", "Nothing stirs.", speaker=None, roll_results=[]
        )

        flow_roll, llm_roll, _p2, commit_roll = self._make_flow(
            complete_replies=[
                "Strike! [ROLL: attack 1d20+5]",
                "You hit cleanly!",
            ]
        )
        out = await flow_roll.respond("I swing!", speaker="Aldric")
        assert out == "You hit cleanly!"
        assert llm_roll.complete.call_count == 2
        assert commit_roll.await_args.kwargs["speaker"] == "Aldric"
        assert len(commit_roll.await_args.kwargs["roll_results"]) == 1
        assert flow_roll.pending_state.is_empty is True

    async def test_respond_with_rolls_preserves_cached_speaker(self) -> None:
        flow, llm, _p, commit = self._make_flow(
            complete_replies=["Roll! [ROLL: stealth 1d20+2]", "Hidden!"]
        )
        await flow.first_pass("I hide.", speaker="Mira")
        res = RollResult(die=Die.D20, rolls=[15], modifier=2, total=17, label="stealth")
        out = await flow.respond_with_rolls("I hide.", [res])
        assert out == "Hidden!"
        assert flow.pending_turn is None
        assert llm.complete.call_args_list[1][0][0][2]["content"] == "[Mira] I hide."
        commit.assert_awaited_once_with(
            "I hide.", "Hidden!", speaker="Mira", roll_results=[res]
        )

    async def test_stream_first_pass_no_roll_immediate_and_deferred(self) -> None:
        flow, _llm, _p, commit = self._make_flow(stream_chunks=[["The ", "door opens."]])
        emitted = [c async for c in flow.stream_first_pass("I open it.")]
        assert "".join(emitted) == "The door opens."
        assert flow.pending_state.is_empty is True
        commit.assert_awaited_once_with(
            "I open it.", "The door opens.", speaker=None, roll_results=[]
        )

        flow_def, _llm2, _p2, commit_def = self._make_flow(stream_chunks=[["Soft ", "wind."]])
        emitted_def = [
            c async for c in flow_def.stream_first_pass("I listen.", speaker="Mira", defer_commit=True)
        ]
        assert "".join(emitted_def) == "Soft wind."
        commit_def.assert_not_awaited()
        assert flow_def.deferred_commit == DeferredTurnCommit(
            player_input="I listen.",
            emitted_text="Soft wind.",
            speaker="Mira",
            roll_results=(),
        )
        await flow_def.commit_streamed_turn(delivered_text="Soft")
        assert flow_def.pending_state.is_empty is True
        commit_def.assert_awaited_once_with(
            "I listen.", "Soft", speaker="Mira", roll_results=[]
        )

    async def test_stream_first_pass_emits_unparseable_roll_tag_as_prose(self) -> None:
        flow, _llm, _p, commit = self._make_flow(
            stream_chunks=[["Look! [ROLL: weird 1d7] done."]]
        )
        emitted = [c async for c in flow.stream_first_pass("I inspect.")]
        assert "".join(emitted) == "Look! [ROLL: weird 1d7] done."
        assert flow.pending_roll_requests == []
        commit.assert_awaited_once()

    async def test_stream_first_pass_and_with_rolls_defer_and_cancel(self) -> None:
        import threading

        flow, _llm, _p, commit = self._make_flow(
            stream_chunks=[
                ["Raise your shield! [R", "OLL: save 1d20+2] ignored"],
                ["You block ", "the blow!"],
            ]
        )
        p1 = [c async for c in flow.stream_first_pass("I brace.", speaker="Aldric", defer_commit=True)]
        assert "".join(p1) == "Raise your shield! "
        assert len(flow.pending_roll_requests) == 1
        assert flow.pending_turn is not None
        assert flow.deferred_commit is None

        res = RollResult(die=Die.D20, rolls=[14], modifier=2, total=16, label="save")
        p2 = [
            c async for c in flow.stream_with_rolls("I brace.", [res], defer_commit=True)
        ]
        assert "".join(p2) == "You block the blow!"
        assert flow.pending_turn is None
        assert flow.deferred_commit == DeferredTurnCommit(
            player_input="I brace.",
            emitted_text="You block the blow!",
            speaker="Aldric",
            roll_results=(res,),
        )
        await flow.commit_streamed_turn(delivered_text="You block")
        assert flow.pending_state.is_empty is True
        commit.assert_awaited_once_with(
            "I brace.", "You block", speaker="Aldric", roll_results=[res]
        )

        # Cancel pending rolls with delivered_text
        flow2, _llm2, _p2, commit2 = self._make_flow(
            stream_chunks=[["Hold! [ROLL: save 1d20] tail"]]
        )
        _ = [c async for c in flow2.stream_first_pass("I wait.", speaker="Mira")]
        assert len(flow2.pending_roll_requests) == 1
        await flow2.cancel_pending_rolls(delivered_text="Ho")
        assert flow2.pending_state.is_empty is True
        assert flow2.last_stream_interrupted is True
        commit2.assert_awaited_once_with("I wait.", "Ho", speaker="Mira", roll_results=[])

        # Cancel when nothing pending is a clean no-op
        commit2.reset_mock()
        await flow2.cancel_pending_rolls()
        commit2.assert_not_awaited()

        # Mid-stream interrupt in stream_with_rolls
        ev = threading.Event()

        def _interrupt_chunks():
            yield "Part one "
            ev.set()
            yield "Part two"

        flow3, _llm3, _p3, commit3 = self._make_flow(
            stream_chunks=[["Check! [ROLL: stealth 1d20]"], _interrupt_chunks]
        )
        _ = [c async for c in flow3.stream_first_pass("I hide.")]
        r = RollResult(die=Die.D20, rolls=[11], modifier=0, total=11, label="stealth")
        out = [c async for c in flow3.stream_with_rolls("I hide.", [r], cancel_event=ev)]
        assert "".join(out) == "Part one "
        assert flow3.last_stream_interrupted is True
        commit3.assert_awaited_once_with("I hide.", "Part one ", speaker=None, roll_results=[r])

        # clear(reset_interrupted=True) resets flag and pending state atomically
        flow3.pending_state.set_deferred_commit(
            DeferredTurnCommit(player_input="x", emitted_text="y")
        )
        flow3.clear(reset_interrupted=True)
        assert flow3.pending_state.is_empty is True
        assert flow3.last_stream_interrupted is False

    async def test_first_pass_and_stream_first_pass_clear_stale_pending_on_error(
        self,
    ) -> None:
        flow, llm, prep, _commit = self._make_flow(complete_replies=["ok"])
        flow.pending_state.set_pending_roll(_make_pending_roll_turn())
        prep.side_effect = RuntimeError("prepare failed")
        with pytest.raises(RuntimeError, match="prepare failed"):
            await flow.first_pass("I try.")
        assert flow.pending_state.is_empty is True

        flow.pending_state.set_deferred_commit(
            DeferredTurnCommit(player_input="stale", emitted_text="old")
        )
        with pytest.raises(RuntimeError, match="prepare failed"):
            _ = [c async for c in flow.stream_first_pass("I try.")]
        assert flow.pending_state.is_empty is True

        # Also clear stale state when llm.complete fails after prepare_turn succeeds.
        flow2, llm2, _prep2, _commit2 = self._make_flow()
        flow2.pending_state.set_pending_roll(_make_pending_roll_turn())
        llm2.complete = MagicMock(side_effect=RuntimeError("llm offline"))
        with pytest.raises(RuntimeError, match="llm offline"):
            await flow2.first_pass("I act.")
        assert flow2.pending_state.is_empty is True

    async def test_pending_roll_turn_copies_session_message_dicts(self) -> None:
        flow, _llm, prep, _commit = self._make_flow(
            complete_replies=["Roll! [ROLL: perception 1d20]"]
        )
        source_msg = {"role": "assistant", "content": "Original."}

        async def _prep_with_msg(player_input: str, speaker: str | None = None) -> PreparedTurn:
            return PreparedTurn(
                player_input=player_input,
                speaker=speaker,
                system_prompt="SYS",
                session_messages=(source_msg,),
                messages=[{"role": "user", "content": player_input}],
                narrative_state=NarrativeState.EXPLORATION,
            )

        prep.side_effect = _prep_with_msg
        await flow.first_pass("I listen.")
        source_msg["content"] = "Mutated."
        assert flow.pending_turn is not None
        assert flow.pending_turn.session_messages[0]["content"] == "Original."


