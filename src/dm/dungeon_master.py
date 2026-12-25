"""
Dungeon Master agent — public facade orchestrating session lifecycle, party
and scene state, live character tracking, turn preparation/commit via
:class:`~src.dm.turn_pipeline.TurnPipeline`, and two-phase dice/streaming
flow via :class:`~src.dm.turn_flow.TwoPhaseTurnFlow`.

Usage
-----
    dm = DungeonMaster(
        llm=create_provider(settings),
        campaign=parse_campaign(campaign),
        rules=load_rules(settings),
        memory=memory_manager,   # after manager.load(campaign_name)
        settings=settings,
    )
    opening = await dm.start_campaign()
    # ...main loop...
    response = await dm.respond(player_input)
"""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from src.campaign.parser import Character, ParsedCampaign
from src.config import Settings
from src.config import settings as _default_settings
from src.dice.die import RollRequest, RollResult
from src.dm.memory.character_state import CharacterLiveState, CharacterStateStore
from src.dm.memory.manager import MemoryManager
from src.dm.memory.memo_rag import MemoRAGStore
from src.dm.personality import DEFAULT_PERSONALITY, DMPersonality
from src.dm.turn_flow import (
    DeferredTurnCommit,
    PendingRollTurn,
    TwoPhaseTurnFlow,
    split_preroll_safe,
)
from src.dm.turn_pipeline import PreparedTurn, TurnPipeline
from src.llm.base import LLMProvider
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState

log = logging.getLogger(__name__)


class DungeonMaster:
    """
    The LLM-powered Dungeon Master agent.

    Orchestrates context building, LLM inference, memory recording,
    spoiler-guard advancement, and two-phase dice rolling by delegating turn
    pipeline work to :class:`TurnPipeline` and streaming/roll state to
    :class:`TwoPhaseTurnFlow`.

    Parameters
    ----------
    llm:
        Initialised :class:`~src.llm.base.LLMProvider`.
    campaign:
        Fully parsed campaign data.
    rules:
        Loaded rules reference for the configured edition.
    memory:
        Initialised :class:`~src.dm.memory.manager.MemoryManager` —
        ``load()`` must be called before the first ``respond()`` call.
    settings:
        Application settings.  Defaults to the module-level singleton.
    personality:
        Active :class:`~src.dm.personality.DMPersonality`.  Defaults to
        :data:`~src.dm.personality.DEFAULT_PERSONALITY` (The Sage) when
        ``None`` is passed.
    """

    _split_preroll_safe = staticmethod(split_preroll_safe)

    def __init__(
        self,
        llm: LLMProvider,
        campaign: ParsedCampaign,
        rules: RulesReference,
        memory: MemoryManager,
        settings: Settings | None = None,
        personality: DMPersonality | None = None,
    ) -> None:
        self._llm = llm
        self._campaign = campaign
        self._rules = rules
        self._memory = memory
        self._settings = settings or _default_settings
        self._personality: DMPersonality = personality or DEFAULT_PERSONALITY
        raw_turn = getattr(memory, "turn_count", 0)
        self._turn: int = (
            raw_turn if isinstance(raw_turn, int) and not isinstance(raw_turn, bool) else 0
        )
        self._resumed: bool = False
        self._state: NarrativeState = NarrativeState.EXPLORATION
        self._last_roll_results: list[RollResult] = []
        self._active_character_index: int = 0
        raw_store = getattr(memory, "character_state", None)
        self._character_state: CharacterStateStore = (
            raw_store
            if isinstance(raw_store, CharacterStateStore)
            else CharacterStateStore(campaign_path=None)
        )
        chars = getattr(self._campaign, "characters", None)
        if isinstance(chars, list):
            self._character_state.sync_party(chars)

        self._pipeline = TurnPipeline(
            llm=self._llm,
            campaign=self._campaign,
            rules=self._rules,
            memory=self._memory,
            settings=self._settings,
        )
        self._turn_flow = TwoPhaseTurnFlow(
            llm=self._llm,
            settings=self._settings,
            prepare_turn=self._prepare_turn,
            commit_turn=self._commit_turn,
        )

    # ------------------------------------------------------------------
    # Shared turn pipeline coordinators
    # ------------------------------------------------------------------

    async def _prepare_turn(
        self, player_input: str, speaker: str | None = None
    ) -> PreparedTurn:
        """Prepare a turn via the shared pipeline and apply updated state."""
        prepared = await self._pipeline.prepare_turn(
            player_input,
            current_state=self._state,
            personality=self._personality,
            character_states=self.party_live_states(),
            speaker=speaker,
        )
        self._state = prepared.narrative_state
        return prepared

    async def _commit_turn(
        self,
        player_input: str,
        dm_response: str,
        *,
        speaker: str | None = None,
        roll_results: list[RollResult] | None = None,
        advance_progress: bool = True,
        schedule_raptor: bool = True,
    ) -> None:
        """Commit a turn via the shared pipeline and apply updated metadata."""
        result = await self._pipeline.commit_turn(
            player_input,
            dm_response,
            current_turn=self._turn,
            current_state=self._state,
            speaker=speaker,
            roll_results=roll_results,
            advance_progress=advance_progress,
            schedule_raptor=schedule_raptor,
        )
        self._last_roll_results = result.roll_results
        self._turn = result.turn
        self._state = result.narrative_state

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    @property
    def has_saved_session(self) -> bool:
        """True when saved conversation history exists to resume from."""
        msgs = self._memory.session_messages()
        return isinstance(msgs, list) and len(msgs) > 0

    @property
    def is_resumed(self) -> bool:
        """True if the most recent :meth:`start_campaign` resumed a saved session."""
        return self._resumed

    async def resume_campaign(self) -> str:
        """Return a concise ``Previously on…`` recap of the saved session.

        Does not append a turn to session history or re-run the Scene 1
        opening narration.
        """
        self._turn_flow.clear(reset_interrupted=True)
        msgs = self._memory.session_messages()
        recent = msgs[-6:] if isinstance(msgs, list) else []
        transcript_lines = []
        for msg in recent:
            role = "Player" if msg.get("role") == "user" else "DM"
            content = str(msg.get("content", "")).strip()
            if content:
                transcript_lines.append(f"{role}: {content}")

        scene_info = self.get_scene_info()
        scene_line = (
            f"Current scene: Scene {scene_info['number']} of {scene_info['total']} — {scene_info['title']}"
            if scene_info.get("total")
            else ""
        )

        clue_lines: list[str] = []
        memo_store = getattr(self._memory, "memo_store", None)
        if isinstance(memo_store, MemoRAGStore) and memo_store.clues:
            clue_lines = [c.text for c in memo_store.clues[-5:]]

        context_parts = [p for p in [scene_line] if p]
        if clue_lines:
            context_parts.append("Key clues:\n" + "\n".join(f"- {c}" for c in clue_lines))
        if transcript_lines:
            context_parts.append("Recent turns:\n" + "\n\n".join(transcript_lines))
        recap_context = "\n\n".join(context_parts)

        recap = ""
        try:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are the Dungeon Master welcoming a returning player back to an "
                        "ongoing tabletop RPG campaign. Write a concise 'Previously on…' recap "
                        "(3-5 sentences) summarizing where the adventure left off using only "
                        "the provided history and clues. Do NOT restart from the beginning, "
                        "invent new events, or reveal future scenes."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{recap_context}\n\n"
                        "Please give a brief 'Previously on…' recap and invite the player to continue."
                    ),
                },
            ]
            recap = (
                self._llm.complete(messages, temperature=self._settings.dm_temperature) or ""
            ).strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("Session resume recap LLM call failed (%s); using fallback.", exc)

        if not recap:
            fallback_parts = ["**Previously on…**"]
            if scene_line:
                fallback_parts.append(scene_line)
            if transcript_lines:
                fallback_parts.append(
                    "Where you left off:\n" + "\n\n".join(transcript_lines[-2:])
                )
            recap = "\n\n".join(fallback_parts)
        elif not recap.lstrip("*# ").lower().startswith("previously on"):
            recap = f"**Previously on…**\n\n{recap}"

        self._last_roll_results = []
        self._resumed = True
        return recap

    async def start_campaign(self) -> str:
        """Deliver the opening narration, or a recap when saved history exists."""
        if self.has_saved_session:
            return await self.resume_campaign()

        self._turn_flow.clear(reset_interrupted=True)
        self._resumed = False
        system_prompt = await self._pipeline.build_prompt(
            state=self._state,
            current_text="",
            personality=self._personality,
            character_states=self.party_live_states(),
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    "Please begin the adventure. Describe the opening scene "
                    "and set the stage for the player."
                ),
            },
        ]
        response = self._llm.complete(
            messages, temperature=self._settings.dm_temperature
        )
        await self._commit_turn(
            "(campaign start)",
            response,
            advance_progress=False,
            schedule_raptor=False,
        )
        return response

    async def full_reset(self) -> None:
        """Reset all persisted memory and live DM state back to Scene 1."""
        await self._memory.full_reset()
        self._turn = 0
        self._state = NarrativeState.EXPLORATION
        self._resumed = False
        self._last_roll_results = []
        self._turn_flow.clear(reset_interrupted=True)
        chars = getattr(self._campaign, "characters", None)
        if isinstance(chars, list):
            self._character_state.sync_party(chars)

    async def undo_last_turn(self) -> dict[str, Any] | None:
        """Undo the last completed player+DM exchange without polluting memory.

        Clears any pending roll/deferred state, removes the turn from the
        short-term session window, and asks memory to cancel any pending
        background Graphiti ingestion for that turn.
        """
        self._turn_flow.clear()
        self._last_roll_results = []

        undo_fn = getattr(self._memory, "undo_last_turn", None)
        if not callable(undo_fn):
            return None
        undone = await undo_fn()
        if undone is None:
            return None

        turn = undone.get("turn")
        if turn is not None and self._turn == turn:
            self._turn = max(0, self._turn - 1)

        if undone.get("speaker") is None:
            raw_input = str(undone.get("player_input", ""))
            chars = getattr(self._campaign, "characters", None)
            if raw_input.startswith("[") and "] " in raw_input and isinstance(chars, list):
                prefix, rest = raw_input[1:].split("] ", 1)
                if any(
                    isinstance(getattr(c, "name", None), str)
                    and c.name.lower() == prefix.strip().lower()
                    for c in chars
                ):
                    undone = {**undone, "speaker": prefix.strip(), "player_input": rest}
        return undone

    async def retry_last_turn(self) -> dict[str, Any] | None:
        """Undo the last turn and regenerate a fresh DM reply for the same input."""
        undone = await self.undo_last_turn()
        if undone is None:
            return None
        response = await self.respond(
            undone["player_input"], speaker=undone.get("speaker")
        )
        return {**undone, "response": response}

    async def end_session(self) -> None:
        """Flush pending ingestion, generate MemoRAG clues, and rebuild RAPTOR."""
        try:
            await self._pipeline.flush_memory()
            await self._memory.end_of_session(self._pipeline.make_llm_fn())
        except Exception as exc:  # noqa: BLE001
            log.warning("Session-end memory update failed: %s", exc)

    # ------------------------------------------------------------------
    # Turn orchestration (delegated to TwoPhaseTurnFlow)
    # ------------------------------------------------------------------

    async def respond(self, player_input: str, speaker: str | None = None) -> str:
        """Generate a DM response to *player_input*, auto-rolling any tags."""
        return await self._turn_flow.respond(player_input, speaker)

    async def first_pass(
        self, player_input: str, speaker: str | None = None
    ) -> tuple[str, list[RollRequest]]:
        """Execute phase 1 synchronously and detect any dice roll requests."""
        return await self._turn_flow.first_pass(player_input, speaker)

    async def finalize_no_roll_turn(
        self, player_input: str, first_response: str, speaker: str | None = None
    ) -> None:
        """Commit a turn that contained no dice rolls."""
        await self._turn_flow.finalize_no_roll_turn(
            player_input, first_response, speaker
        )

    async def respond_with_rolls(
        self,
        player_input: str,
        roll_results: list[RollResult],
        speaker: str | None = None,
    ) -> str:
        """Complete a two-phase turn by narrating the outcomes of the dice rolls."""
        return await self._turn_flow.respond_with_rolls(
            player_input, roll_results, speaker
        )

    async def cancel_pending_rolls(self, *, delivered_text: str | None = None) -> None:
        """Cancel a paused first-pass turn awaiting dice rolls."""
        await self._turn_flow.cancel_pending_rolls(delivered_text=delivered_text)

    async def commit_streamed_turn(self, *, delivered_text: str | None = None) -> None:
        """Commit a deferred streaming turn using *delivered_text* when provided."""
        await self._turn_flow.commit_streamed_turn(delivered_text=delivered_text)

    async def stream_first_pass(
        self,
        player_input: str,
        *,
        cancel_event: threading.Event | None = None,
        speaker: str | None = None,
        defer_commit: bool = False,
    ) -> AsyncIterator[str]:
        """Stream phase-1 narration, pausing before any ``[ROLL: ...]`` tag."""
        async for chunk in self._turn_flow.stream_first_pass(
            player_input,
            cancel_event=cancel_event,
            speaker=speaker,
            defer_commit=defer_commit,
        ):
            yield chunk

    async def stream_with_rolls(
        self,
        player_input: str,
        roll_results: list[RollResult],
        *,
        cancel_event: threading.Event | None = None,
        speaker: str | None = None,
        defer_commit: bool = False,
    ) -> AsyncIterator[str]:
        """Stream phase-2 outcome narration for the supplied *roll_results*."""
        async for chunk in self._turn_flow.stream_with_rolls(
            player_input,
            roll_results,
            cancel_event=cancel_event,
            speaker=speaker,
            defer_commit=defer_commit,
        ):
            yield chunk

    # ------------------------------------------------------------------
    # Scene progression
    # ------------------------------------------------------------------

    def get_scene_info(self) -> dict[str, Any]:
        """Return current scene status without revealing locked future scene titles."""
        titles = self._campaign.scene_titles
        total = len(titles)
        if total == 0:
            return {
                "index": 0,
                "number": 0,
                "total": 0,
                "title": "",
                "unlocked_scenes": [],
            }
        idx = min(max(self._memory.campaign_progress, 0), total - 1)
        return {
            "index": idx,
            "number": idx + 1,
            "total": total,
            "title": titles[idx],
            "unlocked_scenes": [
                {"number": i + 1, "title": t}
                for i, t in enumerate(titles)
                if i <= idx
            ],
        }

    def advance_scene(self, target: str | int | None = None) -> dict[str, Any]:
        """Advance the spoiler-guard scene pointer forward via ``/scene``."""
        info = self.get_scene_info()
        total = info["total"]
        current_idx = info["index"]

        if target is None or str(target).strip() == "":
            return {**info, "advanced": False}

        raw = str(target).strip().lower()
        if raw == "next":
            if current_idx + 1 >= total:
                return {**info, "advanced": False, "at_end": True}
            self._memory.advance_progress(current_idx + 1)
            return {**self.get_scene_info(), "advanced": True}

        if raw.isdigit():
            num = int(raw)
            if num < 1 or num > total:
                raise ValueError(
                    f"Scene number must be between 1 and {total}, got {num}."
                )
            target_idx = num - 1
            if target_idx < current_idx:
                raise ValueError(
                    f"Cannot move backwards from scene {current_idx + 1} to scene {num}."
                )
            if target_idx == current_idx:
                return {**info, "advanced": False}
            self._memory.advance_progress(target_idx)
            return {**self.get_scene_info(), "advanced": True}

        raise ValueError("Usage: /scene [next|<number>]")

    # ------------------------------------------------------------------
    # Public accessors & properties
    # ------------------------------------------------------------------

    @property
    def settings(self) -> Settings:
        """Active runtime settings for this Dungeon Master instance."""
        return self._settings

    @property
    def voice_sample_rate(self) -> int:
        """Configured microphone capture sample rate (Hz) for voice mode."""
        return self._settings.voice_sample_rate

    @property
    def pending_turn(self) -> PendingRollTurn | None:
        """Currently paused phase-1 turn awaiting dice rolls, if any."""
        return self._turn_flow.pending_turn

    @property
    def deferred_commit(self) -> DeferredTurnCommit | None:
        """Currently deferred streaming turn awaiting commit confirmation, if any."""
        return self._turn_flow.deferred_commit

    @property
    def last_roll_results(self) -> list[RollResult]:
        """Roll results from the most recent completed turn."""
        return self._last_roll_results

    @property
    def pending_roll_requests(self) -> list[RollRequest]:
        """Roll requests captured by the most recent paused first pass."""
        return self._turn_flow.pending_roll_requests

    @property
    def last_stream_interrupted(self) -> bool:
        """True if the most recent streaming call stopped early due to cancellation."""
        return self._turn_flow.last_stream_interrupted

    @property
    def narrative_state(self) -> NarrativeState:
        """The currently active :class:`~src.rules.reference.NarrativeState`."""
        return self._state

    @property
    def in_combat(self) -> bool:
        """True when the session is currently in ``COMBAT`` mode."""
        return self._state == NarrativeState.COMBAT

    def set_combat_mode(self, action: str | None = None) -> dict[str, Any]:
        """Enter, exit, or toggle combat mode explicitly via ``/combat``."""
        raw = (action or "").strip().lower()
        previous = self._state

        if raw in ("", "toggle"):
            target = (
                NarrativeState.EXPLORATION
                if self._state == NarrativeState.COMBAT
                else NarrativeState.COMBAT
            )
        elif raw in ("start", "on", "enter"):
            target = NarrativeState.COMBAT
        elif raw in ("end", "off", "stop", "exit"):
            target = NarrativeState.EXPLORATION
        else:
            raise ValueError("Usage: /combat [start|end|toggle]")

        self._state = target
        return {
            "state": self._state.value,
            "in_combat": self._state == NarrativeState.COMBAT,
            "changed": self._state != previous,
        }

    @property
    def personality(self) -> DMPersonality:
        """The currently active :class:`~src.dm.personality.DMPersonality`."""
        return self._personality

    def set_personality(self, personality: DMPersonality) -> None:
        """Switch to a new personality, taking effect from the next turn."""
        log.info("Personality changed: '%s' → '%s'", self._personality.name, personality.name)
        self._personality = personality

    @property
    def campaign(self) -> ParsedCampaign:
        """The parsed campaign data for this session."""
        return self._campaign

    @property
    def rules(self) -> RulesReference:
        """The loaded rules reference for this session."""
        return self._rules

    @property
    def active_character_index(self) -> int:
        """Index into :attr:`campaign.characters` of the acting party member."""
        return self._active_character_index

    @property
    def active_character(self) -> Character:
        """The party member currently taking actions."""
        return self._campaign.characters[self._active_character_index]

    def set_active_character(self, index: int) -> None:
        """Choose which party member is acting by list index."""
        party = self._campaign.characters
        if not 0 <= index < len(party):
            raise IndexError(f"No party member at index {index} (party size {len(party)}).")
        self._active_character_index = index

    # ------------------------------------------------------------------
    # Live character & party state tracking (Ticket #7)
    # ------------------------------------------------------------------

    def get_character_state(
        self, character: Character | None = None
    ) -> CharacterLiveState:
        """Return live state for *character* (defaults to the active character)."""
        target = character if character is not None else self.active_character
        return self._character_state.ensure(target)

    def party_live_states(self) -> dict[str, CharacterLiveState]:
        """Return live state snapshots for every real character in the party."""
        chars = getattr(self._campaign, "characters", None)
        if not isinstance(chars, list):
            return {}
        return {
            char.name: self._character_state.ensure(char)
            for char in chars
            if isinstance(char, Character)
        }

    def update_hp(self, expr: str) -> dict[str, Any]:
        """Adjust the active character's HP or temporary HP."""
        return self._character_state.apply_hp(self.active_character, expr)

    def update_spell_slot(self, expr: str) -> dict[str, Any]:
        """Spend or restore a spell slot for the active character."""
        return self._character_state.apply_slot(self.active_character, expr)

    def update_condition(self, expr: str) -> dict[str, Any]:
        """Add or remove an active condition on the active character."""
        return self._character_state.apply_condition(self.active_character, expr)

    def take_rest(self, expr: str) -> dict[str, Any]:
        """Apply a short or long rest to the active character."""
        return self._character_state.apply_rest(self.active_character, expr)

    def update_loot(self, expr: str) -> dict[str, Any]:
        """Add or remove gold or inventory items for the active character."""
        return self._character_state.apply_loot(self.active_character, expr)
