"""
Dungeon Master agent — orchestrates LLM calls, context building, memory
recording, and (from Phase 7) dice substitution.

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

import asyncio
import inspect
import logging
import threading
from typing import Optional

from src.campaign.parser import Character, ParsedCampaign
from src.config import Settings
from src.config import settings as _default_settings
from src.dice.roller import parse_roll_tags, placeholder_rolls, roll, substitute_rolls
from src.dm.context_builder import (
    build_system_prompt,
    detect_dm_state_transition,
    detect_narrative_state,
)
from src.dm.memory.character_state import CharacterLiveState, CharacterStateStore
from src.dm.memory.manager import MemoryManager
from src.dm.memory.memo_rag import MemoRAGStore
from src.dm.personality import DEFAULT_PERSONALITY, DMPersonality
from src.llm.base import LLMProvider
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState

log = logging.getLogger(__name__)


_STREAM_END = object()


class DungeonMaster:
    """
    The LLM-powered Dungeon Master agent.

    Orchestrates context building, LLM inference, memory recording, and
    spoiler-guard advancement.  Dice tag substitution is wired in Phase 7 —
    until then, any ``[ROLL: ...]`` tags produced by the LLM are passed
    through verbatim in the response string.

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

    def __init__(
        self,
        llm: LLMProvider,
        campaign: ParsedCampaign,
        rules: RulesReference,
        memory: MemoryManager,
        settings: Optional[Settings] = None,
        personality: Optional[DMPersonality] = None,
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
        self._last_roll_results: list = []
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
        # Ephemeral context cached between first_pass() / stream_first_pass()
        # and respond_with_rolls() / stream_with_rolls().
        self._pending_player_input: str | None = None
        self._pending_first_response: str | None = None
        self._pending_emitted_text: str = ""
        self._pending_system_prompt: str | None = None
        self._pending_session_msgs: list | None = None
        self._pending_speaker: str | None = None
        self._pending_roll_requests: list = []
        self._deferred_commit: tuple[str, str, str | None, list] | None = None
        self._last_stream_interrupted: bool = False

    # ------------------------------------------------------------------
    # Token budget helpers
    # ------------------------------------------------------------------

    def _estimate_tokens(self, text: str) -> int:
        """Approximate token count: 1 token ≈ 4 characters."""
        return max(1, len(text) // 4)

    def _system_prompt_budget(self) -> int:
        """
        Compute the token budget for the system prompt.

        Reserves ``max_tokens`` for the model's reply and a 256-token safety
        margin, leaving the rest for the system prompt.  Falls back to a
        conservative default if the provider does not expose a numeric
        context_window (e.g. in tests with mock providers).
        """
        try:
            cw = int(self._llm.context_window)
        except (TypeError, ValueError):
            cw = 4_096
        return max(1_000, cw - self._settings.max_tokens - 256)

    def _trim_session_to_budget(
        self,
        session_msgs: list[dict],
        system_prompt: str,
        current_input: str,
    ) -> list[dict]:
        """
        Drop the oldest session messages until the full message list fits
        within the model's context window.

        Preserves the system prompt and the current player input; trims
        user/assistant pairs from the front of the session window.
        """
        reserved_output = self._settings.max_tokens
        margin = 256
        try:
            cw = int(self._llm.context_window)
        except (TypeError, ValueError):
            cw = 4_096
        total_budget = max(1_000, cw - reserved_output - margin)

        fixed_tokens = self._estimate_tokens(system_prompt) + self._estimate_tokens(current_input)

        msgs = list(session_msgs)
        original_len = len(msgs)

        while msgs:
            session_tokens = sum(self._estimate_tokens(m["content"]) for m in msgs)
            if fixed_tokens + session_tokens <= total_budget:
                break
            # Drop the oldest pair (user + assistant) to preserve turn coherence.
            msgs = msgs[2:] if len(msgs) >= 2 else msgs[1:]

        if len(msgs) < original_len:
            log.info(
                "Trimmed session window from %d to %d messages to fit context budget "
                "(context_window=%d, estimated usage=%d tokens).",
                original_len,
                len(msgs),
                self._llm.context_window,
                fixed_tokens + sum(self._estimate_tokens(m["content"]) for m in msgs),
            )

        return msgs

    # ------------------------------------------------------------------
    # Public API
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
        """
        Deliver the opening narration for a fresh campaign, or a concise
        ``Previously on…`` recap when saved session history exists.

        Returns
        -------
        str
            The DM's opening narration or session-resume recap.
        """
        if self.has_saved_session:
            return await self.resume_campaign()

        self._resumed = False
        system_prompt = await build_system_prompt(
            campaign=self._campaign,
            rules=self._rules,
            memory=self._memory,
            state=self._state,
            current_text="",
            token_budget=self._system_prompt_budget(),
            personality=self._personality,
            llm_fn=self._make_llm_fn(),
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
        self._turn += 1
        await self._memory.record_turn("(campaign start)", response, self._turn)
        self._state = detect_dm_state_transition(response, self._state)
        return response

    async def full_reset(self) -> None:
        """Reset all persisted memory and live DM state back to Scene 1."""
        await self._memory.full_reset()
        self._turn = 0
        self._state = NarrativeState.EXPLORATION
        self._resumed = False
        self._last_roll_results = []
        self._deferred_commit = None
        self._clear_pending_turn()
        chars = getattr(self._campaign, "characters", None)
        if isinstance(chars, list):
            self._character_state.sync_party(chars)

    async def undo_last_turn(self) -> dict | None:
        """Undo the last completed player+DM exchange without polluting memory.

        Clears any pending roll/deferred state, removes the turn from the
        short-term session window, and asks memory to cancel any pending
        background Graphiti ingestion for that turn.
        """
        self._clear_pending_turn()
        self._deferred_commit = None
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

    async def retry_last_turn(self) -> dict | None:
        """Undo the last turn and regenerate a fresh DM reply for the same input."""
        undone = await self.undo_last_turn()
        if undone is None:
            return None
        response = await self.respond(
            undone["player_input"], speaker=undone.get("speaker")
        )
        return {**undone, "response": response}

    async def respond(self, player_input: str, speaker: str | None = None) -> str:
        """
        Generate a DM response to *player_input*.

        Uses a two-phase flow when the LLM's first response contains
        ``[ROLL: ...]`` tags: the dice are auto-rolled and the results are
        fed back to the LLM for outcome narration.  When no roll tags are
        present the first-pass response is committed directly (single call).

        Parameters
        ----------
        player_input:
            The player's raw input text for this turn.
        speaker:
            Optional name of the acting party member (for attribution).

        Returns
        -------
        str
            The DM's narrated response.
        """
        first_response, roll_requests = await self.first_pass(player_input, speaker)

        if roll_requests:
            # Auto-roll all requested dice and narrate via the second pass.
            auto_results = [roll(req) for req in roll_requests]
            return await self.respond_with_rolls(player_input, auto_results, speaker)

        # No rolls needed — commit the first pass directly.
        await self.finalize_no_roll_turn(player_input, first_response, speaker)
        return first_response

    async def first_pass(
        self, player_input: str, speaker: str | None = None
    ) -> tuple[str, list]:
        """
        Execute the first LLM call and detect any dice roll requests.

        The system prompt and session context are cached internally for
        use by the subsequent :meth:`respond_with_rolls` or
        :meth:`finalize_no_roll_turn` call.

        Parameters
        ----------
        player_input:
            The player's raw input text for this turn.

        Returns
        -------
        tuple[str, list[RollRequest]]
            The LLM's first-pass response text and a (possibly empty) list
            of :class:`~src.dice.die.RollRequest` objects for any roll tags
            found in the response.
        """
        await self._flush_memory()
        self._state = detect_narrative_state(player_input, current_state=self._state)

        system_prompt = await build_system_prompt(
            campaign=self._campaign,
            rules=self._rules,
            memory=self._memory,
            state=self._state,
            current_text=player_input,
            token_budget=self._system_prompt_budget(),
            personality=self._personality,
            llm_fn=self._make_llm_fn(),
            character_states=self.party_live_states(),
        )

        session_msgs = self._trim_session_to_budget(
            self._memory.session_messages(), system_prompt, player_input
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + session_msgs
            + [{"role": "user", "content": self._attribute(player_input, speaker)}]
        )

        first_response = self._llm.complete(
            messages,
            temperature=self._settings.dm_temperature,
            max_tokens=self._settings.max_tokens,
        )

        # Cache context for the follow-up call.
        self._pending_player_input = player_input
        self._pending_first_response = first_response
        self._pending_system_prompt = system_prompt
        self._pending_session_msgs = session_msgs
        self._pending_speaker = speaker

        return first_response, parse_roll_tags(first_response)

    async def finalize_no_roll_turn(
        self, player_input: str, first_response: str, speaker: str | None = None
    ) -> None:
        """
        Commit a turn that contained no dice rolls.

        Call this after :meth:`first_pass` when the returned ``roll_requests``
        list is empty.  Records the turn in memory and runs post-turn hooks.

        Parameters
        ----------
        player_input:
            The original player input passed to :meth:`first_pass`.
        first_response:
            The LLM's first-pass response (returned by :meth:`first_pass`).
        """
        self._clear_pending_turn()
        await self._commit_turn(
            player_input, first_response, speaker=speaker, roll_results=[]
        )

    async def respond_with_rolls(
        self, player_input: str, roll_results: list, speaker: str | None = None
    ) -> str:
        """
        Complete a two-phase turn by narrating the outcomes of the dice rolls.

        Must be called after :meth:`first_pass` has been called for the same
        *player_input*.  Uses the cached system prompt and session context so
        the second LLM call sees identical context to the first.

        Parameters
        ----------
        player_input:
            The original player input — must match the preceding
            :meth:`first_pass` call.
        roll_results:
            :class:`~src.dice.die.RollResult` objects, one per roll request
            returned by :meth:`first_pass`.  These may be auto-rolled or
            supplied by the player (physical dice).

        Returns
        -------
        str
            The DM's narration of the roll outcomes.
        """
        system_prompt = self._pending_system_prompt
        session_msgs = self._pending_session_msgs or []
        first_response = self._pending_first_response or ""
        if speaker is None:
            speaker = self._pending_speaker

        self._clear_pending_turn()

        dm_response = await self._second_pass(
            player_input, roll_results, first_response, system_prompt, session_msgs, speaker
        )

        await self._commit_turn(
            player_input, dm_response, speaker=speaker, roll_results=roll_results
        )
        return dm_response

    def _clear_pending_turn(self) -> None:
        """Reset ephemeral state cached between phase 1 and phase 2."""
        self._pending_player_input = None
        self._pending_first_response = None
        self._pending_emitted_text = ""
        self._pending_system_prompt = None
        self._pending_session_msgs = None
        self._pending_speaker = None
        self._pending_roll_requests = []

    async def cancel_pending_rolls(self, *, delivered_text: str | None = None) -> None:
        """Cancel a paused first-pass turn awaiting dice rolls.

        Commits only the pre-roll narration actually emitted (or delivered) to
        the player and clears pending roll state so the next turn starts cleanly.
        """
        player_input = self._pending_player_input
        if player_input is None:
            self._clear_pending_turn()
            self._deferred_commit = None
            return

        emitted_text = self._pending_emitted_text if delivered_text is None else delivered_text
        speaker = self._pending_speaker
        self._clear_pending_turn()
        self._deferred_commit = None
        self._last_stream_interrupted = True
        await self._commit_turn(
            player_input,
            emitted_text,
            speaker=speaker,
            roll_results=[],
        )

    async def commit_streamed_turn(self, *, delivered_text: str | None = None) -> None:
        """Commit a deferred streaming turn using *delivered_text* when provided."""
        pending = self._deferred_commit
        self._deferred_commit = None
        if pending is None:
            return
        player_input, emitted_text, speaker, roll_results = pending
        text_to_record = emitted_text if delivered_text is None else delivered_text
        await self._commit_turn(
            player_input,
            text_to_record,
            speaker=speaker,
            roll_results=roll_results,
        )

    async def _commit_turn(
        self,
        player_input: str,
        dm_response: str,
        *,
        speaker: str | None = None,
        roll_results: list | None = None,
    ) -> None:
        """Persist a completed (or interrupted) turn and update post-turn state."""
        rolls = list(roll_results or [])
        if rolls:
            roll_summary = ", ".join(f"{r.label.title()} {r.total}" for r in rolls)
            recorded_response = f"{dm_response}\n\n---\n[Rolls this turn: {roll_summary}]"
        else:
            recorded_response = dm_response

        self._last_roll_results = rolls
        self._turn += 1
        await self._memory.record_turn(player_input, recorded_response, self._turn, speaker)
        if dm_response.strip():
            self._maybe_advance_progress(dm_response)
            self._state = detect_dm_state_transition(dm_response, self._state)
        self._maybe_schedule_raptor_rebuild()

    def _build_second_pass_messages(
        self,
        player_input: str,
        roll_results: list,
        first_response: str,
        system_prompt: str | None,
        session_msgs: list,
        speaker: str | None = None,
    ) -> list[dict]:
        """Build the message list for narrating dice roll outcomes."""
        roll_requests = parse_roll_tags(first_response)
        placeholdered = placeholder_rolls(first_response, roll_requests)

        lines: list[str] = []
        for r in roll_results:
            if not r.rolls:
                lines.append(f"• {r.label.title()}: total {r.total}")
            elif r.modifier > 0:
                rolls_str = ", ".join(str(x) for x in r.rolls)
                lines.append(
                    f"• {r.label.title()}: rolled {rolls_str} + {r.modifier} = {r.total}"
                )
            elif r.modifier < 0:
                rolls_str = ", ".join(str(x) for x in r.rolls)
                lines.append(
                    f"• {r.label.title()}: rolled {rolls_str} - {abs(r.modifier)} = {r.total}"
                )
            else:
                rolls_str = ", ".join(str(x) for x in r.rolls)
                lines.append(f"• {r.label.title()}: rolled {rolls_str} = {r.total}")

        roll_message = (
            "Roll results:\n" + "\n".join(lines) + "\n\nPlease narrate the outcome."
        )

        return (
            [{"role": "system", "content": system_prompt or ""}]
            + session_msgs
            + [{"role": "user", "content": self._attribute(player_input, speaker)}]
            + [{"role": "assistant", "content": placeholdered}]
            + [{"role": "user", "content": roll_message}]
        )

    async def _second_pass(
        self,
        player_input: str,
        roll_results: list,
        first_response: str,
        system_prompt: str | None,
        session_msgs: list,
        speaker: str | None = None,
    ) -> str:
        """
        Execute the second LLM call, narrating the outcome of the dice rolls.
        """
        messages = self._build_second_pass_messages(
            player_input, roll_results, first_response, system_prompt, session_msgs, speaker
        )
        return self._llm.complete(
            messages,
            temperature=self._settings.dm_temperature,
            max_tokens=self._settings.max_tokens,
        )

    async def end_session(self) -> None:
        """Flush pending ingestion, generate MemoRAG clues, and rebuild RAPTOR.

        Call this when the player quits or between play sessions.  It is safe
        to skip — the game continues normally without it.
        """
        try:
            await self._flush_memory()
            await self._memory.end_of_session(self._make_llm_fn())
        except Exception as exc:  # noqa: BLE001
            log.warning("Session-end memory update failed: %s", exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _flush_memory(self) -> None:
        """Await any pending background memory ingestion when supported."""
        flush = getattr(self._memory, "flush_pending", None)
        if callable(flush):
            res = flush()
            if inspect.isawaitable(res):
                await res

    def _maybe_schedule_raptor_rebuild(self) -> None:
        """Queue a non-blocking periodic RAPTOR rebuild when due."""
        if not (
            self._settings.raptor_enabled
            and self._turn > 0
            and self._turn % self._settings.raptor_rebuild_every == 0
        ):
            return
        scheduler = getattr(self._memory, "schedule_raptor_rebuild", None)
        if callable(scheduler):
            scheduler(self._make_llm_fn())

    def _make_llm_fn(self):
        """Return an async callable ``(prompt: str) -> str`` wrapping the
        synchronous LLM provider.  Used for Phase F contextual compression
        and Phase H/I RAPTOR/MemoRAG summarisation."""
        llm = self._llm

        async def _llm_fn(prompt: str) -> str:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                lambda: llm.complete([{"role": "user", "content": prompt}]),
            )

        return _llm_fn

    def _maybe_advance_progress(self, dm_response: str) -> None:
        """
        Advance the spoiler-guard progress pointer if the DM response
        references the title of the next unvisited scene.

        This is a lightweight heuristic — it searches for the next scene's
        title (case-insensitive) in the response text.  Correct behaviour
        relies on scene titles being reasonably unique within the campaign.
        """
        next_section = self._memory.campaign_progress + 1
        if next_section >= len(self._campaign.scene_titles):
            return

        next_title = self._campaign.scene_titles[next_section].lower()
        dm_lower = dm_response.lower()
        candidates = [next_title]
        for sep in ("—", "–", " - "):
            if sep in next_title:
                subtitle = next_title.split(sep, 1)[1].strip()
                if len(subtitle) >= 4:
                    candidates.append(subtitle)
        if next_title and any(c in dm_lower for c in candidates):
            log.info(
                "Progress advancing to scene %d ('%s')",
                next_section,
                self._campaign.scene_titles[next_section],
            )
            self._memory.advance_progress(next_section)

    def get_scene_info(self) -> dict:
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

    def advance_scene(self, target: str | int | None = None) -> dict:
        """Advance the spoiler-guard scene pointer forward via ``/scene``.

        Parameters
        ----------
        target:
            ``None``/empty to inspect, ``"next"`` to advance one scene, or a
            1-based scene number (int or digit string) to jump forward.

        Raises
        ------
        ValueError
            If *target* is malformed, out of range, or earlier than the
            current scene.
        """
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
    # Properties
    # ------------------------------------------------------------------

    @property
    def last_roll_results(self) -> list:
        """
        Roll results from the most recent :meth:`respond` call.

        Returns an empty list if no dice were rolled in the last turn.
        The CLI uses this to render styled dice panels after each DM response.
        """
        return self._last_roll_results

    @property
    def pending_roll_requests(self) -> list:
        """Roll requests captured by the most recent :meth:`stream_first_pass`."""
        return list(self._pending_roll_requests)

    @property
    def last_stream_interrupted(self) -> bool:
        """True if the most recent streaming call stopped early due to cancellation."""
        return self._last_stream_interrupted

    @property
    def narrative_state(self) -> NarrativeState:
        """The currently active :class:`~src.rules.reference.NarrativeState`."""
        return self._state

    @property
    def in_combat(self) -> bool:
        """True when the session is currently in ``COMBAT`` mode."""
        return self._state == NarrativeState.COMBAT

    def set_combat_mode(self, action: str | None = None) -> dict:
        """Enter, exit, or toggle combat mode explicitly via ``/combat``.

        Parameters
        ----------
        action:
            ``""`` / ``None`` / ``"toggle"`` to flip between combat and
            exploration; ``"start"`` (``"on"`` / ``"enter"``) to enter combat;
            ``"end"`` (``"off"`` / ``"stop"`` / ``"exit"``) to leave combat.
        """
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
        """
        Switch to a new personality.

        Takes effect from the next :meth:`respond` or :meth:`respond_stream`
        call — the current turn is not affected.
        """
        log.info("Personality changed: '%s' → '%s'", self._personality.name, personality.name)
        self._personality = personality

    @property
    def campaign(self) -> "ParsedCampaign":
        """The parsed campaign data for this session."""
        return self._campaign

    @property
    def active_character_index(self) -> int:
        """Index into :attr:`campaign.characters` of the acting party member."""
        return self._active_character_index

    @property
    def active_character(self) -> "Character":
        """The party member currently taking actions."""
        return self._campaign.characters[self._active_character_index]

    def set_active_character(self, index: int) -> None:
        """
        Choose which party member is acting by list index.

        Raises
        ------
        IndexError
            If *index* is outside the party range.
        """
        party = self._campaign.characters
        if not 0 <= index < len(party):
            raise IndexError(f"No party member at index {index} (party size {len(party)}).")
        self._active_character_index = index

    # ------------------------------------------------------------------
    # Live character & party state tracking (Ticket #7)
    # ------------------------------------------------------------------

    def get_character_state(
        self, character: Optional[Character] = None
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

    def update_hp(self, expr: str) -> dict:
        """Adjust the active character's HP or temporary HP."""
        return self._character_state.apply_hp(self.active_character, expr)

    def update_spell_slot(self, expr: str) -> dict:
        """Spend or restore a spell slot for the active character."""
        return self._character_state.apply_slot(self.active_character, expr)

    def update_condition(self, expr: str) -> dict:
        """Add or remove an active condition on the active character."""
        return self._character_state.apply_condition(self.active_character, expr)

    def take_rest(self, expr: str) -> dict:
        """Apply a short or long rest to the active character."""
        return self._character_state.apply_rest(self.active_character, expr)

    def update_loot(self, expr: str) -> dict:
        """Add or remove gold or inventory items for the active character."""
        return self._character_state.apply_loot(self.active_character, expr)

    @staticmethod
    def _attribute(text: str, speaker: str | None) -> str:
        """Prefix *text* with ``[speaker]`` attribution when a speaker is given."""
        return f"[{speaker}] {text}" if speaker else text

    @property
    def rules(self) -> "RulesReference":
        """The loaded rules reference for this session."""
        return self._rules

    # ------------------------------------------------------------------
    # Streaming support (Phase 10 + Ticket #6 two-phase streaming)
    # ------------------------------------------------------------------

    _ROLL_PREFIX = "[roll:"

    @classmethod
    def _split_preroll_safe(cls, buf: str) -> tuple[str, str, bool]:
        """Split *buf* into ``(safe_to_emit, remaining_buffer, saw_roll_tag)``.

        Buffers any trailing prefix of ``[ROLL:`` (case-insensitive) across
        chunk boundaries without holding back ordinary bracketed prose.
        Once ``[ROLL:`` is detected, ``saw_roll_tag`` is ``True`` and
        everything from ``[ROLL:`` onward remains buffered.
        """
        lower = buf.lower()
        idx = lower.find(cls._ROLL_PREFIX)
        if idx != -1:
            return buf[:idx], buf[idx:], True

        max_prefix = min(len(buf), len(cls._ROLL_PREFIX) - 1)
        for length in range(max_prefix, 0, -1):
            if lower.endswith(cls._ROLL_PREFIX[:length]):
                return buf[:-length], buf[-length:], False

        return buf, "", False

    async def _iter_llm_stream(
        self,
        messages: list[dict],
        *,
        cancel_event: threading.Event | None = None,
    ):
        """Iterate synchronous ``self._llm.stream()`` off the asyncio event loop.

        Uses a 1-step pull handshake between the consumer and a daemon producer
        thread so blocking provider reads never stall WebSocket interrupts while
        remaining deterministic for tests that set *cancel_event* mid-stream.
        """
        if cancel_event is not None and cancel_event.is_set():
            return

        loop = asyncio.get_running_loop()
        chunk_queue: asyncio.Queue[object] = asyncio.Queue()
        request_next = threading.Event()
        stop_local = threading.Event()
        error_holder: list[BaseException] = []

        def _safe_put(item: object) -> None:
            try:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, item)
            except RuntimeError:
                # Event loop already closed during shutdown.
                pass

        def _producer() -> None:
            it = None
            try:
                it = iter(
                    self._llm.stream(
                        messages,
                        temperature=self._settings.dm_temperature,
                        max_tokens=self._settings.max_tokens,
                    )
                )
                while not stop_local.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if not request_next.wait(timeout=0.05):
                        continue
                    request_next.clear()
                    if stop_local.is_set() or (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        break
                    try:
                        chunk = next(it)
                    except StopIteration:
                        break
                    _safe_put(chunk)
            except BaseException as exc:  # noqa: BLE001
                error_holder.append(exc)
            finally:
                close_fn = getattr(it, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:  # noqa: BLE001
                        pass
                _safe_put(_STREAM_END)

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return
                request_next.set()
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    try:
                        item = await asyncio.wait_for(chunk_queue.get(), timeout=0.02)
                        break
                    except asyncio.TimeoutError:
                        continue
                if item is _STREAM_END:
                    if error_holder:
                        raise error_holder[0]
                    return
                if cancel_event is not None and cancel_event.is_set():
                    return
                yield item
        finally:
            stop_local.set()
            request_next.set()

    async def stream_first_pass(
        self,
        player_input: str,
        *,
        cancel_event: threading.Event | None = None,
        speaker: str | None = None,
        defer_commit: bool = False,
    ):
        """Stream phase 1 narration, pausing before any ``[ROLL: ...]`` tag.

        - If no valid roll tag appears and streaming completes normally, the
          turn is committed immediately and :attr:`pending_roll_requests` is empty.
        - If a valid roll tag appears and streaming completes normally, only
          pre-roll narration is yielded, :attr:`pending_roll_requests` holds
          the parsed requests, and the caller follows up with
          :meth:`stream_with_rolls`.
        - If interrupted via *cancel_event* (or closed early), only the text
          actually emitted to the caller is recorded and the turn concludes.
        """
        await self._flush_memory()
        self._state = detect_narrative_state(player_input, current_state=self._state)

        system_prompt = await build_system_prompt(
            campaign=self._campaign,
            rules=self._rules,
            memory=self._memory,
            state=self._state,
            current_text=player_input,
            token_budget=self._system_prompt_budget(),
            personality=self._personality,
            llm_fn=self._make_llm_fn(),
            character_states=self.party_live_states(),
        )
        session_msgs = self._trim_session_to_budget(
            self._memory.session_messages(), system_prompt, player_input
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + session_msgs
            + [{"role": "user", "content": self._attribute(player_input, speaker)}]
        )

        self._last_stream_interrupted = False
        self._pending_roll_requests = []
        self._deferred_commit = None

        emitted_parts: list[str] = []
        tail_parts: list[str] = []
        pending = ""
        saw_roll_tag = False
        interrupted = False
        completed_loop = False
        roll_requests: list = []

        try:
            async for chunk in self._iter_llm_stream(
                messages, cancel_event=cancel_event
            ):
                if cancel_event is not None and cancel_event.is_set():
                    interrupted = True
                    break

                if not saw_roll_tag:
                    pending += chunk
                    safe, pending, saw_roll_tag = self._split_preroll_safe(pending)
                    if safe:
                        emitted_parts.append(safe)
                        yield safe
                    if saw_roll_tag:
                        tail_parts.append(pending)
                        pending = ""
                else:
                    tail_parts.append(chunk)

            if cancel_event is not None and cancel_event.is_set():
                interrupted = True

            completed_loop = True

            if not interrupted:
                if not saw_roll_tag:
                    if pending:
                        emitted_parts.append(pending)
                        yield pending
                        pending = ""
                else:
                    raw_first = "".join(emitted_parts) + "".join(tail_parts)
                    roll_requests = parse_roll_tags(raw_first)
                    if not roll_requests:
                        # Unparseable tag (e.g. unknown die): emit as plain prose.
                        tail_text = "".join(tail_parts)
                        if tail_text:
                            emitted_parts.append(tail_text)
                            yield tail_text
        finally:
            if not completed_loop:
                interrupted = True
                roll_requests = []

            self._last_stream_interrupted = interrupted
            emitted_text = "".join(emitted_parts)

            if not interrupted and roll_requests:
                self._pending_player_input = player_input
                self._pending_first_response = emitted_text + "".join(tail_parts)
                self._pending_emitted_text = emitted_text
                self._pending_system_prompt = system_prompt
                self._pending_session_msgs = session_msgs
                self._pending_speaker = speaker
                self._pending_roll_requests = roll_requests
            elif defer_commit:
                self._clear_pending_turn()
                self._deferred_commit = (player_input, emitted_text, speaker, [])
            else:
                self._clear_pending_turn()
                await self._commit_turn(
                    player_input,
                    emitted_text,
                    speaker=speaker,
                    roll_results=[],
                )

    async def stream_with_rolls(
        self,
        player_input: str,
        roll_results: list,
        *,
        cancel_event: threading.Event | None = None,
        speaker: str | None = None,
        defer_commit: bool = False,
    ):
        """Stream phase 2 outcome narration for the supplied *roll_results*.

        Records only the outcome text actually emitted (plus the roll summary
        footer) if interrupted mid-stream.
        """
        system_prompt = self._pending_system_prompt
        session_msgs = self._pending_session_msgs or []
        first_response = self._pending_first_response or ""
        resolved_speaker = speaker if speaker is not None else self._pending_speaker
        self._clear_pending_turn()
        self._deferred_commit = None

        messages = self._build_second_pass_messages(
            player_input,
            roll_results,
            first_response,
            system_prompt,
            session_msgs,
            resolved_speaker,
        )

        self._last_stream_interrupted = False
        emitted_parts: list[str] = []
        interrupted = False
        completed_loop = False

        try:
            async for chunk in self._iter_llm_stream(
                messages, cancel_event=cancel_event
            ):
                if cancel_event is not None and cancel_event.is_set():
                    interrupted = True
                    break
                emitted_parts.append(chunk)
                yield chunk
            if cancel_event is not None and cancel_event.is_set():
                interrupted = True
            completed_loop = True
        finally:
            if not completed_loop:
                interrupted = True
            self._last_stream_interrupted = interrupted
            emitted_text = "".join(emitted_parts)
            if defer_commit:
                self._deferred_commit = (
                    player_input,
                    emitted_text,
                    resolved_speaker,
                    roll_results,
                )
            else:
                await self._commit_turn(
                    player_input,
                    emitted_text,
                    speaker=resolved_speaker,
                    roll_results=roll_results,
                )

    @staticmethod
    def _split_safe_text(
        buf: str,
        roll_results: list,
    ) -> tuple[str, str]:
        """
        Split *buf* into ``(safe_to_yield, remaining_buffer)``.

        Yields text that contains no open, unresolved ``[ROLL: ...]`` tags.
        Keeps partial tags in *remaining_buffer* until the closing ``]``
        arrives in a future chunk.  When a complete tag is detected it is
        resolved immediately; the roll result is appended to *roll_results*.
        """
        safe_parts: list[str] = []

        while True:
            open_idx = buf.find("[ROLL:")
            if open_idx == -1:
                # No roll tag anywhere — everything is safe.
                safe_parts.append(buf)
                buf = ""
                break

            close_idx = buf.find("]", open_idx)
            if close_idx == -1:
                # Incomplete tag — yield text before it; keep tag fragment.
                safe_parts.append(buf[:open_idx])
                buf = buf[open_idx:]
                break

            # Complete tag — resolve it.
            before = buf[:open_idx]
            tag = buf[open_idx : close_idx + 1]
            buf = buf[close_idx + 1 :]

            tags = parse_roll_tags(tag)
            if tags:
                results = [roll(req) for req in tags]
                roll_results.extend(results)
                resolved = substitute_rolls(tag, results)
                safe_parts.append(before + resolved)
            else:
                safe_parts.append(before + tag)

        return "".join(safe_parts), buf

    async def respond_stream(
        self,
        player_input: str,
        cancel_event: threading.Event | None = None,
        speaker: str | None = None,
    ):  # -> AsyncGenerator[str, None]
        """
        Async generator that streams the DM's response token by token.

        Follows the same pipeline as :meth:`respond` but yields incremental
        text chunks as they arrive from the LLM.  ``[ROLL: ...]`` tags are
        buffered across chunk boundaries and resolved before being yielded,
        so callers always receive clean, resolved text.

        If *cancel_event* is set (by an interrupt thread) the stream is
        cut short; the partial response is still recorded in memory so
        the knowledge graph always reflects what the player saw.

        Parameters
        ----------
        player_input:
            The player's raw input text for this turn.
        cancel_event:
            Optional :class:`threading.Event`.  When set, the stream yields
            a ``[interrupted]`` marker and stops early.

        Yields
        ------
        str
            Incremental text chunks of the DM's narration.
        """
        await self._flush_memory()
        self._state = detect_narrative_state(player_input, current_state=self._state)

        system_prompt = await build_system_prompt(
            campaign=self._campaign,
            rules=self._rules,
            memory=self._memory,
            state=self._state,
            current_text=player_input,
            token_budget=self._system_prompt_budget(),
            personality=self._personality,
            llm_fn=self._make_llm_fn(),
            character_states=self.party_live_states(),
        )

        session_msgs = self._trim_session_to_budget(
            self._memory.session_messages(), system_prompt, player_input
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + session_msgs
            + [{"role": "user", "content": self._attribute(player_input, speaker)}]
        )

        roll_results: list = []
        response_parts: list[str] = []
        pending = ""
        interrupted = False
        completed_loop = False

        try:
            async for chunk in self._iter_llm_stream(
                messages, cancel_event=cancel_event
            ):
                if cancel_event is not None and cancel_event.is_set():
                    interrupted = True
                    break

                pending += chunk
                safe, pending = self._split_safe_text(pending, roll_results)
                if safe:
                    response_parts.append(safe)
                    yield safe

            if cancel_event is not None and cancel_event.is_set():
                interrupted = True

            completed_loop = True

            # Flush remaining buffered text only when not interrupted so
            # memory strictly matches what was emitted to the player.
            if pending and not interrupted:
                tags = parse_roll_tags(pending)
                if tags:
                    results = [roll(req) for req in tags]
                    roll_results.extend(results)
                    resolved = substitute_rolls(pending, results)
                    response_parts.append(resolved)
                    yield resolved
                else:
                    response_parts.append(pending)
                    yield pending

            if interrupted:
                yield "\n\n*[interrupted]*"
        finally:
            if not completed_loop:
                interrupted = True
            full_response = "".join(response_parts)
            self._last_stream_interrupted = interrupted
            self._last_roll_results = roll_results
            self._turn += 1
            await self._memory.record_turn(player_input, full_response, self._turn, speaker)
            if full_response.strip():
                self._maybe_advance_progress(full_response)
                self._state = detect_dm_state_transition(full_response, self._state)
            self._maybe_schedule_raptor_rebuild()
