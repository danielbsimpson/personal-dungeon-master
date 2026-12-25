"""Shared turn setup, token-budgeting, and turn commit pipeline for DungeonMaster."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from src.campaign.parser import ParsedCampaign
from src.config import Settings
from src.dice.die import RollResult
from src.dm.context_builder import (
    build_system_prompt,
    detect_dm_state_transition,
    detect_narrative_state,
)
from src.dm.memory.character_state import CharacterLiveState
from src.dm.memory.manager import MemoryManager
from src.dm.personality import DMPersonality
from src.llm.base import LLMProvider
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState

log = logging.getLogger(__name__)

_DEFAULT_CONTEXT_WINDOW = 4_096
_MIN_TOKEN_BUDGET = 1_000
_SAFETY_MARGIN_TOKENS = 256


def attribute_input(text: str, speaker: str | None) -> str:
    """Prefix *text* with ``[speaker]`` attribution when a speaker is given."""
    return f"[{speaker}] {text}" if speaker else text


def estimate_tokens(text: str) -> int:
    """Approximate token count: 1 token ≈ 4 characters."""
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class PreparedTurn:
    """Context assembled once before a single- or two-phase LLM turn."""

    player_input: str
    speaker: str | None
    system_prompt: str
    session_messages: tuple[dict[str, Any], ...]
    messages: list[dict[str, Any]]
    narrative_state: NarrativeState


@dataclass(frozen=True)
class TurnCommitResult:
    """Updated turn metadata returned after committing a turn to memory."""

    turn: int
    narrative_state: NarrativeState
    roll_results: list[RollResult]


class TurnPipeline:
    """Coordinates prompt preparation, token budgeting, and turn commits."""

    def __init__(
        self,
        llm: LLMProvider,
        campaign: ParsedCampaign,
        rules: RulesReference,
        memory: MemoryManager,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._campaign = campaign
        self._rules = rules
        self._memory = memory
        self._settings = settings

    def context_window(self) -> int:
        """Return the numeric context window reported by the LLM, with fallback."""
        try:
            return int(self._llm.context_window)
        except (TypeError, ValueError):
            return _DEFAULT_CONTEXT_WINDOW

    def system_prompt_budget(self) -> int:
        """Compute the token budget reserved for prompt and session history."""
        return max(
            _MIN_TOKEN_BUDGET,
            self.context_window() - self._settings.max_tokens - _SAFETY_MARGIN_TOKENS,
        )

    def trim_session_to_budget(
        self,
        session_msgs: list[dict[str, Any]],
        system_prompt: str,
        current_input: str,
    ) -> list[dict[str, Any]]:
        """Drop oldest session messages until the turn fits within context budget."""
        total_budget = self.system_prompt_budget()
        fixed_tokens = estimate_tokens(system_prompt) + estimate_tokens(current_input)

        msgs = list(session_msgs)
        original_len = len(msgs)

        while msgs:
            session_tokens = sum(estimate_tokens(m["content"]) for m in msgs)
            if fixed_tokens + session_tokens <= total_budget:
                break
            msgs = msgs[2:] if len(msgs) >= 2 else msgs[1:]

        if len(msgs) < original_len:
            log.info(
                "Trimmed session window from %d to %d messages to fit context budget "
                "(context_window=%d, estimated usage=%d tokens).",
                original_len,
                len(msgs),
                self.context_window(),
                fixed_tokens + sum(estimate_tokens(m["content"]) for m in msgs),
            )

        return msgs

    def make_llm_fn(self) -> Callable[[str], Awaitable[str]]:
        """Return an async ``(prompt: str) -> str`` wrapper around ``llm.complete``."""
        llm = self._llm

        async def _llm_fn(prompt: str) -> str:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                lambda: llm.complete([{"role": "user", "content": prompt}]),
            )

        return _llm_fn

    async def flush_memory(self) -> None:
        """Await any pending background memory ingestion when supported."""
        flush = getattr(self._memory, "flush_pending", None)
        if callable(flush):
            res = flush()
            if inspect.isawaitable(res):
                await res

    async def build_prompt(
        self,
        *,
        state: NarrativeState,
        current_text: str,
        personality: DMPersonality,
        character_states: dict[str, CharacterLiveState],
    ) -> str:
        """Build the system prompt using the configured budget and live state."""
        return await build_system_prompt(
            campaign=self._campaign,
            rules=self._rules,
            memory=self._memory,
            state=state,
            current_text=current_text,
            token_budget=self.system_prompt_budget(),
            personality=personality,
            llm_fn=self.make_llm_fn(),
            character_states=character_states,
        )

    async def prepare_turn(
        self,
        player_input: str,
        *,
        current_state: NarrativeState,
        personality: DMPersonality,
        character_states: dict[str, CharacterLiveState],
        speaker: str | None = None,
    ) -> PreparedTurn:
        """Flush memory, detect state, build prompt, and trim session history."""
        await self.flush_memory()
        next_state = detect_narrative_state(player_input, current_state=current_state)
        system_prompt = await self.build_prompt(
            state=next_state,
            current_text=player_input,
            personality=personality,
            character_states=character_states,
        )
        session_msgs = self.trim_session_to_budget(
            self._memory.session_messages(),
            system_prompt,
            player_input,
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + session_msgs
            + [{"role": "user", "content": attribute_input(player_input, speaker)}]
        )
        return PreparedTurn(
            player_input=player_input,
            speaker=speaker,
            system_prompt=system_prompt,
            session_messages=tuple(session_msgs),
            messages=messages,
            narrative_state=next_state,
        )

    async def commit_turn(
        self,
        player_input: str,
        dm_response: str,
        *,
        current_turn: int,
        current_state: NarrativeState,
        speaker: str | None = None,
        roll_results: list[RollResult] | None = None,
        advance_progress: bool = True,
        schedule_raptor: bool = True,
    ) -> TurnCommitResult:
        """Persist a completed or interrupted turn and run post-turn hooks."""
        rolls = list(roll_results or [])
        if rolls:
            roll_summary = ", ".join(f"{r.label.title()} {r.total}" for r in rolls)
            recorded_response = f"{dm_response}\n\n---\n[Rolls this turn: {roll_summary}]"
        else:
            recorded_response = dm_response

        next_turn = current_turn + 1
        await self._memory.record_turn(player_input, recorded_response, next_turn, speaker)

        next_state = current_state
        if dm_response.strip():
            if advance_progress:
                self.maybe_advance_progress(dm_response)
            next_state = detect_dm_state_transition(dm_response, current_state)

        if schedule_raptor:
            self.maybe_schedule_raptor_rebuild(next_turn)

        return TurnCommitResult(
            turn=next_turn,
            narrative_state=next_state,
            roll_results=rolls,
        )

    def maybe_advance_progress(self, dm_response: str) -> None:
        """Advance spoiler-guard progress if *dm_response* mentions the next scene."""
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

    def maybe_schedule_raptor_rebuild(self, turn: int) -> None:
        """Queue a non-blocking periodic RAPTOR rebuild when due."""
        if not (
            self._settings.raptor_enabled
            and turn > 0
            and turn % self._settings.raptor_rebuild_every == 0
        ):
            return
        scheduler = getattr(self._memory, "schedule_raptor_rebuild", None)
        if callable(scheduler):
            scheduler(self.make_llm_fn())
