"""Two-phase dice roll flow, streaming adapter, and typed pending-turn state."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from src.config import Settings
from src.dice.die import RollRequest, RollResult
from src.dice.roller import parse_roll_tags, placeholder_rolls, roll
from src.dm.turn_pipeline import PreparedTurn, attribute_input
from src.llm.base import LLMProvider

_STREAM_END = object()
_ROLL_PREFIX = "[roll:"


@dataclass(frozen=True)
class PendingRollTurn:
    """Ephemeral phase-1 state retained while awaiting player dice rolls."""

    player_input: str
    first_response: str
    emitted_text: str
    system_prompt: str | None
    session_messages: tuple[dict[str, Any], ...] = ()
    speaker: str | None = None
    roll_requests: tuple[RollRequest, ...] = ()


@dataclass(frozen=True)
class DeferredTurnCommit:
    """Deferred streaming turn waiting for caller-reported delivered text."""

    player_input: str
    emitted_text: str
    speaker: str | None = None
    roll_results: tuple[RollResult, ...] = ()


class PendingTurnState:
    """Atomically holds either a pending roll turn or a deferred commit, never both."""

    def __init__(self) -> None:
        self._pending_roll: PendingRollTurn | None = None
        self._deferred_commit: DeferredTurnCommit | None = None

    @property
    def pending_roll(self) -> PendingRollTurn | None:
        """Current paused phase-1 turn awaiting dice rolls, if any."""
        return self._pending_roll

    @property
    def deferred_commit(self) -> DeferredTurnCommit | None:
        """Current deferred streaming turn awaiting commit confirmation, if any."""
        return self._deferred_commit

    @property
    def roll_requests(self) -> list[RollRequest]:
        """Copy of roll requests from the pending turn (empty if none)."""
        if self._pending_roll is None:
            return []
        return list(self._pending_roll.roll_requests)

    @property
    def has_pending_roll(self) -> bool:
        """True when a phase-1 turn is paused awaiting dice rolls."""
        return self._pending_roll is not None

    @property
    def has_deferred_commit(self) -> bool:
        """True when a streamed turn is waiting for deferred commit."""
        return self._deferred_commit is not None

    @property
    def is_empty(self) -> bool:
        """True when neither a pending roll nor a deferred commit is held."""
        return self._pending_roll is None and self._deferred_commit is None

    def clear(self) -> None:
        """Atomically clear both pending roll and deferred commit state."""
        self._pending_roll = None
        self._deferred_commit = None

    def set_pending_roll(self, pending: PendingRollTurn) -> None:
        """Store *pending* and atomically clear any deferred commit."""
        self._pending_roll = pending
        self._deferred_commit = None

    def set_deferred_commit(self, deferred: DeferredTurnCommit) -> None:
        """Store *deferred* and atomically clear any pending roll."""
        self._pending_roll = None
        self._deferred_commit = deferred

    def take_pending_roll(self) -> PendingRollTurn | None:
        """Return the pending roll turn and clear all pending state atomically."""
        pending = self._pending_roll
        self.clear()
        return pending

    def take_deferred_commit(self) -> DeferredTurnCommit | None:
        """Return the deferred commit and clear all pending state atomically."""
        deferred = self._deferred_commit
        self.clear()
        return deferred


def split_preroll_safe(buf: str) -> tuple[str, str, bool]:
    """Split *buf* into ``(safe_to_emit, remaining_buffer, saw_roll_tag)``.

    Buffers any trailing prefix of ``[ROLL:`` (case-insensitive) across chunk
    boundaries without holding back ordinary bracketed prose. Once ``[ROLL:``
    is detected, ``saw_roll_tag`` is ``True`` and everything from ``[ROLL:``
    onward remains buffered.
    """
    lower = buf.lower()
    idx = lower.find(_ROLL_PREFIX)
    if idx != -1:
        return buf[:idx], buf[idx:], True

    max_prefix = min(len(buf), len(_ROLL_PREFIX) - 1)
    for length in range(max_prefix, 0, -1):
        if lower.endswith(_ROLL_PREFIX[:length]):
            return buf[:-length], buf[-length:], False

    return buf, "", False


def build_second_pass_messages(
    player_input: str,
    roll_results: list[RollResult],
    first_response: str,
    system_prompt: str | None,
    session_msgs: list[dict[str, Any]],
    speaker: str | None = None,
) -> list[dict[str, Any]]:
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
        + [{"role": "user", "content": attribute_input(player_input, speaker)}]
        + [{"role": "assistant", "content": placeholdered}]
        + [{"role": "user", "content": roll_message}]
    )


async def iter_llm_stream(
    llm: LLMProvider,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    cancel_event: threading.Event | None = None,
) -> AsyncIterator[str]:
    """Iterate synchronous ``llm.stream()`` off the asyncio event loop.

    Uses a 1-step pull handshake between the consumer and a daemon producer
    thread so blocking provider reads never stall interrupts while remaining
    deterministic for tests that set *cancel_event* mid-stream.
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
                llm.stream(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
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
            yield item  # type: ignore[misc]
    finally:
        stop_local.set()
        request_next.set()


PrepareTurnCallback = Callable[[str, str | None], Awaitable[PreparedTurn]]


class CommitTurnCallback(Protocol):
    """Callback signature used by :class:`TwoPhaseTurnFlow` to commit a turn."""

    async def __call__(
        self,
        player_input: str,
        dm_response: str,
        *,
        speaker: str | None = None,
        roll_results: list[RollResult] | None = None,
    ) -> Any: ...


class TwoPhaseTurnFlow:
    """Orchestrates single-pass, two-phase dice, and streaming DM turns."""

    def __init__(
        self,
        llm: LLMProvider,
        settings: Settings,
        *,
        prepare_turn: PrepareTurnCallback,
        commit_turn: CommitTurnCallback,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._prepare_turn = prepare_turn
        self._commit_turn = commit_turn
        self._pending = PendingTurnState()
        self._last_stream_interrupted = False

    @property
    def pending_state(self) -> PendingTurnState:
        """Encapsulated pending roll / deferred commit state container."""
        return self._pending

    @property
    def pending_turn(self) -> PendingRollTurn | None:
        """Currently paused phase-1 turn awaiting dice rolls, if any."""
        return self._pending.pending_roll

    @property
    def deferred_commit(self) -> DeferredTurnCommit | None:
        """Currently deferred streaming turn awaiting commit, if any."""
        return self._pending.deferred_commit

    @property
    def pending_roll_requests(self) -> list[RollRequest]:
        """Roll requests captured by the most recent paused first pass."""
        return self._pending.roll_requests

    @property
    def last_stream_interrupted(self) -> bool:
        """True if the most recent streaming call stopped early due to cancellation."""
        return self._last_stream_interrupted

    def clear(self, *, reset_interrupted: bool = False) -> None:
        """Atomically clear pending turn state (and optionally the interrupt flag)."""
        self._pending.clear()
        if reset_interrupted:
            self._last_stream_interrupted = False

    def _consume_pending_for_second_pass(
        self,
        player_input: str,
        roll_results: list[RollResult],
        speaker: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Consume cached phase-1 state and build phase-2 LLM messages."""
        pending = self._pending.take_pending_roll()
        system_prompt = pending.system_prompt if pending is not None else None
        session_msgs = list(pending.session_messages) if pending is not None else []
        first_response = pending.first_response if pending is not None else ""
        resolved_speaker = (
            speaker
            if speaker is not None
            else (pending.speaker if pending is not None else None)
        )
        messages = build_second_pass_messages(
            player_input,
            roll_results,
            first_response,
            system_prompt,
            session_msgs,
            resolved_speaker,
        )
        return messages, resolved_speaker

    async def _finalize_or_defer(
        self,
        *,
        player_input: str,
        emitted_text: str,
        speaker: str | None,
        roll_results: list[RollResult],
        defer_commit: bool,
    ) -> None:
        """Either store a deferred commit or commit the turn immediately."""
        if defer_commit:
            self._pending.set_deferred_commit(
                DeferredTurnCommit(
                    player_input=player_input,
                    emitted_text=emitted_text,
                    speaker=speaker,
                    roll_results=tuple(roll_results),
                )
            )
            return
        self._pending.clear()
        await self._commit_turn(
            player_input,
            emitted_text,
            speaker=speaker,
            roll_results=roll_results,
        )

    async def respond(self, player_input: str, speaker: str | None = None) -> str:
        """Generate a DM response, auto-rolling any requested dice tags."""
        first_response, roll_requests = await self.first_pass(player_input, speaker)
        if roll_requests:
            auto_results = [roll(req) for req in roll_requests]
            return await self.respond_with_rolls(player_input, auto_results, speaker)
        await self.finalize_no_roll_turn(player_input, first_response, speaker)
        return first_response

    async def first_pass(
        self, player_input: str, speaker: str | None = None
    ) -> tuple[str, list[RollRequest]]:
        """Execute phase 1 synchronously and cache context for phase 2."""
        prepared = await self._prepare_turn(player_input, speaker)
        first_response = self._llm.complete(
            prepared.messages,
            temperature=self._settings.dm_temperature,
            max_tokens=self._settings.max_tokens,
        )
        roll_requests = parse_roll_tags(first_response)
        self._pending.set_pending_roll(
            PendingRollTurn(
                player_input=player_input,
                first_response=first_response,
                emitted_text="",
                system_prompt=prepared.system_prompt,
                session_messages=prepared.session_messages,
                speaker=speaker,
                roll_requests=tuple(roll_requests),
            )
        )
        return first_response, roll_requests

    async def finalize_no_roll_turn(
        self, player_input: str, first_response: str, speaker: str | None = None
    ) -> None:
        """Commit a phase-1 turn that contained no dice roll requests."""
        self._pending.clear()
        await self._commit_turn(
            player_input,
            first_response,
            speaker=speaker,
            roll_results=[],
        )

    async def respond_with_rolls(
        self,
        player_input: str,
        roll_results: list[RollResult],
        speaker: str | None = None,
    ) -> str:
        """Complete a two-phase turn by narrating the supplied *roll_results*."""
        messages, resolved_speaker = self._consume_pending_for_second_pass(
            player_input, roll_results, speaker
        )
        dm_response = self._llm.complete(
            messages,
            temperature=self._settings.dm_temperature,
            max_tokens=self._settings.max_tokens,
        )
        await self._commit_turn(
            player_input,
            dm_response,
            speaker=resolved_speaker,
            roll_results=roll_results,
        )
        return dm_response

    async def cancel_pending_rolls(self, *, delivered_text: str | None = None) -> None:
        """Cancel a paused phase-1 turn awaiting rolls and commit emitted narration."""
        pending = self._pending.take_pending_roll()
        if pending is None:
            return
        emitted_text = pending.emitted_text if delivered_text is None else delivered_text
        self._last_stream_interrupted = True
        await self._commit_turn(
            pending.player_input,
            emitted_text,
            speaker=pending.speaker,
            roll_results=[],
        )

    async def commit_streamed_turn(self, *, delivered_text: str | None = None) -> None:
        """Commit a deferred streaming turn using *delivered_text* when provided."""
        deferred = self._pending.take_deferred_commit()
        if deferred is None:
            return
        text_to_record = (
            deferred.emitted_text if delivered_text is None else delivered_text
        )
        await self._commit_turn(
            deferred.player_input,
            text_to_record,
            speaker=deferred.speaker,
            roll_results=list(deferred.roll_results),
        )

    async def stream_first_pass(
        self,
        player_input: str,
        *,
        cancel_event: threading.Event | None = None,
        speaker: str | None = None,
        defer_commit: bool = False,
    ) -> AsyncIterator[str]:
        """Stream phase-1 narration, pausing before any ``[ROLL: ...]`` tag."""
        prepared = await self._prepare_turn(player_input, speaker)
        self._last_stream_interrupted = False
        self._pending.clear()

        emitted_parts: list[str] = []
        tail_parts: list[str] = []
        pending_buf = ""
        saw_roll_tag = False
        interrupted = False
        completed_loop = False
        roll_requests: list[RollRequest] = []

        try:
            async for chunk in iter_llm_stream(
                self._llm,
                prepared.messages,
                temperature=self._settings.dm_temperature,
                max_tokens=self._settings.max_tokens,
                cancel_event=cancel_event,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    interrupted = True
                    break

                if not saw_roll_tag:
                    pending_buf += chunk
                    safe, pending_buf, saw_roll_tag = split_preroll_safe(pending_buf)
                    if safe:
                        emitted_parts.append(safe)
                        yield safe
                    if saw_roll_tag:
                        tail_parts.append(pending_buf)
                        pending_buf = ""
                else:
                    tail_parts.append(chunk)

            if cancel_event is not None and cancel_event.is_set():
                interrupted = True

            completed_loop = True

            if not interrupted:
                if not saw_roll_tag:
                    if pending_buf:
                        emitted_parts.append(pending_buf)
                        yield pending_buf
                        pending_buf = ""
                else:
                    raw_first = "".join(emitted_parts) + "".join(tail_parts)
                    roll_requests = parse_roll_tags(raw_first)
                    if not roll_requests:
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
                self._pending.set_pending_roll(
                    PendingRollTurn(
                        player_input=player_input,
                        first_response=emitted_text + "".join(tail_parts),
                        emitted_text=emitted_text,
                        system_prompt=prepared.system_prompt,
                        session_messages=prepared.session_messages,
                        speaker=speaker,
                        roll_requests=tuple(roll_requests),
                    )
                )
            else:
                await self._finalize_or_defer(
                    player_input=player_input,
                    emitted_text=emitted_text,
                    speaker=speaker,
                    roll_results=[],
                    defer_commit=defer_commit,
                )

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
        messages, resolved_speaker = self._consume_pending_for_second_pass(
            player_input, roll_results, speaker
        )
        self._last_stream_interrupted = False

        emitted_parts: list[str] = []
        interrupted = False
        completed_loop = False

        try:
            async for chunk in iter_llm_stream(
                self._llm,
                messages,
                temperature=self._settings.dm_temperature,
                max_tokens=self._settings.max_tokens,
                cancel_event=cancel_event,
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
            await self._finalize_or_defer(
                player_input=player_input,
                emitted_text=emitted_text,
                speaker=resolved_speaker,
                roll_results=roll_results,
                defer_commit=defer_commit,
            )
