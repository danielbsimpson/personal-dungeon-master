"""Turn formatting, FIFO background ingestion queue, and turn undo support."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .graphiti_store import GraphitiStore
from .health import MemoryHealthTracker
from .session_store import SessionStore

log = logging.getLogger(__name__)


@dataclass
class _PendingIngestion:
    """Tracks a queued or running background Graphiti ingestion task."""

    turn: int
    prev_task: asyncio.Task[None] | None
    task: asyncio.Task[None] | None = None
    cancelled: bool = False


@dataclass
class _RecordedTurn:
    """Metadata for a recently recorded player turn so ``/undo`` can reverse it."""

    turn: int
    player_input: str
    speaker: str | None
    episode_text: str


def format_turn_episode(
    player_input: str,
    dm_response: str,
    speaker: str | None = None,
) -> str:
    """Combine attributed player action and DM narration into one episode body."""
    player_clean = player_input.strip()
    dm_clean = dm_response.strip()
    if player_clean and player_clean != "(campaign start)":
        label = f"Player ({speaker})" if speaker else "Player"
        parts = [f"{label}: {player_clean}"]
        if dm_clean:
            parts.append(f"DM: {dm_clean}")
        return "\n\n".join(parts)
    return dm_clean


class MemoryIngestion:
    """Serializes background Graphiti ingestion and tracks reversible turns."""

    def __init__(self, health: MemoryHealthTracker) -> None:
        self._health = health
        self._bg_task: asyncio.Task[None] | None = None
        self._pending_ingestions: dict[int, _PendingIngestion] = {}
        self._recorded_turns: list[_RecordedTurn] = []

    @property
    def has_pending(self) -> bool:
        """True while a background ingestion or RAPTOR rebuild task is still running."""
        return self._bg_task is not None and not self._bg_task.done()

    def enqueue(
        self,
        coro_factory: Callable[[], Awaitable[None]],
        *,
        turn: int | None = None,
    ) -> asyncio.Task[None]:
        """Schedule *coro_factory* behind any previous background memory task (FIFO)."""
        prev = self._bg_task
        entry = (
            _PendingIngestion(turn=turn, prev_task=prev)
            if turn is not None
            else None
        )

        async def _runner() -> None:
            if prev is not None:
                try:
                    await prev
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            if entry is not None and entry.cancelled:
                if self._pending_ingestions.get(entry.turn) is entry:
                    self._pending_ingestions.pop(entry.turn, None)
                return
            try:
                await coro_factory()
            except asyncio.CancelledError:
                if entry is not None and entry.cancelled:
                    return
                raise
            finally:
                if entry is not None and self._pending_ingestions.get(entry.turn) is entry:
                    self._pending_ingestions.pop(entry.turn, None)

        task = asyncio.create_task(_runner())
        if entry is not None:
            entry.task = task
            self._pending_ingestions[entry.turn] = entry
        self._bg_task = task
        return task

    async def cancel_turn(self, turn: int) -> bool:
        """Cancel or skip pending background Graphiti ingestion for *turn*."""
        entry = self._pending_ingestions.pop(turn, None)
        if entry is None:
            return False
        entry.cancelled = True
        task = entry.task
        if task is None or task.done():
            return False
        if entry.prev_task is None or entry.prev_task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        return True

    async def flush(self) -> None:
        """Await any in-flight background ingestion or RAPTOR rebuild tasks."""
        while self._bg_task is not None:
            task = self._bg_task
            try:
                await task
            except asyncio.CancelledError:
                pass
            finally:
                if self._bg_task is task:
                    self._bg_task = None

    async def ingest_episode(
        self,
        *,
        graph: GraphitiStore,
        turn: int,
        content: str,
        source_description: str,
    ) -> None:
        """Ingest one episode into Graphiti and track health status."""
        try:
            await graph.add_episode(
                name=f"turn_{turn}",
                content=content,
                source_description=source_description,
            )
            self._health.clear_issue("graph_ingest")
        except Exception as exc:  # noqa: BLE001
            log.warning("Graph memory add_episode failed (%s); skipping.", exc)
            self._health.record_issue(
                "graph_ingest",
                f"Graph memory ingestion failed ({self._health.format_error(exc)}); "
                "long-term recall may be incomplete.",
            )

    async def record_turn(
        self,
        *,
        session: SessionStore,
        graph: GraphitiStore,
        player_input: str,
        dm_response: str,
        turn: int,
        speaker: str | None = None,
        session_window: int = 20,
        on_episode: Callable[[str], None] | None = None,
        on_before_enqueue: Callable[[], None] | None = None,
    ) -> str:
        """Append the turn to *session*, notify callbacks, and enqueue ingestion."""
        stored_input = f"[{speaker}] {player_input}" if speaker else player_input
        source_description = (
            f"Gameplay turn (player: {speaker})" if speaker else "Gameplay turn"
        )
        episode_text = format_turn_episode(player_input, dm_response, speaker)

        session.append("user", stored_input)
        session.append("assistant", dm_response)
        if episode_text and on_episode is not None:
            on_episode(episode_text)

        if player_input.strip() != "(campaign start)":
            self._recorded_turns.append(
                _RecordedTurn(
                    turn=turn,
                    player_input=player_input,
                    speaker=speaker,
                    episode_text=episode_text,
                )
            )
            max_history = max(session_window, 20)
            if len(self._recorded_turns) > max_history:
                self._recorded_turns = self._recorded_turns[-max_history:]

        if on_before_enqueue is not None:
            on_before_enqueue()

        self.enqueue(
            lambda: self.ingest_episode(
                graph=graph,
                turn=turn,
                content=episode_text or dm_response,
                source_description=source_description,
            ),
            turn=turn,
        )
        # Let fast/mocked coroutines start (and finish if non-blocking) on this tick
        # while allowing slow Graphiti extraction to continue in the background.
        await asyncio.sleep(0)
        return episode_text

    async def undo_last_turn(
        self,
        *,
        session: SessionStore,
        on_undo_episode: Callable[[str], None] | None = None,
    ) -> dict[str, Any] | None:
        """Pop the last player+DM exchange and cancel any pending ingestion."""
        popped = session.pop_last_turn()
        if popped is None:
            return None

        user_msg, assistant_msg = popped
        recorded = self._recorded_turns.pop() if self._recorded_turns else None
        if recorded is not None:
            ingestion_cancelled = await self.cancel_turn(recorded.turn)
            if recorded.episode_text and on_undo_episode is not None:
                on_undo_episode(recorded.episode_text)
            return {
                "player_input": recorded.player_input,
                "speaker": recorded.speaker,
                "dm_response": assistant_msg.get("content", ""),
                "turn": recorded.turn,
                "ingestion_cancelled": ingestion_cancelled,
            }

        return {
            "player_input": user_msg.get("content", ""),
            "speaker": None,
            "dm_response": assistant_msg.get("content", ""),
            "turn": None,
            "ingestion_cancelled": False,
        }

    def clear_history(self) -> None:
        """Forget recorded turn metadata without clearing queued ingestions."""
        self._recorded_turns.clear()

    def reset(self) -> None:
        """Clear recorded turn metadata and pending ingestion tracking."""
        self._recorded_turns.clear()
        self._pending_ingestions.clear()
