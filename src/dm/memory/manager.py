"""
Memory manager — public facade composing health tracking, background ingestion,
retrieval/summary maintenance, and campaign lifecycle/reset collaborators.

Usage
-----
    manager = MemoryManager(memory_dir=settings.memory_dir, settings=settings)
    await manager.load("example-campaign")

    # After each DM turn:
    await manager.record_turn(player_input, dm_response, turn=n)

    # Before building the system prompt:
    ctx = await manager.get_context(current_input, group_id="example-campaign")

    # Advance the spoiler guard after the player reaches a new scene:
    manager.advance_progress(to_section=2)

    # Player-triggered resets via /reset and /fullreset CLI commands:
    manager.reset_session()
    await manager.full_reset()
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from src.config import Settings
from src.config import settings as _default_settings

from .character_state import CharacterStateStore
from .graphiti_factory import build_graphiti_clients
from .graphiti_store import GraphitiStore
from .health import MemoryHealthTracker
from .ingestion import MemoryIngestion
from .lifecycle import MemoryLifecycle
from .memo_rag import MemoRAGStore
from .raptor import RaptorTree
from .retrieval import MemoryRetrieval
from .session_store import SessionStore


class MemoryManager:
    """Orchestrates long-term graph memory, short-term session window, and
    the campaign progress pointer."""

    def __init__(
        self,
        memory_dir: Path,
        settings: Optional[Settings] = None,
    ) -> None:
        self._settings: Settings = settings or _default_settings
        self._memory_dir = memory_dir
        self._health = MemoryHealthTracker()
        self._ingestion = MemoryIngestion(self._health)
        self._retrieval = MemoryRetrieval(self._health)
        self._lifecycle = MemoryLifecycle(memory_dir)

    def _create_graph_backend(
        self, db_path: Path, settings: Settings
    ) -> tuple[GraphitiStore, Any]:
        """Construct the Graphiti store and embedder using module-level factories."""
        llm_client, embedder = build_graphiti_clients(settings)
        return GraphitiStore(db_path, llm_client, embedder), embedder

    # ------------------------------------------------------------------
    # Public configuration & collaborator state properties
    # ------------------------------------------------------------------

    @property
    def settings(self) -> Settings:
        """Active runtime settings for this memory manager."""
        return self._settings

    @property
    def raptor_tree(self) -> Optional[RaptorTree]:
        """Active RAPTOR summary tree for the loaded campaign."""
        return self._retrieval.raptor_tree

    @raptor_tree.setter
    def raptor_tree(self, value: Optional[RaptorTree]) -> None:
        self._retrieval.raptor_tree = value

    @property
    def memo_store(self) -> Optional[MemoRAGStore]:
        """Active MemoRAG clue store for the loaded campaign."""
        return self._retrieval.memo_store

    @memo_store.setter
    def memo_store(self, value: Optional[MemoRAGStore]) -> None:
        self._retrieval.memo_store = value

    # Compatibility accessors forwarding directly to collaborator state
    # (single source of truth; no duplicate fields on the facade).

    @property
    def _campaign_name(self) -> str:
        return self._lifecycle.campaign_name

    @_campaign_name.setter
    def _campaign_name(self, value: str) -> None:
        self._lifecycle.campaign_name = value

    @property
    def _progress(self) -> int:
        return self._lifecycle.progress

    @_progress.setter
    def _progress(self, value: int) -> None:
        self._lifecycle.progress = value

    @property
    def _session_number(self) -> int:
        return self._lifecycle.session_number

    @_session_number.setter
    def _session_number(self, value: int) -> None:
        self._lifecycle.session_number = value

    @property
    def _session(self) -> Optional[SessionStore]:
        return self._lifecycle.session

    @_session.setter
    def _session(self, value: Optional[SessionStore]) -> None:
        self._lifecycle.session = value

    @property
    def _character_state(self) -> Optional[CharacterStateStore]:
        return self._lifecycle.character_state

    @_character_state.setter
    def _character_state(self, value: Optional[CharacterStateStore]) -> None:
        self._lifecycle.character_state = value

    @property
    def _graph(self) -> Optional[GraphitiStore]:
        return self._lifecycle.graph

    @_graph.setter
    def _graph(self, value: Optional[GraphitiStore]) -> None:
        self._lifecycle.graph = value

    @property
    def _embedder(self) -> Optional[Any]:
        return self._retrieval.embedder

    @_embedder.setter
    def _embedder(self, value: Optional[Any]) -> None:
        self._retrieval.embedder = value

    @property
    def _raptor_path(self) -> Optional[Path]:
        return self._retrieval.raptor_path

    @_raptor_path.setter
    def _raptor_path(self, value: Optional[Path]) -> None:
        self._retrieval.raptor_path = value

    @property
    def _memo_path(self) -> Optional[Path]:
        return self._retrieval.memo_path

    @_memo_path.setter
    def _memo_path(self, value: Optional[Path]) -> None:
        self._retrieval.memo_path = value

    @property
    def _episode_texts(self) -> list[str]:
        return self._retrieval.episode_texts

    @_episode_texts.setter
    def _episode_texts(self, value: list[str]) -> None:
        self._retrieval.episode_texts = value

    # ------------------------------------------------------------------
    # Health & background task status
    # ------------------------------------------------------------------

    @property
    def is_degraded(self) -> bool:
        """True if any memory or embedding component currently has an active failure."""
        return self._health.is_degraded

    @property
    def health_issues(self) -> dict[str, str]:
        """Snapshot of active degraded-memory issues keyed by component name."""
        return self._health.issues

    def consume_health_warnings(self) -> list[str]:
        """Return and clear newly recorded degraded-memory warning messages."""
        return self._health.consume_warnings()

    def health_summary(self) -> str | None:
        """Return a concise one-line summary of active memory issues, or ``None``."""
        return self._health.summary()

    @property
    def has_pending_ingestion(self) -> bool:
        """True while a background ingestion or RAPTOR rebuild task is still running."""
        return self._ingestion.has_pending

    async def flush_pending(self) -> None:
        """Await any in-flight background ingestion or RAPTOR rebuild tasks."""
        await self._ingestion.flush()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    async def load(self, campaign_name: str) -> None:
        """Set up all memory components for *campaign_name*."""
        await self._lifecycle.load(
            campaign_name,
            settings=self._settings,
            retrieval=self._retrieval,
            graph_factory=self._create_graph_backend,
        )

    # ------------------------------------------------------------------
    # Turn recording
    # ------------------------------------------------------------------

    async def record_turn(
        self,
        player_input: str,
        dm_response: str,
        turn: int,
        speaker: str | None = None,
    ) -> None:
        """Persist a completed turn and enqueue background Graphiti ingestion."""
        assert self._lifecycle.session is not None, "Call load() before record_turn()"
        assert self._lifecycle.graph is not None, "Call load() before record_turn()"

        await self._ingestion.record_turn(
            session=self._lifecycle.session,
            graph=self._lifecycle.graph,
            player_input=player_input,
            dm_response=dm_response,
            turn=turn,
            speaker=speaker,
            session_window=self._settings.session_window,
            on_episode=self._retrieval.record_episode,
            on_before_enqueue=lambda: self._lifecycle.record_turn_number(turn),
        )

    # ------------------------------------------------------------------
    # Context retrieval
    # ------------------------------------------------------------------

    async def get_context(
        self,
        current_text: str,
        group_id: str,
        num_results: int = 10,
    ) -> str:
        """Retrieve the most relevant remembered facts for the current turn."""
        del group_id  # Kuzu isolation is per campaign database file
        assert self._lifecycle.graph is not None, "Call load() before get_context()"
        await self._ingestion.flush()
        return await self._retrieval.get_context(
            graph=self._lifecycle.graph,
            current_text=current_text,
            settings=self._settings,
            num_results=num_results,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* using the configured embedding server."""
        return await self._retrieval.embed(texts)

    def session_messages(self) -> list[dict]:
        """Return the current short-term session window as a list of messages."""
        assert self._lifecycle.session is not None, "Call load() before session_messages()"
        return self._lifecycle.session.messages()

    # ------------------------------------------------------------------
    # Progress pointer & state accessors
    # ------------------------------------------------------------------

    def advance_progress(self, to_section: int) -> None:
        """Advance the spoiler-guard progress pointer to *to_section*."""
        self._lifecycle.advance_progress(to_section)

    @property
    def campaign_progress(self) -> int:
        """Current scene/section index (0 = before the adventure begins)."""
        return self._lifecycle.progress

    @property
    def turn_count(self) -> int:
        """Highest persisted turn number for this campaign."""
        return self._lifecycle.turn_count

    @property
    def character_state(self) -> Optional[CharacterStateStore]:
        """Live character state overlay store for the loaded campaign."""
        return self._lifecycle.character_state

    # ------------------------------------------------------------------
    # Phase H — RAPTOR & Phase I — MemoRAG
    # ------------------------------------------------------------------

    async def rebuild_raptor(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
    ) -> None:
        """Rebuild the RAPTOR tree from all episode texts accumulated this session."""
        await self._retrieval.rebuild_raptor(llm_fn, settings=self._settings)

    def schedule_raptor_rebuild(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
    ) -> None:
        """Schedule a RAPTOR tree rebuild on the background memory task queue."""
        self._retrieval.schedule_raptor_rebuild(
            llm_fn,
            settings=self._settings,
            enqueue=self._ingestion.enqueue,
        )

    async def end_of_session(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
    ) -> None:
        """Flush pending ingestion, generate MemoRAG clues, and rebuild RAPTOR."""
        await self._ingestion.flush()
        if not self._retrieval.has_pending_episodes:
            return

        session_number = self._lifecycle.increment_session()
        await self._retrieval.finalize_session(
            llm_fn,
            settings=self._settings,
            session_number=session_number,
        )
        self._lifecycle.save_progress_metadata()

    # ------------------------------------------------------------------
    # Resets
    # ------------------------------------------------------------------

    async def undo_last_turn(self) -> dict | None:
        """Pop the last player+DM exchange and cancel any pending Graphiti ingestion."""
        assert self._lifecycle.session is not None, "Call load() before undo_last_turn()"
        undone = await self._ingestion.undo_last_turn(
            session=self._lifecycle.session,
            on_undo_episode=self._retrieval.pop_last_episode,
        )
        if undone is not None and undone["turn"] is not None:
            self._lifecycle.rollback_turn_number(undone["turn"])
        return undone

    def reset_session(self) -> None:
        """Clear the short-term session window while preserving the graph."""
        self._lifecycle.reset_session()
        self._ingestion.clear_history()

    async def full_reset(self) -> None:
        """Wipe both the session window, graph, summaries, metadata, and caches."""
        await self._lifecycle.full_reset(
            settings=self._settings,
            ingestion=self._ingestion,
            retrieval=self._retrieval,
            health=self._health,
            graph_factory=self._create_graph_backend,
        )

    # ------------------------------------------------------------------
    # Entity inspection (used by CLI /journal and /graph commands)
    # ------------------------------------------------------------------

    async def get_entities(self) -> list[dict]:
        """Return all stored Entity nodes for the ``/journal`` command."""
        assert self._lifecycle.graph is not None, "Call load() before get_entities()"
        await self._ingestion.flush()
        return await self._retrieval.get_entities(self._lifecycle.graph)

    async def search_entity(self, name: str) -> list[dict]:
        """Return edges related to *name* for the ``/graph`` command."""
        assert self._lifecycle.graph is not None, "Call load() before search_entity()"
        await self._ingestion.flush()
        return await self._retrieval.search_entity(self._lifecycle.graph, name)
