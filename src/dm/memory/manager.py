"""
Memory manager — composes GraphitiStore (long-term graph), SessionStore
(short-term window), and a progress pointer (spoiler guard state).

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

import asyncio
import gc
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from src.config import Settings
from src.config import settings as _default_settings

from .character_state import CharacterStateStore
from .graphiti_factory import build_graphiti_clients
from .graphiti_store import GraphitiStore
from .memo_rag import MemoRAGStore
from .raptor import RaptorTree
from .session_store import SessionStore

log = logging.getLogger(__name__)


@dataclass
class _PendingIngestion:
    """Tracks a queued or running background Graphiti ingestion task."""

    turn: int
    prev_task: Optional[asyncio.Task[None]]
    task: Optional[asyncio.Task[None]] = None
    cancelled: bool = False


@dataclass
class _RecordedTurn:
    """Metadata for a recently recorded player turn so ``/undo`` can reverse it."""

    turn: int
    player_input: str
    speaker: str | None
    episode_text: str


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
        self._graph: Optional[GraphitiStore] = None
        self._session: Optional[SessionStore] = None
        self._character_state: Optional[CharacterStateStore] = None
        self._progress: int = 0
        self._campaign_name: str = ""
        self._embedder: Optional[Any] = None  # OpenAIEmbedder, set in load()
        # Phase H — RAPTOR
        self.raptor_tree: Optional[RaptorTree] = None
        self._raptor_path: Optional[Path] = None
        # Phase I — MemoRAG
        self.memo_store: Optional[MemoRAGStore] = None
        self._memo_path: Optional[Path] = None
        # Accumulated episode texts for RAPTOR / MemoRAG (current session)
        self._episode_texts: list[str] = []
        self._prior_raptor_episodes: list[str] = []
        self._raptor_includes_current_buffer: bool = False
        self._session_number: int = 0
        self._turn_count: int = 0
        # Background ingestion / RAPTOR task chain (FIFO)
        self._bg_task: Optional[asyncio.Task[None]] = None
        self._pending_ingestions: dict[int, _PendingIngestion] = {}
        self._recorded_turns: list[_RecordedTurn] = []
        # Degraded-memory health tracking
        self._health_issues: dict[str, str] = {}
        self._unseen_warnings: list[str] = []

    # ------------------------------------------------------------------
    # Health & background task helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _short_error(exc: Exception) -> str:
        """Format *exc* concisely for player-facing degraded-memory notices."""
        msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        if len(msg) > 120:
            msg = msg[:117] + "..."
        return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__

    def _record_health_issue(self, component: str, message: str) -> None:
        """Record a degraded-memory issue, queueing a warning only when new/changed."""
        prev = self._health_issues.get(component)
        self._health_issues[component] = message
        if prev != message:
            self._unseen_warnings.append(message)

    def _clear_health_issue(self, component: str) -> None:
        """Clear a degraded-memory issue after *component* recovers."""
        self._health_issues.pop(component, None)

    @property
    def is_degraded(self) -> bool:
        """True if any memory or embedding component currently has an active failure."""
        return bool(self._health_issues)

    @property
    def health_issues(self) -> dict[str, str]:
        """Snapshot of active degraded-memory issues keyed by component name."""
        return dict(self._health_issues)

    def consume_health_warnings(self) -> list[str]:
        """Return and clear newly recorded degraded-memory warning messages."""
        warnings = list(self._unseen_warnings)
        self._unseen_warnings.clear()
        return warnings

    def health_summary(self) -> str | None:
        """Return a concise one-line summary of active memory issues, or ``None``."""
        if not self._health_issues:
            return None
        return " | ".join(self._health_issues.values())

    @property
    def has_pending_ingestion(self) -> bool:
        """True while a background ingestion or RAPTOR rebuild task is still running."""
        return self._bg_task is not None and not self._bg_task.done()

    def _enqueue_background(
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

    async def _cancel_pending_ingestion(self, turn: int) -> bool:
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

    async def flush_pending(self) -> None:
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

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    async def load(self, campaign_name: str) -> None:
        """
        Set up all memory components for *campaign_name*.

        Creates ``memory/<campaign_name>/`` if it does not exist, opens (or
        creates) the Kuzu graph database, loads the session window from disk,
        and reads the progress pointer.

        Parameters
        ----------
        campaign_name:
            The campaign folder name; used as the subdirectory name under
            ``memory_dir``.
        """
        self._campaign_name = campaign_name
        campaign_path = self._memory_dir / campaign_name
        campaign_path.mkdir(parents=True, exist_ok=True)

        # Session window
        self._session = SessionStore(
            campaign_path, window=self._settings.session_window
        )
        self._session.load()

        # Live character state overlay (never mutates character.md)
        self._character_state = CharacterStateStore(campaign_path)
        self._character_state.load()

        # Progress pointer + session number + turn counter
        progress_path = campaign_path / "progress.json"
        if progress_path.exists():
            data = json.loads(progress_path.read_text(encoding="utf-8"))
            self._progress = int(data.get("section", 0))
            self._session_number = int(data.get("session_number", 0))
            self._turn_count = int(data.get("turn", 0))

        # Phase H — load persisted RAPTOR tree
        self._raptor_path = campaign_path / "raptor_tree.json"
        if self._raptor_path.exists():
            try:
                self.raptor_tree = RaptorTree.load(self._raptor_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("RAPTOR: failed to load tree (%s); starting fresh.", exc)
        self._prior_raptor_episodes = (
            self.raptor_tree.leaf_texts() if self.raptor_tree is not None else []
        )
        self._raptor_includes_current_buffer = False

        # Phase I — load or create MemoRAG store
        self._memo_path = campaign_path / "memo_rag.json"
        if self._memo_path.exists():
            try:
                self.memo_store = MemoRAGStore.load(self._memo_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("MemoRAG: failed to load store (%s); starting fresh.", exc)
                self.memo_store = MemoRAGStore()
        else:
            self.memo_store = MemoRAGStore()

        # Graphiti knowledge graph
        db_path = campaign_path / "graphiti.kuzu"
        llm_client, embedder = build_graphiti_clients(self._settings)
        self._embedder = embedder
        self._graph = GraphitiStore(db_path, llm_client, embedder)
        await self._graph.setup()

    # ------------------------------------------------------------------
    # Turn recording
    # ------------------------------------------------------------------

    @staticmethod
    def _format_turn_episode(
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

    async def record_turn(
        self,
        player_input: str,
        dm_response: str,
        turn: int,
        speaker: str | None = None,
    ) -> None:
        """
        Persist a completed conversation turn.

        Appends both messages to the session window and ingests the attributed
        player action together with the DM response into Graphiti, RAPTOR, and
        MemoRAG episode buffers.

        Parameters
        ----------
        player_input:
            The player's raw input text.
        dm_response:
            The final DM narration (after dice substitution).
        turn:
            Monotonically increasing turn counter (used as the episode name).
        speaker:
            Optional name of the party member who acted this turn.  When
            supplied, the persisted player message is attributed as
            ``[speaker] ...`` and the episode body/source record the speaker.
        """
        assert self._session is not None, "Call load() before record_turn()"
        assert self._graph is not None, "Call load() before record_turn()"

        stored_input = f"[{speaker}] {player_input}" if speaker else player_input
        source_description = (
            f"Gameplay turn (player: {speaker})" if speaker else "Gameplay turn"
        )
        episode_text = self._format_turn_episode(player_input, dm_response, speaker)

        self._session.append("user", stored_input)
        self._session.append("assistant", dm_response)
        if episode_text:
            self._episode_texts.append(episode_text)  # Phase H/I accumulation

        if player_input.strip() != "(campaign start)":
            self._recorded_turns.append(
                _RecordedTurn(
                    turn=turn,
                    player_input=player_input,
                    speaker=speaker,
                    episode_text=episode_text,
                )
            )
            max_history = max(self._settings.session_window, 20)
            if len(self._recorded_turns) > max_history:
                self._recorded_turns = self._recorded_turns[-max_history:]

        if turn > self._turn_count:
            self._turn_count = turn
        self._save_progress_metadata()

        graph = self._graph
        campaign_name = self._campaign_name
        self._enqueue_background(
            lambda: self._ingest_episode(
                graph=graph,
                turn=turn,
                dm_response=episode_text or dm_response,
                source_description=source_description,
                campaign_name=campaign_name,
            ),
            turn=turn,
        )
        # Let fast/mocked coroutines start (and finish if non-blocking) on this tick
        # while allowing slow Graphiti extraction to continue in the background.
        await asyncio.sleep(0)

    async def _ingest_episode(
        self,
        *,
        graph: GraphitiStore,
        turn: int,
        dm_response: str,
        source_description: str,
        campaign_name: str,
    ) -> None:
        """Ingest one DM response into Graphiti and track health status."""
        try:
            await graph.add_episode(
                name=f"turn_{turn}",
                content=dm_response,
                source_description=source_description,
                turn=turn,
                group_id=campaign_name,
            )
            self._clear_health_issue("graph_ingest")
        except Exception as exc:  # noqa: BLE001
            log.warning("Graph memory add_episode failed (%s); skipping.", exc)
            self._record_health_issue(
                "graph_ingest",
                f"Graph memory ingestion failed ({self._short_error(exc)}); long-term recall may be incomplete.",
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
        """
        Retrieve the most relevant remembered facts for the current turn.

        Parameters
        ----------
        current_text:
            The player's latest input (or a summary of the current scene),
            used as the search query against the knowledge graph.
        group_id:
            Campaign identifier (passed through to ``GraphitiStore.search``).
        num_results:
            Maximum number of graph fact edges to retrieve.  Phase G passes
            a per-NarrativeState value via ``RetrievalConfig.graph_results``.

        Returns
        -------
        str
            A Markdown context block for injection into the system prompt, or
            ``""`` if the graph is empty or no relevant facts were found.
        """
        assert self._graph is not None, "Call load() before get_context()"
        await self.flush_pending()

        query = current_text
        raptor_context = ""

        # Phase I: MemoRAG — augment query with distilled session clues
        if (
            self.memo_store is not None
            and self.memo_store.clues
            and self._embedder is not None
        ):
            try:
                q_emb = (await self.embed([current_text]))[0]
                query = self.memo_store.augment_query(
                    current_text, q_emb, top_k=self._settings.memorag_top_k
                )
                # Phase H: RAPTOR — reuse the same query embedding
                if self.raptor_tree is not None:
                    nodes = self.raptor_tree.search(
                        q_emb, top_k=self._settings.raptor_top_k_retrieval
                    )
                    raptor_context = "\n".join(n.text for n in nodes)
            except Exception as exc:  # noqa: BLE001
                log.warning("RAPTOR/MemoRAG context failed (%s); skipping.", exc)
        elif self.raptor_tree is not None and self._embedder is not None:
            try:
                q_emb = (await self.embed([current_text]))[0]
                nodes = self.raptor_tree.search(
                    q_emb, top_k=self._settings.raptor_top_k_retrieval
                )
                raptor_context = "\n".join(n.text for n in nodes)
            except Exception as exc:  # noqa: BLE001
                log.warning("RAPTOR context failed (%s); skipping.", exc)

        try:
            graph_context = await self._graph.search(query, group_id, num_results=num_results)
            self._clear_health_issue("graph_search")
        except Exception as exc:  # noqa: BLE001
            log.warning("Graph memory search failed (%s); skipping.", exc)
            self._record_health_issue(
                "graph_search",
                f"Graph memory search failed ({self._short_error(exc)}); using recent session only.",
            )
            graph_context = ""

        parts = [p for p in [raptor_context, graph_context] if p]
        return "\n\n---\n\n".join(parts) if parts else ""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed *texts* using the configured embedding server.

        Used by context_builder to obtain query embeddings for hierarchical
        campaign index retrieval (Phase C).

        Parameters
        ----------
        texts:
            One or more strings to embed.

        Returns
        -------
        list[list[float]]
            One float vector per input string.
        """
        assert self._embedder is not None, "Call load() before embed()"
        try:
            vectors = await self._embedder.create(texts)
            self._clear_health_issue("embeddings")
            return vectors
        except Exception as exc:
            self._record_health_issue(
                "embeddings",
                f"Embedding server unavailable ({self._short_error(exc)}); semantic retrieval is degraded.",
            )
            raise

    def session_messages(self) -> list[dict]:
        """
        Return the current short-term session window as a list of messages.

        Returns
        -------
        list[dict]
            List of ``{"role": ..., "content": ...}`` dicts representing the
            last N messages (bounded by ``SESSION_WINDOW``).
        """
        assert self._session is not None, "Call load() before session_messages()"
        return self._session.messages()

    # ------------------------------------------------------------------
    # Progress pointer
    # ------------------------------------------------------------------

    def _save_progress_metadata(self) -> None:
        """Persist scene progress, session number, and turn counter to ``progress.json``."""
        if not self._campaign_name:
            return
        progress_path = self._memory_dir / self._campaign_name / "progress.json"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            json.dumps(
                {
                    "section": self._progress,
                    "session_number": self._session_number,
                    "turn": self._turn_count,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def advance_progress(self, to_section: int) -> None:
        """
        Advance the spoiler-guard progress pointer to *to_section*.

        The pointer is monotonically increasing: calling this with a value
        less than or equal to the current progress is a no-op.

        Parameters
        ----------
        to_section:
            The scene/section index the player has now reached.
        """
        if to_section <= self._progress:
            return
        self._progress = to_section
        self._save_progress_metadata()

    @property
    def campaign_progress(self) -> int:
        """Current scene/section index (0 = before the adventure begins)."""
        return self._progress

    @property
    def turn_count(self) -> int:
        """Highest persisted turn number for this campaign."""
        return self._turn_count

    @property
    def character_state(self) -> Optional[CharacterStateStore]:
        """Live character state overlay store for the loaded campaign."""
        return self._character_state

    # ------------------------------------------------------------------
    # Phase H — RAPTOR
    # ------------------------------------------------------------------

    async def rebuild_raptor(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
    ) -> None:
        """Rebuild the RAPTOR tree from all episode texts accumulated this session.

        Saves the resulting tree to disk.  No-op when there are no episodes or
        RAPTOR is disabled via :attr:`~src.config.Settings.raptor_enabled`.
        """
        if not self._episode_texts or not self._settings.raptor_enabled:
            return
        if self._embedder is None:
            log.warning("RAPTOR: embedder not ready; skipping rebuild.")
            return

        if (
            not self._prior_raptor_episodes
            and self.raptor_tree is not None
            and not self._raptor_includes_current_buffer
        ):
            self._prior_raptor_episodes = self.raptor_tree.leaf_texts()

        all_episodes = self._prior_raptor_episodes + self._episode_texts
        log.info("RAPTOR: rebuilding tree from %d episodes.", len(all_episodes))
        self.raptor_tree = await RaptorTree.build(
            episodes=all_episodes,
            embed_fn=self.embed,
            summarise_fn=llm_fn,
            max_clusters=self._settings.raptor_max_clusters,
        )
        self._raptor_includes_current_buffer = True
        if self._raptor_path is not None:
            self.raptor_tree.save(self._raptor_path)
        log.info("RAPTOR: rebuild complete (%d nodes).", len(self.raptor_tree.nodes))

    def schedule_raptor_rebuild(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
    ) -> None:
        """Schedule a RAPTOR tree rebuild on the background memory task queue."""
        if not self._episode_texts or not self._settings.raptor_enabled:
            return

        async def _run() -> None:
            try:
                await self.rebuild_raptor(llm_fn)
                self._clear_health_issue("raptor")
            except Exception as exc:  # noqa: BLE001
                log.warning("RAPTOR background rebuild failed: %s", exc)
                self._record_health_issue(
                    "raptor",
                    f"RAPTOR summary rebuild failed ({self._short_error(exc)}).",
                )

        self._enqueue_background(_run)

    # ------------------------------------------------------------------
    # Phase I — MemoRAG
    # ------------------------------------------------------------------

    async def end_of_session(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
    ) -> None:
        """Generate MemoRAG clues and rebuild the RAPTOR tree at session end.

        Always awaits any in-flight background ingestion first so clean
        shutdown never drops pending graph updates.  Clears the processed
        episode buffer after completion so repeated calls without new turns
        are idempotent.
        """
        await self.flush_pending()

        if not self._episode_texts:
            return

        self._session_number += 1

        # Generate and persist MemoRAG clues from newly completed turns only
        if self._settings.memorag_enabled and self.memo_store is not None:
            await self.memo_store.add_clues(
                self._episode_texts,
                self._session_number,
                embed_fn=self.embed,
                summarise_fn=llm_fn,
                clues_per_session=self._settings.memorag_clues_per_session,
            )
            if self._memo_path is not None:
                self.memo_store.save(self._memo_path)

        # Rebuild RAPTOR tree (retaining prior session leaves)
        await self.rebuild_raptor(llm_fn)

        # Fold processed episodes into prior history only when RAPTOR rebuilt
        # with them; always clear _episode_texts so repeated end_of_session()
        # calls without new turns stay idempotent.
        if self._raptor_includes_current_buffer:
            self._prior_raptor_episodes.extend(self._episode_texts)
        self._episode_texts.clear()
        self._raptor_includes_current_buffer = False

        # Persist updated metadata (section, session_number, turn)
        self._save_progress_metadata()

    # ------------------------------------------------------------------
    # Resets
    # ------------------------------------------------------------------

    async def undo_last_turn(self) -> dict | None:
        """Pop the last player+DM exchange and cancel any pending Graphiti ingestion.

        Returns a metadata dict describing the removed turn, or ``None`` if
        there is no reversible turn in the session window.
        """
        assert self._session is not None, "Call load() before undo_last_turn()"
        popped = self._session.pop_last_turn()
        if popped is None:
            return None

        user_msg, assistant_msg = popped
        recorded = self._recorded_turns.pop() if self._recorded_turns else None
        if recorded is not None:
            ingestion_cancelled = await self._cancel_pending_ingestion(recorded.turn)
            if (
                recorded.episode_text
                and self._episode_texts
                and self._episode_texts[-1] == recorded.episode_text
            ):
                self._episode_texts.pop()
            if self._turn_count == recorded.turn:
                self._turn_count = max(0, self._turn_count - 1)
                self._save_progress_metadata()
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

    def reset_session(self) -> None:
        """Clear the short-term session window.

        The knowledge graph is preserved.  Use this for the ``/reset`` CLI
        command.
        """
        assert self._session is not None, "Call load() before reset_session()"
        self._session.clear()
        self._recorded_turns.clear()

    async def full_reset(self) -> None:
        """Wipe both the session window and the Kuzu knowledge graph.

        Drops and recreates the Kuzu database (supporting both Kuzu 0.11+
        single-file databases with companion ``.wal``/``.shadow``/``.lock``
        sidecar files and legacy directory-backed storage), then reinitialises
        the graph.  Use this for the ``/fullreset`` CLI command.

        .. note::
            On Windows, the Kuzu file connection is released by the garbage
            collector (``KuzuDriver.close()`` is a no-op).  ``gc.collect()``
            is called before deletion, but file locks may occasionally persist
            on heavily loaded systems.  If deletion raises a
            ``PermissionError``, retry after a short delay or restart the
            process.
        """
        await self.flush_pending()
        self.reset_session()
        self._pending_ingestions.clear()
        self._episode_texts = []
        self._prior_raptor_episodes = []
        self._raptor_includes_current_buffer = False
        self._progress = 0
        self._session_number = 0
        self._turn_count = 0
        self._health_issues.clear()
        self._unseen_warnings.clear()

        if self._graph is not None:
            await self._graph.close()
            self._graph = None

        db_path = self._memory_dir / self._campaign_name / "graphiti.kuzu"
        gc.collect()  # encourage GC to release Kuzu file handles
        if db_path.exists():
            if db_path.is_dir():
                shutil.rmtree(db_path)
            else:
                db_path.unlink()
        for suffix in (".wal", ".shadow", ".lock"):
            sidecar = db_path.with_name(f"{db_path.name}{suffix}")
            if sidecar.exists():
                sidecar.unlink()

        # Clear RAPTOR, MemoRAG, progress metadata, and campaign chunk/index caches
        self.raptor_tree = None
        self.memo_store = MemoRAGStore()
        if self._raptor_path is not None and self._raptor_path.exists():
            self._raptor_path.unlink()
        if self._memo_path is not None and self._memo_path.exists():
            self._memo_path.unlink()
        campaign_dir = self._memory_dir / self._campaign_name
        progress_path = campaign_dir / "progress.json"
        if progress_path.exists():
            progress_path.unlink()
        for cache_name in ("campaign_chunks.pkl", "campaign_index.pkl"):
            cache_file = campaign_dir / cache_name
            if cache_file.exists():
                cache_file.unlink()

        # Clear live character state overlay (without touching character.md)
        if self._character_state is not None:
            self._character_state.clear()
        else:
            state_file = campaign_dir / "character_state.json"
            if state_file.exists():
                state_file.unlink()

        llm_client, embedder = build_graphiti_clients(self._settings)
        self._graph = GraphitiStore(db_path, llm_client, embedder)
        await self._graph.setup()

    # ------------------------------------------------------------------
    # Entity inspection (used by CLI /journal and /graph commands)
    # ------------------------------------------------------------------

    async def get_entities(self) -> list[dict]:
        """Return all stored Entity nodes for the ``/journal`` command."""
        assert self._graph is not None, "Call load() before get_entities()"
        await self.flush_pending()
        try:
            entities = await self._graph.get_entities()
            self._clear_health_issue("graph_search")
            return entities
        except Exception as exc:  # noqa: BLE001
            log.warning("Graph entity listing failed (%s); returning empty list.", exc)
            self._record_health_issue(
                "graph_search",
                f"Graph memory search failed ({self._short_error(exc)}); using recent session only.",
            )
            return []

    async def search_entity(self, name: str) -> list[dict]:
        """Return edges related to *name* for the ``/graph`` command."""
        assert self._graph is not None, "Call load() before search_entity()"
        await self.flush_pending()
        try:
            results = await self._graph.search_entity(name)
            self._clear_health_issue("graph_search")
            return results
        except Exception as exc:  # noqa: BLE001
            log.warning("Graph entity search failed (%s); returning empty list.", exc)
            self._record_health_issue(
                "graph_search",
                f"Graph memory search failed ({self._short_error(exc)}); using recent session only.",
            )
            return []
