"""Embeddings, graph/entity retrieval, RAPTOR tree, and MemoRAG maintenance."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable

from src.config import Settings

from .graphiti_store import GraphitiStore
from .health import MemoryHealthTracker
from .memo_rag import MemoRAGStore
from .raptor import RaptorTree

log = logging.getLogger(__name__)


class MemoryRetrieval:
    """Handles embedding calls, context assembly, RAPTOR summaries, and MemoRAG clues."""

    def __init__(self, health: MemoryHealthTracker) -> None:
        self._health = health
        self.embedder: Any = None
        self.raptor_tree: RaptorTree | None = None
        self.raptor_path: Path | None = None
        self.memo_store: MemoRAGStore | None = None
        self.memo_path: Path | None = None
        self.episode_texts: list[str] = []
        self.prior_raptor_episodes: list[str] = []
        self.raptor_includes_current_buffer: bool = False

    @property
    def has_pending_episodes(self) -> bool:
        """True when current-session episode text awaits end-of-session processing."""
        return bool(self.episode_texts)

    def load_stores(self, campaign_path: Path) -> None:
        """Load persisted RAPTOR tree and MemoRAG clue store from *campaign_path*."""
        self.raptor_path = campaign_path / "raptor_tree.json"
        self.raptor_tree = None
        if self.raptor_path.exists():
            try:
                self.raptor_tree = RaptorTree.load(self.raptor_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("RAPTOR: failed to load tree (%s); starting fresh.", exc)
        self.prior_raptor_episodes = (
            self.raptor_tree.leaf_texts() if self.raptor_tree is not None else []
        )
        self.raptor_includes_current_buffer = False

        self.memo_path = campaign_path / "memo_rag.json"
        if self.memo_path.exists():
            try:
                self.memo_store = MemoRAGStore.load(self.memo_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("MemoRAG: failed to load store (%s); starting fresh.", exc)
                self.memo_store = MemoRAGStore()
        else:
            self.memo_store = MemoRAGStore()

        self.episode_texts = []

    def record_episode(self, episode_text: str) -> None:
        """Buffer an episode text for RAPTOR / MemoRAG processing."""
        if episode_text:
            self.episode_texts.append(episode_text)

    def pop_last_episode(self, episode_text: str) -> None:
        """Remove *episode_text* if it matches the tail of the current buffer."""
        if (
            episode_text
            and self.episode_texts
            and self.episode_texts[-1] == episode_text
        ):
            self.episode_texts.pop()

    def _record_graph_search_error(self, exc: Exception) -> None:
        self._health.record_issue(
            "graph_search",
            f"Graph memory search failed ({self._health.format_error(exc)}); "
            "using recent session only.",
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* using the configured embedding server."""
        assert self.embedder is not None, "Call load() before embed()"
        try:
            vectors = await self.embedder.create(texts)
            self._health.clear_issue("embeddings")
            return vectors
        except Exception as exc:
            self._health.record_issue(
                "embeddings",
                f"Embedding server unavailable ({self._health.format_error(exc)}); "
                "semantic retrieval is degraded.",
            )
            raise

    async def get_context(
        self,
        *,
        graph: GraphitiStore,
        current_text: str,
        settings: Settings,
        num_results: int = 10,
    ) -> str:
        """Retrieve relevant RAPTOR summaries and graph facts for *current_text*."""
        query = current_text
        raptor_context = ""
        has_memo = self.memo_store is not None and bool(self.memo_store.clues)
        has_raptor = self.raptor_tree is not None

        if (has_memo or has_raptor) and self.embedder is not None:
            try:
                q_emb = (await self.embed([current_text]))[0]
                if has_memo and self.memo_store is not None:
                    query = self.memo_store.augment_query(
                        current_text, q_emb, top_k=settings.memorag_top_k
                    )
                if has_raptor and self.raptor_tree is not None:
                    nodes = self.raptor_tree.search(
                        q_emb, top_k=settings.raptor_top_k_retrieval
                    )
                    raptor_context = "\n".join(n.text for n in nodes)
            except Exception as exc:  # noqa: BLE001
                log.warning("RAPTOR/MemoRAG context failed (%s); skipping.", exc)

        try:
            graph_context = await graph.search(query, num_results=num_results)
            self._health.clear_issue("graph_search")
        except Exception as exc:  # noqa: BLE001
            log.warning("Graph memory search failed (%s); skipping.", exc)
            self._record_graph_search_error(exc)
            graph_context = ""

        parts = [p for p in [raptor_context, graph_context] if p]
        return "\n\n---\n\n".join(parts) if parts else ""

    async def _run_graph_list_query(
        self,
        op_name: str,
        query_fn: Callable[[], Awaitable[list[dict]]],
    ) -> list[dict]:
        """Run a graph listing/search query with shared health tracking and fallback."""
        try:
            results = await query_fn()
            self._health.clear_issue("graph_search")
            return results
        except Exception as exc:  # noqa: BLE001
            log.warning("Graph %s failed (%s); returning empty list.", op_name, exc)
            self._record_graph_search_error(exc)
            return []

    async def get_entities(self, graph: GraphitiStore) -> list[dict]:
        """Return all stored Entity nodes, degrading gracefully on error."""
        return await self._run_graph_list_query("entity listing", graph.get_entities)

    async def search_entity(self, graph: GraphitiStore, name: str) -> list[dict]:
        """Return edges related to *name*, degrading gracefully on error."""
        return await self._run_graph_list_query(
            "entity search", lambda: graph.search_entity(name)
        )

    async def rebuild_raptor(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
        *,
        settings: Settings,
    ) -> None:
        """Rebuild and persist the RAPTOR tree from accumulated episodes."""
        if not self.episode_texts or not settings.raptor_enabled:
            return
        if self.embedder is None:
            log.warning("RAPTOR: embedder not ready; skipping rebuild.")
            return

        if (
            not self.prior_raptor_episodes
            and self.raptor_tree is not None
            and not self.raptor_includes_current_buffer
        ):
            self.prior_raptor_episodes = self.raptor_tree.leaf_texts()

        all_episodes = self.prior_raptor_episodes + self.episode_texts
        log.info("RAPTOR: rebuilding tree from %d episodes.", len(all_episodes))
        self.raptor_tree = await RaptorTree.build(
            episodes=all_episodes,
            embed_fn=self.embed,
            summarise_fn=llm_fn,
            max_clusters=settings.raptor_max_clusters,
        )
        self.raptor_includes_current_buffer = True
        if self.raptor_path is not None:
            self.raptor_tree.save(self.raptor_path)
        log.info("RAPTOR: rebuild complete (%d nodes).", len(self.raptor_tree.nodes))

    def schedule_raptor_rebuild(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
        *,
        settings: Settings,
        enqueue: Callable[[Callable[[], Awaitable[None]]], asyncio.Task[None]],
    ) -> None:
        """Schedule a RAPTOR tree rebuild on the background memory task queue."""
        if not self.episode_texts or not settings.raptor_enabled:
            return

        async def _run() -> None:
            try:
                await self.rebuild_raptor(llm_fn, settings=settings)
                self._health.clear_issue("raptor")
            except Exception as exc:  # noqa: BLE001
                log.warning("RAPTOR background rebuild failed: %s", exc)
                self._health.record_issue(
                    "raptor",
                    f"RAPTOR summary rebuild failed ({self._health.format_error(exc)}).",
                )

        enqueue(_run)

    async def finalize_session(
        self,
        llm_fn: Callable[[str], Awaitable[str]],
        *,
        settings: Settings,
        session_number: int,
    ) -> None:
        """Generate MemoRAG clues and rebuild RAPTOR for the completed session."""
        if not self.episode_texts:
            return

        if settings.memorag_enabled and self.memo_store is not None:
            await self.memo_store.add_clues(
                self.episode_texts,
                session_number,
                embed_fn=self.embed,
                summarise_fn=llm_fn,
                clues_per_session=settings.memorag_clues_per_session,
            )
            if self.memo_path is not None:
                self.memo_store.save(self.memo_path)

        await self.rebuild_raptor(llm_fn, settings=settings)

        if self.raptor_includes_current_buffer:
            self.prior_raptor_episodes.extend(self.episode_texts)
        self.episode_texts.clear()
        self.raptor_includes_current_buffer = False

    def reset(self) -> None:
        """Clear in-memory summary state and delete persisted RAPTOR/MemoRAG files."""
        self.episode_texts = []
        self.prior_raptor_episodes = []
        self.raptor_includes_current_buffer = False
        self.raptor_tree = None
        self.memo_store = MemoRAGStore()
        if self.raptor_path is not None and self.raptor_path.exists():
            self.raptor_path.unlink()
        if self.memo_path is not None and self.memo_path.exists():
            self.memo_path.unlink()
