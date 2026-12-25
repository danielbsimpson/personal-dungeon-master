"""Unit tests for modularized memory manager collaborators."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.config import Settings
from src.dm.memory.health import MemoryHealthTracker
from src.dm.memory.ingestion import MemoryIngestion, format_turn_episode
from src.dm.memory.lifecycle import MemoryLifecycle
from src.dm.memory.memo_rag import MemoRAGStore, MemoryClue
from src.dm.memory.raptor import RaptorNode, RaptorTree
from src.dm.memory.retrieval import MemoryRetrieval
from src.dm.memory.session_store import SessionStore

DIM = 6


def _unit_vectors(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i, _ in enumerate(texts):
        vec = np.zeros(DIM, dtype=np.float32)
        vec[i % DIM] = 1.0
        vectors.append(vec.tolist())
    return vectors


async def _summarise(_prompt: str) -> str:
    return "A concise summary."


# ─────────────────────────────────────────────────────────────────────────────
# MemoryHealthTracker
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryHealthTracker:
    def test_record_deduplicate_consume_and_clear(self) -> None:
        health = MemoryHealthTracker()
        assert health.is_degraded is False
        assert health.summary() is None
        assert health.issues == {}

        health.record_issue("embeddings", "embed down")
        health.record_issue("embeddings", "embed down")  # duplicate ignored
        assert health.is_degraded is True
        assert health.issues == {"embeddings": "embed down"}
        assert health.consume_warnings() == ["embed down"]
        assert health.consume_warnings() == []
        # Active issue persists after consuming warnings
        assert health.is_degraded is True
        assert health.summary() == "embed down"

        # Changed message queues a fresh warning
        health.record_issue("embeddings", "embed timeout")
        assert health.consume_warnings() == ["embed timeout"]

        health.record_issue("graph_search", "graph down")
        assert health.summary() == "embed timeout | graph down"
        health.clear_issue("embeddings")
        assert health.issues == {"graph_search": "graph down"}
        health.clear_issue("graph_search")
        assert health.is_degraded is False
        assert health.summary() is None

    def test_clear_all_resets_issues_and_unseen_warnings(self) -> None:
        health = MemoryHealthTracker()
        health.record_issue("raptor", "rebuild failed")
        health.record_issue("graph_ingest", "ingest failed")
        health.clear_all()
        assert health.is_degraded is False
        assert health.issues == {}
        assert health.consume_warnings() == []

    def test_format_error_first_line_truncation_and_empty_message(self) -> None:
        assert MemoryHealthTracker.format_error(RuntimeError("first\nsecond")) == (
            "RuntimeError: first"
        )
        assert MemoryHealthTracker.format_error(ValueError("   ")) == "ValueError"
        long_msg = "x" * 150
        formatted = MemoryHealthTracker.format_error(RuntimeError(long_msg))
        assert formatted == f"RuntimeError: {'x' * 117}..."


# ─────────────────────────────────────────────────────────────────────────────
# MemoryIngestion
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryIngestion:
    def test_format_turn_episode_variants(self) -> None:
        assert format_turn_episode("I open it", "It creaks.") == (
            "Player: I open it\n\nDM: It creaks."
        )
        assert format_turn_episode("I cast spell", "Boom.", speaker="Mira") == (
            "Player (Mira): I cast spell\n\nDM: Boom."
        )
        assert format_turn_episode("(campaign start)", "Welcome.") == "Welcome."

    async def test_enqueue_runs_fifo_and_flush_awaits_all(self) -> None:
        health = MemoryHealthTracker()
        ingestion = MemoryIngestion(health)
        order: list[str] = []
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def _first() -> None:
            order.append("first_start")
            first_started.set()
            await release_first.wait()
            order.append("first_end")

        async def _second() -> None:
            order.append("second")

        ingestion.enqueue(_first)
        await first_started.wait()
        assert ingestion.has_pending is True
        ingestion.enqueue(_second)

        release_first.set()
        await ingestion.flush()
        assert order == ["first_start", "first_end", "second"]
        assert ingestion.has_pending is False

    async def test_record_turn_appends_session_emits_episode_and_tracks_health(
        self, tmp_path: Path
    ) -> None:
        health = MemoryHealthTracker()
        ingestion = MemoryIngestion(health)
        session = SessionStore(tmp_path, window=10)
        session.load()
        episodes: list[str] = []

        graph = AsyncMock()
        graph.add_episode = AsyncMock(side_effect=RuntimeError("ingest boom"))

        ep = await ingestion.record_turn(
            session=session,
            graph=graph,
            player_input="I wave",
            dm_response="The guard waves back.",
            turn=1,
            speaker="Aldric",
            on_episode=episodes.append,
        )
        await ingestion.flush()

        assert session.messages() == [
            {"role": "user", "content": "[Aldric] I wave"},
            {"role": "assistant", "content": "The guard waves back."},
        ]
        assert episodes == [ep]
        assert "graph_ingest" in health.issues

        graph.add_episode = AsyncMock(return_value=None)
        await ingestion.record_turn(
            session=session,
            graph=graph,
            player_input="I smile",
            dm_response="He nods.",
            turn=2,
        )
        await ingestion.flush()
        assert "graph_ingest" not in health.issues

    async def test_undo_cancels_inflight_and_skips_queued_turns(
        self, tmp_path: Path
    ) -> None:
        health = MemoryHealthTracker()
        ingestion = MemoryIngestion(health)
        session = SessionStore(tmp_path, window=10)
        session.load()
        undone_episodes: list[str] = []
        t1_started = asyncio.Event()
        release_t1 = asyncio.Event()
        ingested: list[str] = []

        async def _add_episode(*, name: str, **_kwargs) -> None:
            if name == "turn_1":
                t1_started.set()
                await release_t1.wait()
            ingested.append(name)

        graph = AsyncMock()
        graph.add_episode = AsyncMock(side_effect=_add_episode)

        await ingestion.record_turn(
            session=session,
            graph=graph,
            player_input="Turn 1",
            dm_response="Reply 1",
            turn=1,
        )
        await t1_started.wait()
        await ingestion.record_turn(
            session=session,
            graph=graph,
            player_input="Turn 2 bad",
            dm_response="Bad reply",
            turn=2,
        )
        undone = await ingestion.undo_last_turn(
            session=session,
            on_undo_episode=undone_episodes.append,
        )
        assert undone is not None
        assert undone["turn"] == 2
        assert undone["ingestion_cancelled"] is True
        assert len(undone_episodes) == 1

        await ingestion.record_turn(
            session=session,
            graph=graph,
            player_input="Turn 2 good",
            dm_response="Good reply",
            turn=2,
        )
        release_t1.set()
        await ingestion.flush()
        assert ingested == ["turn_1", "turn_2"]
        assert [m["content"] for m in session.messages()] == [
            "Turn 1",
            "Reply 1",
            "Turn 2 good",
            "Good reply",
        ]

    async def test_record_turn_skips_before_enqueue_when_session_append_fails(
        self,
    ) -> None:
        health = MemoryHealthTracker()
        ingestion = MemoryIngestion(health)
        session = MagicMock(spec=SessionStore)
        session.append = MagicMock(side_effect=OSError("disk full"))
        graph = AsyncMock()
        called = False

        def _mark() -> None:
            nonlocal called
            called = True

        with pytest.raises(OSError, match="disk full"):
            await ingestion.record_turn(
                session=session,
                graph=graph,
                player_input="Hello",
                dm_response="Hi",
                turn=1,
                on_before_enqueue=_mark,
            )
        assert called is False
        assert ingestion.has_pending is False


# ─────────────────────────────────────────────────────────────────────────────
# MemoryRetrieval
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryRetrieval:
    async def test_embed_tracks_health_and_recovery(self) -> None:
        health = MemoryHealthTracker()
        retrieval = MemoryRetrieval(health)
        retrieval.embedder = MagicMock()
        retrieval.embedder.create = AsyncMock(side_effect=RuntimeError("embed offline"))

        with pytest.raises(RuntimeError, match="embed offline"):
            await retrieval.embed(["hello"])
        assert "embeddings" in health.issues

        retrieval.embedder.create = AsyncMock(return_value=[[1.0, 0.0]])
        assert await retrieval.embed(["hello"]) == [[1.0, 0.0]]
        assert "embeddings" not in health.issues

    async def test_get_context_embeds_once_for_memo_and_raptor(
        self, tmp_path: Path
    ) -> None:
        health = MemoryHealthTracker()
        retrieval = MemoryRetrieval(health)
        embed_mock = AsyncMock(side_effect=_unit_vectors)
        retrieval.embedder = MagicMock(create=embed_mock)
        vec = [1.0] + [0.0] * (DIM - 1)
        retrieval.memo_store = MemoRAGStore(
            clues=[MemoryClue(clue_id=0, text="Ancient seal", session=1, embedding=vec)]
        )
        retrieval.raptor_tree = RaptorTree(
            nodes=[
                RaptorNode(
                    node_id=0,
                    level=1,
                    text="Vault summary",
                    embedding=vec,
                    children=[],
                )
            ]
        )
        graph = AsyncMock()
        graph.search = AsyncMock(return_value="## Graph\n- Fact")
        cfg = Settings(memory_dir=tmp_path)

        ctx = await retrieval.get_context(
            graph=graph,
            current_text="seal",
            settings=cfg,
            num_results=5,
        )

        assert embed_mock.await_count == 1
        assert "Ancient seal" in graph.search.call_args.args[0]
        assert graph.search.call_args.kwargs["num_results"] == 5
        assert ctx == "Vault summary\n\n---\n\n## Graph\n- Fact"

    async def test_finalize_session_preserves_prior_leaves_and_is_idempotent(
        self, tmp_path: Path
    ) -> None:
        health = MemoryHealthTracker()
        retrieval = MemoryRetrieval(health)
        retrieval.load_stores(tmp_path)
        retrieval.embedder = MagicMock(create=AsyncMock(side_effect=_unit_vectors))
        cfg = Settings(memory_dir=tmp_path)

        retrieval.record_episode("First session event.")
        await retrieval.finalize_session(_summarise, settings=cfg, session_number=1)
        assert retrieval.memo_store is not None
        assert len(retrieval.memo_store.clues) == 1
        assert retrieval.raptor_tree is not None
        assert retrieval.episode_texts == []

        # Second call with no new episodes is a no-op
        await retrieval.finalize_session(_summarise, settings=cfg, session_number=2)
        assert len(retrieval.memo_store.clues) == 1

        # Reload into a fresh retrieval instance and rebuild with new episode
        retrieval2 = MemoryRetrieval(health)
        retrieval2.load_stores(tmp_path)
        retrieval2.embedder = MagicMock(create=AsyncMock(side_effect=_unit_vectors))
        retrieval2.record_episode("Second session event.")
        await retrieval2.rebuild_raptor(_summarise, settings=cfg)
        assert retrieval2.raptor_tree is not None
        leaves = retrieval2.raptor_tree.leaf_texts()
        assert "First session event." in leaves
        assert "Second session event." in leaves

    async def test_schedule_raptor_rebuild_and_entity_queries_track_health(
        self, tmp_path: Path
    ) -> None:
        health = MemoryHealthTracker()
        ingestion = MemoryIngestion(health)
        retrieval = MemoryRetrieval(health)
        retrieval.embedder = MagicMock(
            create=AsyncMock(side_effect=RuntimeError("embed fail"))
        )
        retrieval.record_episode("An event.")
        cfg = Settings(memory_dir=tmp_path)

        retrieval.schedule_raptor_rebuild(
            _summarise, settings=cfg, enqueue=ingestion.enqueue
        )
        await ingestion.flush()
        assert "raptor" in health.issues

        retrieval.embedder.create = AsyncMock(side_effect=_unit_vectors)
        retrieval.schedule_raptor_rebuild(
            _summarise, settings=cfg, enqueue=ingestion.enqueue
        )
        await ingestion.flush()
        assert "raptor" not in health.issues

        graph = AsyncMock()
        graph.get_entities = AsyncMock(side_effect=RuntimeError("kuzu down"))
        graph.search_entity = AsyncMock(side_effect=RuntimeError("kuzu down"))
        assert await retrieval.get_entities(graph) == []
        assert "graph_search" in health.issues
        health.clear_issue("graph_search")
        assert await retrieval.search_entity(graph, "Mira") == []
        assert "graph_search" in health.issues


# ─────────────────────────────────────────────────────────────────────────────
# MemoryLifecycle
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryLifecycle:
    async def test_load_progress_reset_session_and_full_reset(
        self, tmp_path: Path
    ) -> None:
        health = MemoryHealthTracker()
        ingestion = MemoryIngestion(health)
        retrieval = MemoryRetrieval(health)
        lifecycle = MemoryLifecycle(tmp_path)
        cfg = Settings(memory_dir=tmp_path, session_window=10)

        campaign_dir = tmp_path / "demo"
        campaign_dir.mkdir(parents=True)
        (campaign_dir / "progress.json").write_text(
            json.dumps({"section": 2, "session_number": 4, "turn": 9}),
            encoding="utf-8",
        )

        mock_graph = AsyncMock()
        mock_graph.setup = AsyncMock()
        mock_graph.close = AsyncMock()
        mock_embedder = MagicMock()

        await lifecycle.load(
            "demo",
            settings=cfg,
            retrieval=retrieval,
            graph_factory=lambda _db, _cfg: (mock_graph, mock_embedder),
        )
        assert lifecycle.campaign_name == "demo"
        assert lifecycle.progress == 2
        assert lifecycle.session_number == 4
        assert lifecycle.turn_count == 9
        assert retrieval.embedder is mock_embedder
        mock_graph.setup.assert_awaited_once()

        lifecycle.advance_progress(1)
        assert lifecycle.progress == 2
        lifecycle.advance_progress(3)
        assert lifecycle.progress == 3
        saved = json.loads((campaign_dir / "progress.json").read_text(encoding="utf-8"))
        assert saved == {"section": 3, "session_number": 4, "turn": 9}

        # Create persisted artifacts that full_reset must remove
        db_file = campaign_dir / "graphiti.kuzu"
        wal_file = campaign_dir / "graphiti.kuzu.wal"
        chunks_pkl = campaign_dir / "campaign_chunks.pkl"
        index_pkl = campaign_dir / "campaign_index.pkl"
        raptor_file = campaign_dir / "raptor_tree.json"
        memo_file = campaign_dir / "memo_rag.json"
        for p in (db_file, wal_file, chunks_pkl, index_pkl, raptor_file, memo_file):
            p.write_bytes(b"data")

        assert lifecycle.session is not None
        lifecycle.session.append("user", "hi")
        lifecycle.reset_session()
        assert lifecycle.session.messages() == []
        assert db_file.exists()

        await lifecycle.full_reset(
            settings=cfg,
            ingestion=ingestion,
            retrieval=retrieval,
            health=health,
            graph_factory=lambda _db, _cfg: (mock_graph, mock_embedder),
        )
        assert lifecycle.progress == 0
        assert lifecycle.session_number == 0
        assert lifecycle.turn_count == 0
        for p in (
            db_file,
            wal_file,
            chunks_pkl,
            index_pkl,
            raptor_file,
            memo_file,
            campaign_dir / "progress.json",
        ):
            assert not p.exists(), f"Expected {p.name} to be removed"
