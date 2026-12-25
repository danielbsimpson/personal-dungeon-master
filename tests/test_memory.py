"""Tests for the memory subsystem (Phase 5).

Test classes
------------
TestSessionStore          — file-based session window (no graph needed)
TestMemoryManagerProgress — advance_progress monotonicity & persistence
TestMemoryManagerRecordTurn  — record_turn wires graph + session correctly
TestMemoryManagerGetContext  — get_context returns the graph search result
TestMemoryManagerResetSession — reset_session clears window, graph intact
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.dm.memory.session_store import SessionStore

# ─────────────────────────────────────────────────────────────────────────────
# SessionStore
# ─────────────────────────────────────────────────────────────────────────────


class TestSessionStore:
    def test_trims_to_window_size(self, tmp_path: Path) -> None:
        """Messages beyond the window are dropped from the front."""
        store = SessionStore(tmp_path, window=3)
        store.append("user", "a")
        store.append("assistant", "b")
        store.append("user", "c")
        store.append("assistant", "d")  # pushes "a" out

        msgs = store.messages()
        assert len(msgs) == 3
        assert msgs[0]["content"] == "b"
        assert msgs[-1]["content"] == "d"

    def test_persists_and_reloads_across_instances(self, tmp_path: Path) -> None:
        """A second SessionStore pointed at the same path sees the saved messages."""
        store1 = SessionStore(tmp_path, window=10)
        store1.append("user", "hello")
        store1.append("assistant", "hi there")

        store2 = SessionStore(tmp_path, window=10)
        store2.load()

        assert store2.messages() == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]

    def test_clear_empties_window_without_touching_graph_files(
        self, tmp_path: Path
    ) -> None:
        """clear() empties the message list and leaves no graphiti.kuzu dir."""
        store = SessionStore(tmp_path, window=10)
        store.append("user", "hello")
        store.clear()

        assert store.messages() == []
        # File should exist but contain an empty list
        assert (tmp_path / "session.json").read_text(encoding="utf-8") == "[]"
        # No graph files were created
        assert not (tmp_path / "graphiti.kuzu").exists()


# ─────────────────────────────────────────────────────────────────────────────
# MemoryManager helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_manager(tmp_path: Path):
    """Create a MemoryManager with mocked Graphiti internals."""
    from src.dm.memory.manager import MemoryManager

    mock_graph = AsyncMock()
    mock_graph.search = AsyncMock(return_value="")

    with (
        patch(
            "src.dm.memory.manager.build_graphiti_clients",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch(
            "src.dm.memory.manager.GraphitiStore",
            return_value=mock_graph,
        ),
    ):
        manager = MemoryManager(memory_dir=tmp_path)
        manager._campaign_name = "test_campaign"
        manager._progress = 0
        campaign_path = tmp_path / "test_campaign"
        campaign_path.mkdir(parents=True, exist_ok=True)
        manager._session = SessionStore(campaign_path, window=20)
        manager._session.load()
        manager._graph = mock_graph

    return manager, mock_graph


# ─────────────────────────────────────────────────────────────────────────────
# advance_progress
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryManagerProgress:
    def test_advance_progress_is_monotonically_increasing(
        self, tmp_path: Path
    ) -> None:
        """Progress cannot go backwards."""
        manager, _ = _make_manager(tmp_path)
        manager._progress = 3

        manager.advance_progress(1)
        assert manager.campaign_progress == 3  # no-op

        manager.advance_progress(3)
        assert manager.campaign_progress == 3  # equal — also no-op

        manager.advance_progress(5)
        assert manager.campaign_progress == 5

    def test_advance_progress_persists_to_disk(self, tmp_path: Path) -> None:
        """Calling advance_progress writes progress.json."""
        manager, _ = _make_manager(tmp_path)
        manager.advance_progress(2)

        progress_file = tmp_path / "test_campaign" / "progress.json"
        assert progress_file.exists()
        data = json.loads(progress_file.read_text(encoding="utf-8"))
        assert data["section"] == 2


# ─────────────────────────────────────────────────────────────────────────────
# record_turn
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryManagerRecordTurn:
    async def test_record_turn_appends_to_session_and_calls_graph(
        self, tmp_path: Path
    ) -> None:
        """record_turn must append both messages to the session window and
        ingest both player action and DM narration into Graphiti."""
        manager, mock_graph = _make_manager(tmp_path)

        await manager.record_turn("player said this", "dm replied this", turn=1)

        msgs = manager._session.messages()  # type: ignore[union-attr]
        assert {"role": "user", "content": "player said this"} in msgs
        assert {"role": "assistant", "content": "dm replied this"} in msgs

        mock_graph.add_episode.assert_called_once()
        call_kwargs = mock_graph.add_episode.call_args
        assert call_kwargs.kwargs["name"] == "turn_1"
        content = call_kwargs.kwargs["content"]
        assert "Player: player said this" in content
        assert "DM: dm replied this" in content

    async def test_record_turn_attributes_speaker(self, tmp_path: Path) -> None:
        """A speaker prefixes the persisted player message, episode body, and source."""
        manager, mock_graph = _make_manager(tmp_path)

        await manager.record_turn("I cast fireball", "It explodes.", turn=2, speaker="Mira")

        msgs = manager._session.messages()  # type: ignore[union-attr]
        assert {"role": "user", "content": "[Mira] I cast fireball"} in msgs
        source = mock_graph.add_episode.call_args.kwargs["source_description"]
        content = mock_graph.add_episode.call_args.kwargs["content"]
        assert "Mira" in source
        assert "Player (Mira): I cast fireball" in content
        assert "DM: It explodes." in content


# ─────────────────────────────────────────────────────────────────────────────
# get_context
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryManagerGetContext:
    async def test_get_context_returns_graph_search_result(
        self, tmp_path: Path
    ) -> None:
        """get_context passes the query to GraphitiStore.search and returns its
        result unchanged."""
        manager, mock_graph = _make_manager(tmp_path)
        mock_graph.search.return_value = "## Remembered Context\n- Torben found a key"

        result = await manager.get_context(
            "What did Torben find?", group_id="test_campaign"
        )

        assert result == "## Remembered Context\n- Torben found a key"
        mock_graph.search.assert_called_once_with(
            "What did Torben find?", num_results=10
        )


# ─────────────────────────────────────────────────────────────────────────────
# reset_session
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryManagerResetSession:
    def test_reset_session_clears_window_but_preserves_graph_dir(
        self, tmp_path: Path
    ) -> None:
        """reset_session clears the session window.  The graph directory is
        not deleted."""
        manager, _ = _make_manager(tmp_path)
        manager._session.append("user", "hello")  # type: ignore[union-attr]

        # Simulate a graph dir existing
        graph_dir = tmp_path / "test_campaign" / "graphiti.kuzu"
        graph_dir.mkdir(parents=True, exist_ok=True)

        manager.reset_session()

        assert manager._session.messages() == []  # type: ignore[union-attr]
        assert graph_dir.exists()  # graph untouched

    async def test_full_reset_removes_campaign_index_caches(self, tmp_path: Path) -> None:
        """full_reset deletes campaign_chunks.pkl and campaign_index.pkl."""
        manager, mock_graph = _make_manager(tmp_path)
        mock_graph.close = AsyncMock()
        mock_graph.setup = AsyncMock()
        campaign_dir = tmp_path / "test_campaign"
        chunks_cache = campaign_dir / "campaign_chunks.pkl"
        index_cache = campaign_dir / "campaign_index.pkl"
        chunks_cache.write_bytes(b"chunks")
        index_cache.write_bytes(b"index")

        with (
            patch(
                "src.dm.memory.manager.build_graphiti_clients",
                return_value=(MagicMock(), MagicMock()),
            ),
            patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph),
        ):
            await manager.full_reset()

        assert not chunks_cache.exists()
        assert not index_cache.exists()

    async def test_full_reset_deletes_single_file_kuzu_and_wal(
        self, tmp_path: Path
    ) -> None:
        """full_reset deletes Kuzu 0.11+ single-file DB and companion sidecars."""
        manager, mock_graph = _make_manager(tmp_path)
        mock_graph.close = AsyncMock()
        mock_graph.setup = AsyncMock()
        campaign_dir = tmp_path / "test_campaign"
        db_file = campaign_dir / "graphiti.kuzu"
        wal_file = campaign_dir / "graphiti.kuzu.wal"
        db_file.write_bytes(b"kuzu-db")
        wal_file.write_bytes(b"kuzu-wal")

        with (
            patch(
                "src.dm.memory.manager.build_graphiti_clients",
                return_value=(MagicMock(), MagicMock()),
            ),
            patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph),
        ):
            await manager.full_reset()

        assert not db_file.exists()
        assert not wal_file.exists()

    async def test_full_reset_deletes_legacy_directory_kuzu(
        self, tmp_path: Path
    ) -> None:
        """full_reset continues to delete legacy directory-backed graph storage."""
        manager, mock_graph = _make_manager(tmp_path)
        mock_graph.close = AsyncMock()
        mock_graph.setup = AsyncMock()
        campaign_dir = tmp_path / "test_campaign"
        db_dir = campaign_dir / "graphiti.kuzu"
        db_dir.mkdir(parents=True, exist_ok=True)
        (db_dir / "data.bin").write_bytes(b"legacy-db")

        with (
            patch(
                "src.dm.memory.manager.build_graphiti_clients",
                return_value=(MagicMock(), MagicMock()),
            ),
            patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph),
        ):
            await manager.full_reset()

        assert not db_dir.exists()

    async def test_advance_progress_preserves_session_and_turn_metadata(
        self, tmp_path: Path
    ) -> None:
        manager, _ = _make_manager(tmp_path)
        manager._session_number = 3
        await manager.record_turn("I open the door", "It creaks.", turn=7)
        manager.advance_progress(2)

        progress_file = tmp_path / "test_campaign" / "progress.json"
        data = json.loads(progress_file.read_text(encoding="utf-8"))
        assert data == {"section": 2, "session_number": 3, "turn": 7}

    async def test_turn_count_persists_across_reload_and_full_reset_clears_metadata(
        self, tmp_path: Path
    ) -> None:
        manager, mock_graph = _make_manager(tmp_path)
        mock_graph.close = AsyncMock()
        mock_graph.setup = AsyncMock()
        manager._session_number = 2
        manager.advance_progress(1)
        await manager.record_turn("I swear an oath", "The elder nods.", turn=5)
        await manager.flush_pending()

        progress_file = tmp_path / "test_campaign" / "progress.json"
        assert progress_file.exists()

        # Reload in a fresh MemoryManager
        from src.dm.memory.manager import MemoryManager

        mock_graph2 = AsyncMock()
        mock_graph2.setup = AsyncMock()
        with (
            patch(
                "src.dm.memory.manager.build_graphiti_clients",
                return_value=(MagicMock(), MagicMock()),
            ),
            patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph2),
        ):
            reloaded = MemoryManager(memory_dir=tmp_path)
            await reloaded.load("test_campaign")

        assert reloaded.campaign_progress == 1
        assert reloaded._session_number == 2
        assert reloaded.turn_count == 5

        # Full reset wipes session, progress, session_number, turn_count, progress.json
        with (
            patch(
                "src.dm.memory.manager.build_graphiti_clients",
                return_value=(MagicMock(), MagicMock()),
            ),
            patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph2),
        ):
            await reloaded.full_reset()

        assert reloaded.campaign_progress == 0
        assert reloaded._session_number == 0
        assert reloaded.turn_count == 0
        assert reloaded.session_messages() == []
        assert not progress_file.exists()


# ─────────────────────────────────────────────────────────────────────────────
# Ticket #4 — background ingestion, compression default, embedding URL, health
# ─────────────────────────────────────────────────────────────────────────────


class TestMemoryBackgroundAndHealth:
    async def test_record_turn_returns_before_graph_ingestion_finishes(
        self, tmp_path: Path
    ) -> None:
        """record_turn returns immediately while add_episode is still running,
        and get_context awaits completion before searching."""
        import asyncio

        manager, mock_graph = _make_manager(tmp_path)
        started = asyncio.Event()
        release = asyncio.Event()
        order: list[str] = []

        async def _slow_add_episode(**_kwargs) -> None:
            order.append("ingest_start")
            started.set()
            await release.wait()
            order.append("ingest_end")

        async def _search(*_args, **_kwargs) -> str:
            order.append("search")
            return "## Remembered Context\n- Done"

        mock_graph.add_episode = AsyncMock(side_effect=_slow_add_episode)
        mock_graph.search = AsyncMock(side_effect=_search)

        await manager.record_turn("hello", "world", turn=1)
        await started.wait()
        assert manager.has_pending_ingestion is True
        assert "ingest_end" not in order

        ctx_task = asyncio.create_task(manager.get_context("hello", "test_campaign"))
        await asyncio.sleep(0.02)
        assert not ctx_task.done()
        assert "search" not in order

        release.set()
        ctx = await ctx_task
        assert ctx == "## Remembered Context\n- Done"
        assert order == ["ingest_start", "ingest_end", "search"]
        assert manager.has_pending_ingestion is False

    async def test_end_of_session_awaits_pending_ingestion(
        self, tmp_path: Path
    ) -> None:
        """end_of_session waits for in-flight ingestion even when episodes list is empty."""
        import asyncio

        from src.config import Settings

        manager, mock_graph = _make_manager(tmp_path)
        manager._settings = Settings(
            memory_dir=tmp_path,
            raptor_enabled=False,
            memorag_enabled=False,
        )
        started = asyncio.Event()
        release = asyncio.Event()
        finished = False

        async def _slow_add_episode(**_kwargs) -> None:
            nonlocal finished
            started.set()
            await release.wait()
            finished = True

        mock_graph.add_episode = AsyncMock(side_effect=_slow_add_episode)

        await manager.record_turn("hi", "there", turn=1)
        await started.wait()
        manager._episode_texts.clear()

        end_task = asyncio.create_task(
            manager.end_of_session(llm_fn=AsyncMock(return_value=""))
        )
        await asyncio.sleep(0.02)
        assert not end_task.done()
        assert finished is False

        release.set()
        await end_task
        assert finished is True
        assert manager.has_pending_ingestion is False

    async def test_degraded_memory_reporting_and_recovery(
        self, tmp_path: Path
    ) -> None:
        """Embedding, ingestion, and search failures surface warnings without crashing
        and clear automatically once operations succeed again."""
        import pytest

        manager, mock_graph = _make_manager(tmp_path)
        manager._embedder = MagicMock()
        manager._embedder.create = AsyncMock(side_effect=RuntimeError("embed down"))
        mock_graph.add_episode = AsyncMock(side_effect=RuntimeError("graph write fail"))
        mock_graph.search = AsyncMock(side_effect=RuntimeError("graph search fail"))

        assert manager.is_degraded is False
        assert manager.health_summary() is None

        with pytest.raises(RuntimeError, match="embed down"):
            await manager.embed(["test"])
        assert manager.is_degraded is True
        assert "embeddings" in manager.health_issues

        await manager.record_turn("a", "b", turn=1)
        await manager.flush_pending()
        assert "graph_ingest" in manager.health_issues

        ctx = await manager.get_context("q", "test_campaign")
        assert ctx == ""
        assert "graph_search" in manager.health_issues
        assert manager.health_summary() is not None

        warnings = manager.consume_health_warnings()
        assert len(warnings) == 3
        # Consumed warnings do not repeat while the exact same failure persists.
        await manager.record_turn("c", "d", turn=2)
        await manager.flush_pending()
        assert manager.consume_health_warnings() == []

        # Recovery clears each issue.
        manager._embedder.create = AsyncMock(return_value=[[1.0, 0.0]])
        mock_graph.add_episode = AsyncMock(return_value=None)
        mock_graph.search = AsyncMock(return_value="ok")
        await manager.embed(["test"])
        await manager.record_turn("e", "f", turn=3)
        await manager.get_context("q", "test_campaign")
        assert manager.is_degraded is False
        assert manager.health_issues == {}
        assert manager.health_summary() is None

    async def test_get_entities_degrades_gracefully_on_graph_error(
        self, tmp_path: Path
    ) -> None:
        manager, mock_graph = _make_manager(tmp_path)
        mock_graph.get_entities = AsyncMock(side_effect=RuntimeError("kuzu locked"))

        assert await manager.get_entities() == []
        assert manager.is_degraded is True
        assert "graph_search" in manager.health_issues
        assert manager.consume_health_warnings()


class TestEmbeddingAndCompressionSettings:
    def test_compression_disabled_by_default_and_opt_in_via_env(
        self, monkeypatch
    ) -> None:
        from src.config import Settings

        monkeypatch.delenv("COMPRESSION_ENABLED", raising=False)
        default_cfg = Settings()
        assert default_cfg.compression_enabled is False

        monkeypatch.setenv("COMPRESSION_ENABLED", "true")
        enabled_cfg = Settings()
        assert enabled_cfg.compression_enabled is True

    def test_graphiti_factory_uses_custom_embedding_base_url(self) -> None:
        from src.config import Settings
        from src.dm.memory.graphiti_factory import build_graphiti_clients

        cfg = Settings(
            llamacpp_base_url="http://localhost:8080/",
            embedding_base_url="http://localhost:8081/",
            embedding_model="nomic-embed-text",
            embedding_dim=768,
            dm_model="llama3",
        )
        with (
            patch("src.dm.memory.graphiti_factory.OpenAIGenericClient") as mock_llm_cls,
            patch("src.dm.memory.graphiti_factory.OpenAIEmbedder") as mock_emb_cls,
        ):
            build_graphiti_clients(cfg)

        assert mock_llm_cls.call_args.kwargs["config"].base_url == "http://localhost:8080/v1"
        assert mock_emb_cls.call_args.kwargs["config"].base_url == "http://localhost:8081/v1"

    def test_graphiti_factory_falls_back_to_llamacpp_base_url(self) -> None:
        from src.config import Settings
        from src.dm.memory.graphiti_factory import build_graphiti_clients

        cfg = Settings(
            llamacpp_base_url="http://localhost:8080/v1/",
            embedding_base_url="   ",
            embedding_model="nomic-embed-text",
            embedding_dim=768,
            dm_model="llama3",
        )
        with (
            patch("src.dm.memory.graphiti_factory.OpenAIGenericClient") as mock_llm_cls,
            patch("src.dm.memory.graphiti_factory.OpenAIEmbedder") as mock_emb_cls,
        ):
            build_graphiti_clients(cfg)

        assert mock_llm_cls.call_args.kwargs["config"].base_url == "http://localhost:8080/v1"
        assert mock_emb_cls.call_args.kwargs["config"].base_url == "http://localhost:8080/v1"

    async def test_build_system_prompt_respects_memory_compression_setting(self) -> None:
        from src.campaign.parser import AbilityScores, Character, ParsedCampaign
        from src.config import Settings
        from src.dm.context_builder import build_system_prompt
        from src.rules.loader import RulesReference

        campaign = ParsedCampaign(
            summary="Summary",
            characters=[
                Character(
                    name="Aldric",
                    character_class="Fighter",
                    level=1,
                    hit_points=10,
                    armor_class=14,
                    speed=30,
                    proficiency_bonus=2,
                    passive_perception=10,
                    ability_scores=AbilityScores(),
                    raw_markdown="",
                )
            ],
            creatures=[],
            scenes=["Scene 1"],
            scene_titles=["Scene 1"],
            raw_book="Scene 1",
            chunks=[MagicMock()],
            index=MagicMock(chunk_embeddings=[[1.0]]),
        )
        campaign.index.retrieve.return_value = [MagicMock()]
        rules = RulesReference(edition="5e", sections={"core": "core"})

        def _make_mem(compression_enabled: bool) -> MagicMock:
            mem = MagicMock()
            mem.settings = Settings(
                compression_enabled=compression_enabled,
                compression_max_passage_tokens=321,
            )
            mem.campaign_progress = 0
            mem.embed = AsyncMock(return_value=[[1.0]])
            mem.get_context = AsyncMock(return_value="")
            return mem

        llm_fn = AsyncMock(return_value="compressed")
        with (
            patch(
                "src.dm.context_builder.extract_segments",
                return_value=["Original segment"],
            ),
            patch(
                "src.dm.context_builder.compress",
                new_callable=AsyncMock,
                return_value="Compressed segment",
            ) as mock_compress,
        ):
            prompt_off = await build_system_prompt(
                campaign, rules, _make_mem(False), current_text="look", llm_fn=llm_fn
            )
            assert mock_compress.await_count == 0
            assert "Original segment" in prompt_off

            prompt_on = await build_system_prompt(
                campaign, rules, _make_mem(True), current_text="look", llm_fn=llm_fn
            )
            assert mock_compress.await_count == 1
            assert mock_compress.await_args.kwargs["max_passage_tokens"] == 321
            assert "Compressed segment" in prompt_on

    def test_memory_manager_exposes_public_settings_property(
        self, tmp_path: Path
    ) -> None:
        from src.config import Settings
        from src.dm.memory.manager import MemoryManager

        cfg = Settings(memory_dir=tmp_path, compression_enabled=True)
        manager = MemoryManager(memory_dir=tmp_path, settings=cfg)
        assert manager.settings is cfg

    async def test_build_system_prompt_uses_real_memory_manager_settings(
        self, tmp_path: Path
    ) -> None:
        from src.campaign.parser import AbilityScores, Character, ParsedCampaign
        from src.config import Settings
        from src.dm.context_builder import build_system_prompt
        from src.dm.memory.manager import MemoryManager
        from src.rules.loader import RulesReference

        campaign = ParsedCampaign(
            summary="Summary",
            characters=[
                Character(
                    name="Aldric",
                    character_class="Fighter",
                    level=1,
                    hit_points=10,
                    armor_class=14,
                    speed=30,
                    proficiency_bonus=2,
                    passive_perception=10,
                    ability_scores=AbilityScores(),
                    raw_markdown="",
                )
            ],
            creatures=[],
            scenes=["Scene 1"],
            scene_titles=["Scene 1"],
            raw_book="Scene 1",
            chunks=[MagicMock()],
            index=MagicMock(chunk_embeddings=[[1.0]]),
        )
        campaign.index.retrieve.return_value = [MagicMock()]
        rules = RulesReference(edition="5e", sections={"core": "core"})

        manager = MemoryManager(
            memory_dir=tmp_path,
            settings=Settings(
                memory_dir=tmp_path,
                compression_enabled=True,
                compression_max_passage_tokens=250,
            ),
        )
        manager.embed = AsyncMock(return_value=[[1.0]])  # type: ignore[method-assign]
        manager.get_context = AsyncMock(return_value="")  # type: ignore[method-assign]

        llm_fn = AsyncMock(return_value="compressed")
        with (
            patch(
                "src.dm.context_builder.extract_segments",
                return_value=["Original segment"],
            ),
            patch(
                "src.dm.context_builder.compress",
                new_callable=AsyncMock,
                return_value="Compressed segment",
            ) as mock_compress,
        ):
            prompt = await build_system_prompt(
                campaign, rules, manager, current_text="look", llm_fn=llm_fn
            )

        assert mock_compress.await_count == 1
        assert mock_compress.await_args.kwargs["max_passage_tokens"] == 250
        assert "Compressed segment" in prompt

    async def test_build_system_prompt_ignores_private_settings_attribute(self) -> None:
        from src.campaign.parser import AbilityScores, Character, ParsedCampaign
        from src.config import Settings
        from src.dm.context_builder import build_system_prompt
        from src.rules.loader import RulesReference

        campaign = ParsedCampaign(
            summary="Summary",
            characters=[
                Character(
                    name="Aldric",
                    character_class="Fighter",
                    level=1,
                    hit_points=10,
                    armor_class=14,
                    speed=30,
                    proficiency_bonus=2,
                    passive_perception=10,
                    ability_scores=AbilityScores(),
                    raw_markdown="",
                )
            ],
            creatures=[],
            scenes=["Scene 1"],
            scene_titles=["Scene 1"],
            raw_book="Scene 1",
            chunks=[MagicMock()],
            index=MagicMock(chunk_embeddings=[[1.0]]),
        )
        campaign.index.retrieve.return_value = [MagicMock()]
        rules = RulesReference(edition="5e", sections={"core": "core"})

        mem = MagicMock()
        mem.settings = None
        mem._settings = Settings(compression_enabled=True)
        mem.campaign_progress = 0
        mem.embed = AsyncMock(return_value=[[1.0]])
        mem.get_context = AsyncMock(return_value="")

        llm_fn = AsyncMock(return_value="compressed")
        with (
            patch(
                "src.dm.context_builder.extract_segments",
                return_value=["Original segment"],
            ),
            patch(
                "src.dm.context_builder.compress",
                new_callable=AsyncMock,
                return_value="Compressed segment",
            ) as mock_compress,
        ):
            prompt = await build_system_prompt(
                campaign, rules, mem, current_text="look", llm_fn=llm_fn
            )

        assert mock_compress.await_count == 0
        assert "Original segment" in prompt


# ─────────────────────────────────────────────────────────────────────────────
# Ticket #12 — /undo and /retry turn recovery & background cancellation
# ─────────────────────────────────────────────────────────────────────────────


class TestUndoTurnRecovery:
    def test_session_store_pop_last_turn_persists_and_guards_start(
        self, tmp_path: Path
    ) -> None:
        store = SessionStore(tmp_path, window=10)
        assert store.pop_last_turn() is None

        store.append("user", "(campaign start)")
        store.append("assistant", "Opening scene.")
        assert store.pop_last_turn() is None
        assert len(store.messages()) == 2

        store.append("user", "[Mira] I inspect the chest.")
        store.append("assistant", "It is trapped!")
        popped = store.pop_last_turn()
        assert popped == (
            {"role": "user", "content": "[Mira] I inspect the chest."},
            {"role": "assistant", "content": "It is trapped!"},
        )
        assert len(store.messages()) == 2

        reloaded = SessionStore(tmp_path, window=10)
        reloaded.load()
        assert len(reloaded.messages()) == 2

    async def test_undo_cancels_inflight_graph_ingestion_and_removes_episode(
        self, tmp_path: Path
    ) -> None:
        import asyncio

        manager, mock_graph = _make_manager(tmp_path)
        started = asyncio.Event()
        release = asyncio.Event()
        completed_turns: list[str] = []

        async def _slow_add_episode(*, name, **_kwargs) -> None:
            started.set()
            await release.wait()
            completed_turns.append(name)

        mock_graph.add_episode = AsyncMock(side_effect=_slow_add_episode)

        await manager.record_turn("I steal the crown", "Hallucinated chaos", turn=1, speaker="Aldric")
        await started.wait()

        undone = await manager.undo_last_turn()
        assert undone is not None
        assert undone["player_input"] == "I steal the crown"
        assert undone["speaker"] == "Aldric"
        assert undone["ingestion_cancelled"] is True
        assert manager.session_messages() == []
        assert manager._episode_texts == []
        assert manager.turn_count == 0

        release.set()
        await manager.flush_pending()
        assert completed_turns == []

    async def test_undo_skips_queued_ingestion_without_affecting_earlier_or_later_turns(
        self, tmp_path: Path
    ) -> None:
        import asyncio

        manager, mock_graph = _make_manager(tmp_path)
        t1_started = asyncio.Event()
        release_t1 = asyncio.Event()
        ingested: list[str] = []

        async def _add_episode(*, name, **_kwargs) -> None:
            if name == "turn_1":
                t1_started.set()
                await release_t1.wait()
            ingested.append(name)

        mock_graph.add_episode = AsyncMock(side_effect=_add_episode)

        await manager.record_turn("Turn 1", "Reply 1", turn=1)
        await t1_started.wait()
        await manager.record_turn("Turn 2 bad", "Hallucination", turn=2)

        undone = await manager.undo_last_turn()
        assert undone is not None
        assert undone["turn"] == 2
        assert undone["ingestion_cancelled"] is True

        # Now record a replacement turn while turn 1 is still running.
        await manager.record_turn("Turn 2 good", "Good reply", turn=2)

        release_t1.set()
        await manager.flush_pending()
        assert ingested == ["turn_1", "turn_2"]
        msgs = manager.session_messages()
        assert [m["content"] for m in msgs] == [
            "Turn 1",
            "Reply 1",
            "Turn 2 good",
            "Good reply",
        ]


