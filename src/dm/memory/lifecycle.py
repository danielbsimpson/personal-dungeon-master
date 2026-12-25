"""Campaign memory lifecycle: loading, progress metadata, session & full resets."""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any, Callable

from src.config import Settings

from .character_state import CharacterStateStore
from .graphiti_store import GraphitiStore
from .health import MemoryHealthTracker
from .ingestion import MemoryIngestion
from .retrieval import MemoryRetrieval
from .session_store import SessionStore

GraphFactory = Callable[[Path, Settings], tuple[GraphitiStore, Any]]


class MemoryLifecycle:
    """Owns campaign directory layout, store loading, metadata, and reset logic."""

    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir: Path = memory_dir
        self.campaign_name: str = ""
        self.progress: int = 0
        self.session_number: int = 0
        self.turn_count: int = 0
        self.session: SessionStore | None = None
        self.character_state: CharacterStateStore | None = None
        self.graph: GraphitiStore | None = None

    def campaign_dir(self) -> Path:
        """Return the storage directory for the currently loaded campaign."""
        return self.memory_dir / self.campaign_name

    def save_progress_metadata(self) -> None:
        """Persist scene progress, session number, and turn counter to ``progress.json``."""
        if not self.campaign_name:
            return
        progress_path = self.campaign_dir() / "progress.json"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            json.dumps(
                {
                    "section": self.progress,
                    "session_number": self.session_number,
                    "turn": self.turn_count,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def advance_progress(self, to_section: int) -> None:
        """Advance the spoiler-guard progress pointer monotonically."""
        if to_section <= self.progress:
            return
        self.progress = to_section
        self.save_progress_metadata()

    def record_turn_number(self, turn: int) -> None:
        """Advance the persisted highest turn number and save metadata."""
        if turn > self.turn_count:
            self.turn_count = turn
        self.save_progress_metadata()

    def rollback_turn_number(self, turn: int) -> None:
        """Decrement ``turn_count`` when rolling back the latest persisted turn."""
        if self.turn_count == turn:
            self.turn_count = max(0, self.turn_count - 1)
            self.save_progress_metadata()

    def increment_session(self) -> int:
        """Increment and return the campaign session counter."""
        self.session_number += 1
        return self.session_number

    async def load(
        self,
        campaign_name: str,
        *,
        settings: Settings,
        retrieval: MemoryRetrieval,
        graph_factory: GraphFactory,
    ) -> None:
        """Initialise stores, progress metadata, and the Graphiti store for *campaign_name*."""
        self.campaign_name = campaign_name
        self.progress = 0
        self.session_number = 0
        self.turn_count = 0

        campaign_path = self.campaign_dir()
        campaign_path.mkdir(parents=True, exist_ok=True)

        self.session = SessionStore(campaign_path, window=settings.session_window)
        self.session.load()

        self.character_state = CharacterStateStore(campaign_path)
        self.character_state.load()

        progress_path = campaign_path / "progress.json"
        if progress_path.exists():
            data = json.loads(progress_path.read_text(encoding="utf-8"))
            self.progress = int(data.get("section", 0))
            self.session_number = int(data.get("session_number", 0))
            self.turn_count = int(data.get("turn", 0))

        retrieval.load_stores(campaign_path)

        db_path = campaign_path / "graphiti.kuzu"
        graph, embedder = graph_factory(db_path, settings)
        retrieval.embedder = embedder
        self.graph = graph
        await self.graph.setup()

    def reset_session(self) -> None:
        """Clear the short-term session window while preserving long-term memory."""
        assert self.session is not None, "Call load() before reset_session()"
        self.session.clear()

    async def full_reset(
        self,
        *,
        settings: Settings,
        ingestion: MemoryIngestion,
        retrieval: MemoryRetrieval,
        health: MemoryHealthTracker,
        graph_factory: GraphFactory,
    ) -> None:
        """Wipe session, graph database, summaries, metadata, and caches."""
        await ingestion.flush()
        self.reset_session()
        ingestion.reset()
        retrieval.reset()
        health.clear_all()
        self.progress = 0
        self.session_number = 0
        self.turn_count = 0

        if self.graph is not None:
            await self.graph.close()
            self.graph = None

        campaign_dir = self.campaign_dir()
        db_path = campaign_dir / "graphiti.kuzu"
        gc.collect()  # encourage GC to release Kuzu file handles on Windows
        if db_path.exists():
            if db_path.is_dir():
                shutil.rmtree(db_path)
            else:
                db_path.unlink()
        for suffix in (".wal", ".shadow", ".lock"):
            sidecar = db_path.with_name(f"{db_path.name}{suffix}")
            if sidecar.exists():
                sidecar.unlink()

        progress_path = campaign_dir / "progress.json"
        if progress_path.exists():
            progress_path.unlink()
        for cache_name in ("campaign_chunks.pkl", "campaign_index.pkl"):
            cache_file = campaign_dir / cache_name
            if cache_file.exists():
                cache_file.unlink()

        if self.character_state is not None:
            self.character_state.clear()
        else:
            state_file = campaign_dir / "character_state.json"
            if state_file.exists():
                state_file.unlink()

        graph, embedder = graph_factory(db_path, settings)
        retrieval.embedder = embedder
        self.graph = graph
        await self.graph.setup()
