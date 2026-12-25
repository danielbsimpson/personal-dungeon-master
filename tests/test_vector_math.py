"""Tests for shared vector math utilities and consumer deduplication."""

from __future__ import annotations

import numpy as np
import pytest

from src.campaign import chunker, index, segment_extractor
from src.campaign.chunker import CampaignChunk, semantic_chunk
from src.campaign.index import ActSummary, CampaignIndex
from src.campaign.segment_extractor import extract_segments
from src.dm.memory import memo_rag, raptor
from src.dm.memory.memo_rag import MemoRAGStore, MemoryClue
from src.dm.memory.raptor import RaptorNode, RaptorTree
from src.vector_math import cosine_similarity


class TestCosineSimilarity:
    def test_identical_vectors_return_one(self) -> None:
        assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(
            1.0, abs=1e-6
        )

    def test_orthogonal_vectors_return_zero(self) -> None:
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0

    def test_opposite_vectors_return_negative_one(self) -> None:
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(
            -1.0, abs=1e-6
        )

    def test_known_worked_example(self) -> None:
        assert cosine_similarity([3.0, 4.0], [4.0, 3.0]) == pytest.approx(
            0.96, abs=1e-6
        )

    def test_zero_norm_vectors_return_zero(self) -> None:
        assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
        assert cosine_similarity([1.0, 2.0], [0.0, 0.0]) == 0.0
        assert cosine_similarity([0.0, 0.0], [0.0, 0.0]) == 0.0

    def test_empty_vectors_return_zero(self) -> None:
        assert cosine_similarity([], []) == 0.0
        assert cosine_similarity([], [1.0]) == 0.0
        assert cosine_similarity([1.0], []) == 0.0

    def test_mixed_input_types_match_float32_result(self) -> None:
        list_a = [3.0, 4.0]
        list_b = [4.0, 3.0]
        f32_a = np.array(list_a, dtype=np.float32)
        f64_b = np.array(list_b, dtype=np.float64)

        expected = cosine_similarity(f32_a, np.array(list_b, dtype=np.float32))
        assert cosine_similarity(list_a, f32_a) == pytest.approx(1.0, abs=1e-6)
        assert cosine_similarity(list_a, f64_b) == pytest.approx(expected, abs=1e-6)
        assert cosine_similarity(f32_a, list_b) == pytest.approx(expected, abs=1e-6)


class TestConsumersUseSharedCosineSimilarity:
    def test_no_local_cosine_helpers_remain(self) -> None:
        for mod in (chunker, index, segment_extractor, memo_rag, raptor):
            assert not hasattr(mod, "_cosine"), f"{mod.__name__} still defines _cosine"

    async def test_semantic_chunk_handles_zero_norm_embeddings(self) -> None:
        async def _zero_embed(texts: list[str]) -> list[list[float]]:
            return [[0.0, 0.0, 0.0] for _ in texts]

        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunks = await semantic_chunk(
            text, _zero_embed, breakpoint_threshold=0.5, min_chunk_sentences=1
        )
        assert len(chunks) == 4

    def test_campaign_index_handles_zero_norm_embeddings(self) -> None:
        c0 = CampaignChunk(
            index=0, text="Alpha", scene_header="S1", act="Act 1", start_char=0, end_char=5
        )
        idx = CampaignIndex(
            act_summaries=[
                ActSummary(act="Act 1", summary_text="Sum", chunk_indices=[0], embedding=[0.0, 0.0])
            ],
            chunks=[c0],
            chunk_embeddings=[[0.0, 0.0]],
        )
        results = idx.retrieve(query_embedding=[0.0, 0.0], progress_index=0)
        assert results == [c0]

    def test_extract_segments_handles_zero_norm_embeddings(self) -> None:
        c0 = CampaignChunk(
            index=0, text="Alpha", scene_header="S1", act="Act 1", start_char=0, end_char=5
        )
        c1 = CampaignChunk(
            index=1, text="Beta", scene_header="S1", act="Act 1", start_char=6, end_char=10
        )
        segments = extract_segments(
            retrieved=[c0],
            all_chunks=[c0, c1],
            all_embeddings=[[0.0, 0.0], [1.0, 0.0]],
            adjacency_threshold=0.5,
        )
        assert segments == ["Alpha"]

    def test_memorag_handles_zero_norm_embeddings(self) -> None:
        store = MemoRAGStore(
            clues=[MemoryClue(clue_id=0, text="Zero clue", session=1, embedding=[0.0, 0.0])]
        )
        results = store.retrieve_clues([0.0, 0.0], top_k=1)
        assert len(results) == 1
        assert results[0].text == "Zero clue"

    def test_raptor_handles_zero_norm_embeddings(self) -> None:
        tree = RaptorTree(
            nodes=[
                RaptorNode(node_id=0, level=0, text="Zero node", embedding=[0.0, 0.0], children=[])
            ]
        )
        results = tree.search([0.0, 0.0], top_k=1)
        assert len(results) == 1
        assert results[0].text == "Zero node"
