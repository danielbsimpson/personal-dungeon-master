"""Tests for the campaign loader (Phase 3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.campaign.loader import Campaign, load_campaigns

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_valid_campaign(base: Path, name: str) -> Path:
    """Create a minimal valid campaign folder under *base*."""
    folder = base / name
    folder.mkdir()
    (folder / "README.md").write_text(f"# {name}", encoding="utf-8")
    (folder / "character.md").write_text("## Hero\n", encoding="utf-8")
    (folder / "creature.md").write_text("## Beast\n", encoding="utf-8")
    (folder / f"{name}.txt").write_text("## SCENE 1 — Start\nScene text.\n", encoding="utf-8")
    return folder


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────


class TestLoadCampaigns:
    def test_finds_example_campaign(self):
        """The real campaigns/ directory must contain the example campaign."""
        from src.config import settings

        campaigns = load_campaigns(settings.campaigns_dir)
        names = [c.name for c in campaigns]
        assert "example-campaign" in names

    def test_returns_campaign_dataclasses(self):
        from src.config import settings

        campaigns = load_campaigns(settings.campaigns_dir)
        assert all(isinstance(c, Campaign) for c in campaigns)

    def test_all_paths_exist(self):
        from src.config import settings

        campaigns = load_campaigns(settings.campaigns_dir)
        for c in campaigns:
            assert c.readme_path.exists(), f"{c.readme_path} missing"
            assert c.character_path.exists(), f"{c.character_path} missing"
            assert c.creature_path.exists(), f"{c.creature_path} missing"
            assert c.book_path.exists(), f"{c.book_path} missing"

    def test_campaign_name_matches_folder(self, tmp_path):
        _make_valid_campaign(tmp_path, "my-campaign")
        campaigns = load_campaigns(tmp_path)
        assert campaigns[0].name == "my-campaign"

    def test_invalid_campaign_excluded_when_valid_one_present(self, tmp_path):
        """A folder missing required files is silently excluded if others are valid."""
        _make_valid_campaign(tmp_path, "good-campaign")

        # Broken campaign — no character.md and no .txt file
        bad = tmp_path / "bad-campaign"
        bad.mkdir()
        (bad / "README.md").write_text("# Bad", encoding="utf-8")
        (bad / "creature.md").write_text("## Beast\n", encoding="utf-8")

        campaigns = load_campaigns(tmp_path)
        assert len(campaigns) == 1
        assert campaigns[0].name == "good-campaign"

    def test_empty_dir_raises_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="No valid campaigns"):
            load_campaigns(tmp_path)

    def test_nonexistent_dir_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_campaigns(tmp_path / "does-not-exist")

    def test_all_broken_campaigns_error_includes_folder_name(self, tmp_path):
        broken = tmp_path / "broken-campaign"
        broken.mkdir()
        (broken / "README.md").write_text("# Broken", encoding="utf-8")
        # Missing character.md, creature.md, and .txt

        with pytest.raises(ValueError, match="broken-campaign"):
            load_campaigns(tmp_path)

    def test_multiple_campaigns_returned_sorted(self, tmp_path):
        _make_valid_campaign(tmp_path, "campaign-b")
        _make_valid_campaign(tmp_path, "campaign-a")
        campaigns = load_campaigns(tmp_path)
        assert [c.name for c in campaigns] == ["campaign-a", "campaign-b"]

    def test_empty_character_sheet_rejected_on_load(self, tmp_path):
        folder = _make_valid_campaign(tmp_path, "empty-char")
        (folder / "character.md").write_text("   \n\n  ", encoding="utf-8")
        with pytest.raises(ValueError, match="empty-char"):
            load_campaigns(tmp_path)

    def test_invalid_character_sheet_excluded_when_valid_campaign_present(self, tmp_path):
        _make_valid_campaign(tmp_path, "valid-camp")
        bad = _make_valid_campaign(tmp_path, "bad-char")
        (bad / "character.md").write_text("Just prose, no character heading or stats.", encoding="utf-8")
        campaigns = load_campaigns(tmp_path)
        assert [c.name for c in campaigns] == ["valid-camp"]

    def test_validate_party_raises_on_empty_or_unparseable_markdown(self):
        from src.campaign.loader import validate_party

        for bad in ("", "   \n", "no headings or stats"):
            with pytest.raises(ValueError, match="character"):
                validate_party(bad)

        validate_party("## Hero\n")


class TestEnrichCampaignCache:
    @pytest.mark.asyncio
    async def test_uses_canonical_folder_name_not_readme_title(self, tmp_path):
        from src.campaign.loader import enrich_campaign
        from src.campaign.parser import parse_campaign

        campaigns_dir = tmp_path / "campaigns"
        campaigns_dir.mkdir(parents=True, exist_ok=True)
        folder = _make_valid_campaign(campaigns_dir, "safe-folder")
        # Re-write README with Windows-illegal path characters
        (folder / "README.md").write_text(
            "# Title: With / Illegal? Chars*\nA test summary.",
            encoding="utf-8",
        )
        meta = load_campaigns(tmp_path / "campaigns")[0]
        parsed = parse_campaign(meta)

        async def _embed(texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0] for _ in texts]

        async def _summarise(prompt: str) -> str:
            return "Summary."

        memory_dir = tmp_path / "memory"
        await enrich_campaign(
            parsed=parsed,
            embed_fn=_embed,
            summarise_fn=_summarise,
            memory_dir=memory_dir,
        )

        cache_dir = memory_dir / "safe-folder"
        assert (cache_dir / "campaign_chunks.pkl").exists()
        assert (cache_dir / "campaign_index.pkl").exists()
        assert all(c.scene_index == 0 for c in parsed.chunks)

    @pytest.mark.asyncio
    async def test_rebuilds_legacy_chunks_without_scene_index(self, tmp_path):
        import pickle

        from src.campaign.chunker import CampaignChunk
        from src.campaign.loader import enrich_campaign
        from src.campaign.parser import parse_campaign

        campaigns_dir = tmp_path / "campaigns"
        campaigns_dir.mkdir()
        _make_valid_campaign(campaigns_dir, "legacy-camp")
        meta = load_campaigns(campaigns_dir)[0]
        parsed = parse_campaign(meta)

        memory_dir = tmp_path / "memory"
        cache_dir = memory_dir / "legacy-camp"
        cache_dir.mkdir(parents=True)
        legacy = [
            CampaignChunk(
                index=0,
                text="Old chunk.",
                scene_header="Scene 1",
                act="Act 1",
                start_char=0,
                end_char=10,
                scene_index=None,
            )
        ]
        (cache_dir / "campaign_chunks.pkl").write_bytes(pickle.dumps(legacy))

        async def _embed(texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0] for _ in texts]

        async def _summarise(prompt: str) -> str:
            return "Summary."

        await enrich_campaign(
            parsed=parsed,
            embed_fn=_embed,
            summarise_fn=_summarise,
            memory_dir=memory_dir,
            campaign_name="legacy-camp",
        )
        assert parsed.chunks
        assert all(c.scene_index is not None for c in parsed.chunks)
