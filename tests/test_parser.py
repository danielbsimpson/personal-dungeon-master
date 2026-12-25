"""Tests for the campaign parser (Phase 3)."""

from __future__ import annotations

import pytest

from src.campaign.loader import load_campaigns
from src.campaign.parser import (
    ParsedCampaign,
    _split_scenes,
    parse_campaign,
    parse_characters,
    split_party,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures — parse the example campaign once per test session
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def example_campaign():
    from src.config import settings

    campaigns = load_campaigns(settings.campaigns_dir)
    return next(c for c in campaigns if c.name == "example-campaign")


@pytest.fixture(scope="module")
def parsed(example_campaign) -> ParsedCampaign:
    return parse_campaign(example_campaign)


# ─────────────────────────────────────────────────────────────────────────────
# Character tests
# ─────────────────────────────────────────────────────────────────────────────


class TestParseCharacter:
    def test_name(self, parsed):
        assert parsed.character.name == "Torben Ashford"

    def test_level(self, parsed):
        assert parsed.character.level == 2

    def test_class(self, parsed):
        assert parsed.character.character_class == "Wizard"

    def test_subclass_contains_divination(self, parsed):
        assert "Divination" in parsed.character.subclass

    def test_hit_points(self, parsed):
        assert parsed.character.hit_points == 14

    def test_armor_class(self, parsed):
        assert parsed.character.armor_class == 12

    def test_speed(self, parsed):
        assert parsed.character.speed == 30

    def test_proficiency_bonus(self, parsed):
        assert parsed.character.proficiency_bonus == 2

    def test_ability_scores(self, parsed):
        scores = parsed.character.ability_scores
        assert scores.strength == 10
        assert scores.dexterity == 14
        assert scores.constitution == 12
        assert scores.intelligence == 16
        assert scores.wisdom == 13
        assert scores.charisma == 11

    def test_saving_throws_present(self, parsed):
        st = parsed.character.saving_throws
        assert "Intelligence" in st
        assert st["Intelligence"] == 5

    def test_skills_present(self, parsed):
        assert "Arcana" in parsed.character.skills
        assert parsed.character.skills["Arcana"] == 5

    def test_spellcasting_ability(self, parsed):
        assert parsed.character.spellcasting_ability == "Intelligence"

    def test_spell_save_dc(self, parsed):
        assert parsed.character.spell_save_dc == 13

    def test_spell_attack_bonus(self, parsed):
        assert parsed.character.spell_attack_bonus == 5

    def test_cantrips(self, parsed):
        assert "Mage Hand" in parsed.character.cantrips
        assert "Minor Illusion" in parsed.character.cantrips

    def test_spells_prepared(self, parsed):
        assert "Detect Magic" in parsed.character.spells_prepared
        assert "Shield" in parsed.character.spells_prepared

    def test_spell_slots(self, parsed):
        assert parsed.character.spell_slots.get("1st") == 3

    def test_equipment_present(self, parsed):
        items = [e["item"] for e in parsed.character.equipment]
        assert any("Quarterstaff" in i for i in items)

    def test_features_present(self, parsed):
        names = [f["name"] for f in parsed.character.features]
        assert any("Portent" in n for n in names)
        assert any("Researcher" in n for n in names)

    def test_raw_markdown_non_empty(self, parsed):
        assert len(parsed.character.raw_markdown) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Creature tests
# ─────────────────────────────────────────────────────────────────────────────


class TestParseCreatures:
    def test_creature_count(self, parsed):
        # Vault Ooze, Coldstone's Warden, Millhaven Watch Guard
        assert len(parsed.creatures) == 3

    def test_vault_ooze_name(self, parsed):
        names = [c.name for c in parsed.creatures]
        assert "Vault Ooze" in names

    def test_warden_name(self, parsed):
        names = [c.name for c in parsed.creatures]
        assert any("Warden" in n for n in names)

    def test_vault_ooze_ac(self, parsed):
        ooze = next(c for c in parsed.creatures if c.name == "Vault Ooze")
        assert ooze.ac == 8

    def test_vault_ooze_hp(self, parsed):
        ooze = next(c for c in parsed.creatures if c.name == "Vault Ooze")
        assert ooze.hit_points == 22

    def test_warden_hp(self, parsed):
        warden = next(c for c in parsed.creatures if "Warden" in c.name)
        assert warden.hit_points == 60

    def test_warden_ac(self, parsed):
        warden = next(c for c in parsed.creatures if "Warden" in c.name)
        assert warden.ac == 20

    def test_creature_type_parsed(self, parsed):
        ooze = next(c for c in parsed.creatures if c.name == "Vault Ooze")
        assert "Ooze" in ooze.creature_type

    def test_vault_ooze_traits(self, parsed):
        ooze = next(c for c in parsed.creatures if c.name == "Vault Ooze")
        assert len(ooze.traits) >= 2
        trait_names = [t["name"] for t in ooze.traits]
        assert any("Amorphous" in n for n in trait_names)

    def test_vault_ooze_actions(self, parsed):
        ooze = next(c for c in parsed.creatures if c.name == "Vault Ooze")
        assert len(ooze.actions) >= 1

    def test_warden_ability_scores(self, parsed):
        warden = next(c for c in parsed.creatures if "Warden" in c.name)
        assert warden.ability_scores is not None
        assert warden.ability_scores.strength == 18

    def test_warden_condition_immunities(self, parsed):
        warden = next(c for c in parsed.creatures if "Warden" in c.name)
        assert len(warden.condition_immunities) > 0

    def test_warden_encounter_notes_non_empty(self, parsed):
        warden = next(c for c in parsed.creatures if "Warden" in c.name)
        assert len(warden.encounter_notes) > 0

    def test_vault_ooze_encounter_notes_non_empty(self, parsed):
        ooze = next(c for c in parsed.creatures if c.name == "Vault Ooze")
        assert len(ooze.encounter_notes) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Scene splitting tests
# ─────────────────────────────────────────────────────────────────────────────


class TestSplitScenes:
    def test_scene_count(self, parsed):
        assert len(parsed.scenes) == 3

    def test_scene_title_content(self, parsed):
        assert "Millhaven" in parsed.scene_titles[0]

    def test_all_scenes_non_empty(self, parsed):
        for scene in parsed.scenes:
            assert len(scene.strip()) > 0

    def test_scene_text_contains_header(self, parsed):
        # Each scene text should start with its ## SCENE header
        assert parsed.scenes[0].startswith("## SCENE 1")

    def test_no_scene_markers_returns_single_scene(self):
        titles, scenes = _split_scenes("No scene markers here.\nJust plain text.")
        assert len(scenes) == 1
        assert titles == ["Scene 1"]


# ─────────────────────────────────────────────────────────────────────────────
# Integration test
# ─────────────────────────────────────────────────────────────────────────────


class TestParseCampaignIntegration:
    def test_summary_non_empty(self, parsed):
        assert len(parsed.summary) > 0

    def test_summary_contains_campaign_title(self, parsed):
        assert "Mira Coldstone" in parsed.summary

    def test_raw_book_non_empty(self, parsed):
        assert len(parsed.raw_book) > 0

    def test_returns_parsed_campaign_type(self, parsed):
        assert isinstance(parsed, ParsedCampaign)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-character / party support (Phase 15)
# ─────────────────────────────────────────────────────────────────────────────

_PARTY_MD = """# Aldric

Aldric is a stalwart fighter.

## Character Overview

| Field | Value |
| --- | --- |
| Class | Fighter |
| Level | 3 |
| Hit Points | 28 |
| Armor Class | 18 |

## Core Stats

| Stat | Score | Modifier |
| --- | --- | --- |
| Strength | 16 | +3 |

# Mira

Mira is a cunning wizard.

## Character Overview

| Field | Value |
| --- | --- |
| Class | Wizard |
| Level | 3 |
| Hit Points | 18 |
| Armor Class | 12 |

## Core Stats

| Stat | Score | Modifier |
| --- | --- | --- |
| Intelligence | 17 | +3 |
"""


class TestSplitParty:
    def test_single_character_file_is_one_block(self, example_campaign):
        markdown = example_campaign.character_path.read_text(encoding="utf-8")
        blocks = split_party(markdown)
        assert len(blocks) == 1
        assert blocks[0] == markdown

    def test_two_h1_headings_split_into_two_blocks(self):
        blocks = split_party(_PARTY_MD)
        assert len(blocks) == 2
        assert blocks[0].startswith("# Aldric")
        assert blocks[1].startswith("# Mira")

    def test_no_heading_is_single_block(self):
        assert split_party("Just some text, no headings.") == ["Just some text, no headings."]


class TestParseCharacters:
    def test_single_character_matches_parse_character(self, example_campaign, parsed):
        markdown = example_campaign.character_path.read_text(encoding="utf-8")
        chars = parse_characters(markdown)
        assert len(chars) == 1
        assert chars[0].name == parsed.character.name == "Torben Ashford"

    def test_party_names_come_from_h1(self):
        chars = parse_characters(_PARTY_MD)
        assert [c.name for c in chars] == ["Aldric", "Mira"]

    def test_party_stats_parsed_per_member(self):
        chars = parse_characters(_PARTY_MD)
        aldric, mira = chars
        assert aldric.character_class == "Fighter"
        assert aldric.hit_points == 28
        assert mira.character_class == "Wizard"
        assert mira.hit_points == 18

    def test_empty_or_unstructured_character_sheet_returns_empty_list(self):
        assert parse_characters("") == []
        assert parse_characters("   \n\n  ") == []
        assert parse_characters("no headings or stats here") == []

    def test_parse_campaign_raises_on_empty_character_sheet(self, tmp_path):
        from src.campaign.loader import Campaign

        camp_dir = tmp_path / "empty"
        camp_dir.mkdir()
        (camp_dir / "README.md").write_text("# Empty\n", encoding="utf-8")
        (camp_dir / "character.md").write_text("", encoding="utf-8")
        (camp_dir / "creature.md").write_text("", encoding="utf-8")
        (camp_dir / "empty.txt").write_text("## SCENE 1 — Start\nHi.", encoding="utf-8")
        camp = Campaign(
            name="empty",
            path=camp_dir,
            readme_path=camp_dir / "README.md",
            character_path=camp_dir / "character.md",
            creature_path=camp_dir / "creature.md",
            book_path=camp_dir / "empty.txt",
        )
        with pytest.raises(ValueError, match="empty"):
            parse_campaign(camp)


class TestParsedCampaignAccessor:
    def test_character_property_returns_first_member(self, parsed):
        assert parsed.character is parsed.characters[0]

    def test_characters_list_populated(self, parsed):
        assert len(parsed.characters) == 1


# ─────────────────────────────────────────────────────────────────────────────
# Anansi the Spider & validator alignment (Ticket #8)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def anansi_campaign():
    from src.config import settings

    campaigns = load_campaigns(settings.campaigns_dir)
    return next(c for c in campaigns if c.name == "Anansi the Spider")


@pytest.fixture(scope="module")
def anansi_parsed(anansi_campaign) -> ParsedCampaign:
    return parse_campaign(anansi_campaign)


class TestAnansiCampaignParsing:
    def test_scenes_split_into_chronological_acts_and_hide_spoilers(self, anansi_parsed):
        from src.dm.spoiler_guard import revealed_text

        assert len(anansi_parsed.scenes) == 4
        assert "Act 0" in anansi_parsed.scene_titles[0]
        assert "Act 1" in anansi_parsed.scene_titles[1]
        assert "Act 2" in anansi_parsed.scene_titles[2]
        assert "Act 3" in anansi_parsed.scene_titles[3]

        at_start = revealed_text(anansi_parsed.scenes, 0)
        assert "Kumasi's Edge" in at_start
        # Pre-Session Setup before Act 0 must be preserved
        assert "Pre-Session Setup" in anansi_parsed.scenes[0]
        assert "secretly want most" in at_start
        # Act 1 riddles, Act 2 twist, and Act 3 resolution must be hidden at progress 0
        assert "Riddle the First" not in at_start
        assert "The Task of Words" not in at_start
        assert "Who am I?" not in at_start
        assert "Thread of the Spider King" not in at_start

    def test_readme_summary_is_spoiler_safe(self, anansi_parsed):
        summary = anansi_parsed.summary
        for spoiler in (
            "Act 1",
            "Act 2",
            "Act 3",
            "The Twist",
            "open since they arrived",
            "The Archivist",
            "The Dreamer",
            "Thread of the Spider King",
            "silk tied to",
            "Granddaughter",
            "granddaughter",
        ):
            assert spoiler not in summary, f"Spoiler leaked in README.md: {spoiler}"

    def test_creatures_extracted_accurately_without_headers(self, anansi_parsed):
        names = [c.name for c in anansi_parsed.creatures]
        assert names == [
            "Swarm of Spiders",
            "Giant Spider",
            "Ettercap",
            "Phase Spider",
            "Anansi",
        ]

        by_name = {c.name: c for c in anansi_parsed.creatures}
        assert by_name["Swarm of Spiders"].ac == 12
        assert by_name["Swarm of Spiders"].hit_points == 22
        assert by_name["Swarm of Spiders"].ability_scores is not None
        assert by_name["Swarm of Spiders"].ability_scores.dexterity == 13
        assert any(a["name"] == "Bites" for a in by_name["Swarm of Spiders"].actions)
        assert "Story-Vault" in by_name["Swarm of Spiders"].encounter_notes

        assert by_name["Giant Spider"].ac == 14
        assert by_name["Giant Spider"].hit_points == 26
        assert any(a["name"] == "Bite" for a in by_name["Giant Spider"].actions)

        assert by_name["Ettercap"].ac == 13
        assert by_name["Ettercap"].hit_points == 44

        assert by_name["Phase Spider"].ac == 13
        assert by_name["Phase Spider"].hit_points == 32
        assert any(t["name"] == "Ethereal Jaunt" for t in by_name["Phase Spider"].traits)

        anansi = by_name["Anansi"]
        assert anansi.ac == 15
        assert anansi.hit_points == 117
        assert anansi.ability_scores is not None
        assert anansi.ability_scores.intelligence == 22
        innate = next(t for t in anansi.traits if "Innate Spellcasting" in t["name"])
        assert "Detect Thoughts" in innate["description"]
        assert any(a["name"] == "Vanishing Act" for a in anansi.actions)
        assert any(a["name"].startswith("Step") for a in anansi.actions)

    def test_character_is_valid_hero_and_npc_notes_preserved(self, anansi_parsed):
        hero = anansi_parsed.character
        assert hero.name != "Quick Reference (All Characters)"
        assert hero.name == "Kweku Mensah"
        assert hero.hit_points > 0
        assert hero.armor_class > 0
        assert 5 <= hero.level <= 7
        assert hero.character_class == "Bard"
        assert hero.spell_slots

        npc_notes = anansi_parsed.npc_notes
        for npc in ("Elder Kofi", "Yaa", "The Archivist", "The Dreamer", "Anansi"):
            assert npc in npc_notes

    async def test_dm_context_includes_hero_and_npc_reference(self, anansi_parsed):
        from unittest.mock import AsyncMock, MagicMock

        from src.dm.context_builder import build_system_prompt
        from src.rules.loader import RulesReference

        rules = RulesReference(edition="5e", sections={"core": "## Core\nCheck rules."})
        memory = MagicMock()
        memory.campaign_progress = 0
        memory.get_context = AsyncMock(return_value="")

        prompt_0 = await build_system_prompt(anansi_parsed, rules, memory)
        party_section = prompt_0.split("## PARTY\n\n", 1)[1].split(
            "\n\n---\n\n## CREATURE REFERENCE", 1
        )[0]
        assert "Kweku Mensah" in party_section
        assert "Quick Reference (All Characters)" not in party_section
        assert "## NPC REFERENCE" in prompt_0
        summary_section = prompt_0.split("## CAMPAIGN SUMMARY\n\n", 1)[1].split(
            "\n\n---\n\n## PARTY", 1
        )[0]
        npc_section = prompt_0.split("## NPC REFERENCE\n\n", 1)[1].split(
            "\n\n---\n\n## CAMPAIGN BOOK", 1
        )[0]
        book_section = prompt_0.split("## CAMPAIGN BOOK", 1)[1]
        assert "Elder Kofi" in npc_section
        assert "Anansi" in npc_section
        # Progress 0 hides Act 1-3 twists from summary, NPC reference, and book
        for spoiler in (
            "The Archivist",
            "The Dreamer",
            "Riddle the First",
            "open since they arrived",
            "The Silk Thread",
            "silk tied to",
        ):
            assert spoiler not in summary_section, f"Summary spoiler leaked: {spoiler}"
            assert spoiler not in npc_section, f"NPC spoiler leaked: {spoiler}"
            assert spoiler not in book_section, f"Book spoiler leaked: {spoiler}"

        # Resolution twists must not appear anywhere in prompt_0
        for twist in (
            "Riddle the First",
            "open since they arrived",
            "The Silk Thread",
            "silk tied to",
        ):
            assert twist not in prompt_0, f"Progress-0 twist leaked: {twist}"

        memory.campaign_progress = 1
        prompt_1 = await build_system_prompt(anansi_parsed, rules, memory)
        npc_1 = prompt_1.split("## NPC REFERENCE\n\n", 1)[1].split(
            "\n\n---\n\n## CAMPAIGN BOOK", 1
        )[0]
        assert "The Archivist" in npc_1
        assert "The Dreamer" in npc_1
        assert "The Silk Thread" not in npc_1

        memory.campaign_progress = 3
        prompt_3 = await build_system_prompt(anansi_parsed, rules, memory)
        npc_3 = prompt_3.split("## NPC REFERENCE\n\n", 1)[1].split(
            "\n\n---\n\n## CAMPAIGN BOOK", 1
        )[0]
        assert "The Silk Thread" in npc_3


class TestCampaignValidatorAlignment:
    def test_validator_passes_all_bundled_campaigns(self):
        from scripts.validate_campaign import validate_campaign
        from src.config import settings

        assert validate_campaign(settings.campaigns_dir / "example-campaign") is True
        assert validate_campaign(settings.campaigns_dir / "Anansi the Spider") is True

    def test_validator_rejects_plural_filenames_loader_cannot_load(self, tmp_path):
        from scripts.validate_campaign import _check_required_files

        camp = tmp_path / "plural-camp"
        camp.mkdir()
        (camp / "README.md").write_text("# Plural\n", encoding="utf-8")
        (camp / "characters.md").write_text("## Hero\n", encoding="utf-8")
        (camp / "creatures.md").write_text("## Beast\n", encoding="utf-8")
        (camp / "plural-camp.txt").write_text("## SCENE 1 — Start\nGo.\n", encoding="utf-8")

        errors = _check_required_files(camp)
        assert any("character.md" in e for e in errors)
        assert any("creature.md" in e for e in errors)

    def test_validator_flags_zero_hp_character(self, tmp_path):
        from scripts.validate_campaign import _check_character

        camp = tmp_path / "zero-hp"
        camp.mkdir()
        (camp / "character.md").write_text(
            "## Broken Hero\n\n## Character Overview\n\n| Field | Value |\n|---|---|\n| Class | Fighter |\n| Level | 1 |\n| Hit Points | 0 |\n| Armor Class | 12 |\n",
            encoding="utf-8",
        )
        errors, _warnings = _check_character(camp)
        assert any("Hit Points" in e or "HP" in e for e in errors)

    def test_validator_warns_when_book_lacks_structured_scene_headings(self, tmp_path):
        from scripts.validate_campaign import _check_campaign_book

        camp = tmp_path / "flat-book"
        camp.mkdir()
        (camp / "flat-book.txt").write_text(
            "## Overview\n\nJust lore with no scene or act markers.\n",
            encoding="utf-8",
        )
        _errors, warnings = _check_campaign_book(camp)
        assert any("scene" in w.lower() or "act" in w.lower() for w in warnings)

    def test_has_structured_scene_headings(self):
        from src.campaign.parser import has_structured_scene_headings

        assert has_structured_scene_headings("## SCENE 1 — Intro\nHi.") is True
        assert has_structured_scene_headings("### Act 0 — The Bargain\nHi.") is True
        assert has_structured_scene_headings("## Overview\nJust text.") is False
