"""Tests for mutable live character & party state tracking (Ticket #7)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.campaign.loader import load_campaigns
from src.campaign.parser import AbilityScores, Character, ParsedCampaign, parse_campaign
from src.dm.context_builder import build_system_prompt
from src.dm.dungeon_master import DungeonMaster
from src.dm.memory.character_state import (
    CharacterLiveState,
    CharacterStateStore,
    effective_inventory,
)
from src.dm.memory.manager import MemoryManager
from src.dm.memory.session_store import SessionStore
from src.interface import cli
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState


def _wizard() -> Character:
    return Character(
        name="Torben Ashford",
        character_class="Wizard",
        subclass="School of Divination",
        level=2,
        race="Human",
        hit_points=14,
        armor_class=12,
        speed=30,
        proficiency_bonus=2,
        passive_perception=11,
        ability_scores=AbilityScores(intelligence=16, dexterity=14, constitution=12),
        spell_slots={"1st": 3},
        equipment=[
            {"item": "Quarterstaff", "notes": "1d6 bludgeoning"},
            {"item": "Belt Pouch", "notes": "8 gold pieces"},
        ],
        raw_markdown="",
    )


def _warlock() -> Character:
    return Character(
        name="Veyra",
        character_class="Warlock",
        level=3,
        race="Tiefling",
        hit_points=24,
        armor_class=13,
        speed=30,
        proficiency_bonus=2,
        passive_perception=12,
        ability_scores=AbilityScores(charisma=16, constitution=14),
        spell_slots={"2nd": 2},
        equipment=[{"item": "Dagger", "notes": "1d4 piercing"}],
        raw_markdown="",
    )


def _campaign(chars: list[Character] | None = None) -> ParsedCampaign:
    return ParsedCampaign(
        summary="A test adventure.",
        characters=chars or [_wizard()],
        creatures=[],
        scenes=["## SCENE 1 — Start\nYou stand at the gate."],
        scene_titles=["Start"],
        raw_book="## SCENE 1 — Start\nYou stand at the gate.",
        name="test-camp",
    )


def _rules() -> RulesReference:
    return RulesReference(edition="5e", sections={"core": "## Core\nCheck rules."})


def _make_memory(tmp_path: Path) -> MemoryManager:
    mock_graph = AsyncMock()
    mock_graph.search = AsyncMock(return_value="")
    mock_graph.close = AsyncMock()
    mock_graph.setup = AsyncMock()
    with (
        patch(
            "src.dm.memory.manager.build_graphiti_clients",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph),
    ):
        manager = MemoryManager(memory_dir=tmp_path)
        manager._campaign_name = "test-camp"
        campaign_dir = tmp_path / "test-camp"
        campaign_dir.mkdir(parents=True, exist_ok=True)
        manager._session = SessionStore(campaign_dir, window=20)
        manager._session.load()
        manager._character_state = CharacterStateStore(campaign_dir)
        manager._character_state.load()
        manager._graph = mock_graph
    return manager


class TestCharacterStateStore:
    def test_initializes_from_example_campaign_character(self, tmp_path: Path) -> None:
        meta = next(c for c in load_campaigns() if c.name == "example-campaign")
        parsed = parse_campaign(meta)
        store = CharacterStateStore(tmp_path)
        state = store.ensure(parsed.character)

        assert state.name == "Torben Ashford"
        assert state.current_hp == 14
        assert state.max_hp == 14
        assert state.temp_hp == 0
        assert state.spell_slots == {"1st": 3}
        assert state.max_spell_slots == {"1st": 3}
        assert state.gold == 8
        assert state.conditions == []
        assert state.inventory_added == []
        assert state.inventory_removed == []
        assert state.notes == []

    def test_hp_damage_temp_hp_heal_set_and_validation(self, tmp_path: Path) -> None:
        char = _wizard()
        store = CharacterStateStore(tmp_path)

        store.apply_hp(char, "temp 5")
        assert store.get(char.name).temp_hp == 5  # type: ignore[union-attr]

        # Damage absorbs temp HP first
        store.apply_hp(char, "-7")
        state = store.get(char.name)
        assert state is not None
        assert state.temp_hp == 0
        assert state.current_hp == 12

        # Healing caps at max HP
        store.apply_hp(char, "+10")
        assert store.get(char.name).current_hp == 14  # type: ignore[union-attr]

        # Damage clamps at 0
        store.apply_hp(char, "-99")
        assert store.get(char.name).current_hp == 0  # type: ignore[union-attr]

        # Explicit set value clamps at max HP
        store.apply_hp(char, "9")
        assert store.get(char.name).current_hp == 9  # type: ignore[union-attr]
        store.apply_hp(char, "50")
        assert store.get(char.name).current_hp == 14  # type: ignore[union-attr]

        for bad in ("", "abc", "temp -1", "temp abc", "-0", "+0", "1 2"):
            with pytest.raises(ValueError):
                store.apply_hp(char, bad)

    def test_spell_slots_use_restore_and_validation(self, tmp_path: Path) -> None:
        char = _wizard()
        store = CharacterStateStore(tmp_path)

        store.apply_slot(char, "1")
        assert store.get(char.name).spell_slots["1st"] == 2  # type: ignore[union-attr]

        store.apply_slot(char, "1st use")
        assert store.get(char.name).spell_slots["1st"] == 1  # type: ignore[union-attr]

        store.apply_slot(char, "1st -1")
        assert store.get(char.name).spell_slots["1st"] == 0  # type: ignore[union-attr]

        # Cannot spend below 0
        with pytest.raises(ValueError, match="Not enough"):
            store.apply_slot(char, "1st use")

        # Restore caps at max
        store.apply_slot(char, "1st restore")
        assert store.get(char.name).spell_slots["1st"] == 1  # type: ignore[union-attr]
        store.apply_slot(char, "1 +5")
        assert store.get(char.name).spell_slots["1st"] == 3  # type: ignore[union-attr]

        # Missing slot level and malformed expressions
        with pytest.raises(ValueError, match="no 2nd-level"):
            store.apply_slot(char, "2nd")
        for bad in ("", "0th", "10th", "1st dance", "1st 2 3"):
            with pytest.raises(ValueError):
                store.apply_slot(char, bad)

    def test_conditions_add_dedup_remove_and_validation(self, tmp_path: Path) -> None:
        char = _wizard()
        store = CharacterStateStore(tmp_path)

        store.apply_condition(char, "add Poisoned")
        store.apply_condition(char, "add poisoned")  # case-insensitive dedup
        assert store.get(char.name).conditions == ["Poisoned"]  # type: ignore[union-attr]

        store.apply_condition(char, "remove poisoned")
        assert store.get(char.name).conditions == []  # type: ignore[union-attr]

        with pytest.raises(ValueError, match="does not have condition"):
            store.apply_condition(char, "remove Blinded")
        for bad in ("", "add", "set Poisoned"):
            with pytest.raises(ValueError):
                store.apply_condition(char, bad)

    def test_rest_short_and_long(self, tmp_path: Path) -> None:
        wiz = _wizard()
        lock = _warlock()
        store = CharacterStateStore(tmp_path)

        store.apply_hp(wiz, "-8")  # 6/14
        store.apply_hp(wiz, "temp 4")
        store.apply_slot(wiz, "1st use")  # 2/3
        store.apply_rest(wiz, "short")
        wiz_state = store.get(wiz.name)
        assert wiz_state is not None
        assert wiz_state.current_hp == 10  # healed max(1, 8 // 2) = 4
        assert wiz_state.spell_slots["1st"] == 2  # non-Warlock keeps spent slot

        store.apply_rest(wiz, "short 2")
        assert store.get(wiz.name).current_hp == 12  # type: ignore[union-attr]

        store.apply_rest(wiz, "long")
        wiz_state = store.get(wiz.name)
        assert wiz_state is not None
        assert wiz_state.current_hp == 14
        assert wiz_state.temp_hp == 0
        assert wiz_state.spell_slots == {"1st": 3}

        # Warlock regains slots on short rest
        store.apply_slot(lock, "2nd use")
        assert store.get(lock.name).spell_slots["2nd"] == 1  # type: ignore[union-attr]
        store.apply_rest(lock, "short")
        assert store.get(lock.name).spell_slots["2nd"] == 2  # type: ignore[union-attr]

        for bad in ("", "nap", "long 5", "short -2", "short abc"):
            with pytest.raises(ValueError):
                store.apply_rest(wiz, bad)

    def test_loot_gold_and_items_and_validation(self, tmp_path: Path) -> None:
        char = _wizard()
        store = CharacterStateStore(tmp_path)

        store.apply_loot(char, "add 25 gp")
        assert store.get(char.name).gold == 33  # type: ignore[union-attr]
        store.apply_loot(char, "remove 10 gold")
        assert store.get(char.name).gold == 23  # type: ignore[union-attr]

        with pytest.raises(ValueError, match="only has 23 gp"):
            store.apply_loot(char, "remove 50 gp")

        store.apply_loot(char, "add Healing Potion")
        assert "Healing Potion" in store.get(char.name).inventory_added  # type: ignore[union-attr]
        store.apply_loot(char, "remove Quarterstaff")
        assert "Quarterstaff" in store.get(char.name).inventory_removed  # type: ignore[union-attr]

        inv_names = [e["item"] for e in effective_inventory(char, store.get(char.name))]  # type: ignore[arg-type]
        assert "Healing Potion" in inv_names
        assert "Quarterstaff" not in inv_names

        # Re-adding a removed base item restores it without duplicating
        store.apply_loot(char, "add quarterstaff")
        state = store.get(char.name)
        assert state is not None
        assert "Quarterstaff" not in state.inventory_removed
        assert "quarterstaff" not in [i.lower() for i in state.inventory_added]

        store.apply_loot(char, "remove healing potion")
        assert store.get(char.name).inventory_added == []  # type: ignore[union-attr]

        with pytest.raises(ValueError, match="not found"):
            store.apply_loot(char, "remove Invisible Crown")
        for bad in ("", "add", "swap Dagger", "add 0 gp", "add -5 gp"):
            with pytest.raises(ValueError):
                store.apply_loot(char, bad)

    def test_unwired_note_mutation_methods_removed(self) -> None:
        assert not hasattr(CharacterStateStore, "add_note")
        assert not hasattr(CharacterStateStore, "remove_note")

    def test_persists_across_reload_and_full_reset_does_not_mutate_character_md(
        self, tmp_path: Path
    ) -> None:
        meta = next(c for c in load_campaigns() if c.name == "example-campaign")
        original_md = meta.character_path.read_bytes()
        parsed = parse_campaign(meta)

        mem1 = _make_memory(tmp_path)
        assert mem1.character_state is not None
        mem1.character_state.apply_hp(parsed.character, "-5")
        mem1.character_state.apply_slot(parsed.character, "1st use")
        mem1.character_state.apply_condition(parsed.character, "add Frightened")
        mem1.character_state.apply_loot(parsed.character, "add Silver Key")

        # Reload in a fresh store pointing at the same folder
        state_file = tmp_path / "test-camp" / "character_state.json"
        assert state_file.exists()
        reloaded_store = CharacterStateStore(tmp_path / "test-camp")
        reloaded_store.load()
        loaded = reloaded_store.get("Torben Ashford")
        assert loaded is not None
        assert loaded.current_hp == 9
        assert loaded.spell_slots["1st"] == 2
        assert loaded.conditions == ["Frightened"]
        assert loaded.inventory_added == ["Silver Key"]

        # Raw JSON structure check
        raw = json.loads(state_file.read_text(encoding="utf-8"))
        assert "Torben Ashford" in raw["characters"]
        # character.md untouched
        assert meta.character_path.read_bytes() == original_md

    async def test_memory_manager_load_preserves_saved_character_state(
        self, tmp_path: Path
    ) -> None:
        char = _wizard()
        mem1 = _make_memory(tmp_path)
        assert mem1.character_state is not None
        mem1.character_state.apply_hp(char, "-5")

        mock_graph = AsyncMock()
        mock_graph.setup = AsyncMock()
        with (
            patch(
                "src.dm.memory.manager.build_graphiti_clients",
                return_value=(MagicMock(), MagicMock()),
            ),
            patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph),
        ):
            mem2 = MemoryManager(memory_dir=tmp_path)
            await mem2.load("test-camp")

        assert mem2.character_state is not None
        loaded = mem2.character_state.get(char.name)
        assert loaded is not None
        assert loaded.current_hp == 9

    async def test_full_reset_clears_character_state_file(self, tmp_path: Path) -> None:
        char = _wizard()
        mem = _make_memory(tmp_path)
        assert mem.character_state is not None
        mem.character_state.apply_hp(char, "-6")
        mem.character_state.apply_loot(char, "add Magic Ring")
        state_file = tmp_path / "test-camp" / "character_state.json"
        assert state_file.exists()

        mock_graph = mem._graph
        with (
            patch(
                "src.dm.memory.manager.build_graphiti_clients",
                return_value=(MagicMock(), MagicMock()),
            ),
            patch("src.dm.memory.manager.GraphitiStore", return_value=mock_graph),
        ):
            await mem.full_reset()

        assert not state_file.exists()
        assert mem.character_state.get(char.name) is None


class TestPromptInjectionAndDM:
    async def test_prompt_reflects_live_state_on_next_turn(self, tmp_path: Path) -> None:
        char = _wizard()
        mem = _make_memory(tmp_path)
        llm = MagicMock()
        llm.complete = MagicMock(return_value="You feel weakened.")
        llm.context_window = 8192
        dm = DungeonMaster(llm, _campaign([char]), _rules(), mem)

        dm.update_hp("-4")
        dm.update_hp("temp 3")
        dm.update_spell_slot("1st use")
        dm.update_condition("add Poisoned")
        dm.update_loot("add Ruby Ring")
        dm.update_loot("remove Quarterstaff")
        dm.get_character_state().notes.append("Injured in the vault")

        await dm.respond("I check my pouch.")
        sys_prompt = llm.complete.call_args[0][0][0]["content"]
        assert "10/14" in sys_prompt
        assert "+3 temp" in sys_prompt
        assert "1st: 2/3" in sys_prompt
        assert "Poisoned" in sys_prompt
        assert "8 gp" in sys_prompt
        assert "Ruby Ring" in sys_prompt
        assert "Quarterstaff" not in sys_prompt
        assert "Injured in the vault" in sys_prompt

    async def test_build_system_prompt_reads_store_when_states_arg_omitted(
        self, tmp_path: Path
    ) -> None:
        char = _wizard()
        mem = _make_memory(tmp_path)
        assert mem.character_state is not None
        mem.character_state.apply_hp(char, "-5")

        prompt = await build_system_prompt(
            _campaign([char]),
            _rules(),
            mem,
            state=NarrativeState.EXPLORATION,
        )
        assert "9/14" in prompt


class TestCLIAndWebCharacterState:
    def _run_cli(self, fn, *args, **kwargs) -> str:
        from io import StringIO

        from rich.console import Console

        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            fn(*args, **kwargs)
        finally:
            cli.console = orig
        return buf.getvalue()

    def test_cli_status_and_state_commands(self, tmp_path: Path) -> None:
        char = _wizard()
        mem = _make_memory(tmp_path)
        llm = MagicMock()
        llm.complete = MagicMock(return_value="ok")
        dm = DungeonMaster(llm, _campaign([char]), _rules(), mem)

        assert "10/14" in self._run_cli(cli._cmd_hp, dm, "-4")
        assert "temp" in self._run_cli(cli._cmd_hp, dm, "temp 5").lower()
        assert "2/3" in self._run_cli(cli._cmd_slot, dm, "1st use")
        assert "Poisoned" in self._run_cli(cli._cmd_condition, dm, "add Poisoned")
        assert "Sunstone" in self._run_cli(cli._cmd_loot, dm, "add Sunstone")
        assert "Usage: /hp" in self._run_cli(cli._cmd_hp, dm, "badinput")

        status_out = self._run_cli(
            cli._cmd_status,
            [char],
            0,
            dm.party_live_states(),
        )
        assert "10/14" in status_out
        assert "+5 temp" in status_out
        assert "1st 2/3" in status_out
        assert "Poisoned" in status_out
        assert "Sunstone" in status_out
        assert "8 gp" in status_out

        assert "14/14" in self._run_cli(cli._cmd_rest, dm, "long")
        assert dm.get_character_state().spell_slots["1st"] == 3

    def test_web_command_api_state_tracking(self, tmp_path: Path) -> None:
        from src.interface.web import SessionState, _sessions, app

        char = _wizard()
        mem = _make_memory(tmp_path)
        llm = MagicMock()
        llm.complete = MagicMock(return_value="ok")
        campaign = _campaign([char])
        rules = _rules()
        dm = DungeonMaster(llm, campaign, rules, mem)

        sid = "live-state-session"
        _sessions[sid] = SessionState(
            dm=dm, memory=mem, campaign=campaign, rules=rules, started=True
        )
        try:
            client = TestClient(app)

            r_hp = client.post(
                f"/session/{sid}/command", json={"command": "hp", "hp": "-5"}
            )
            assert r_hp.status_code == 200
            assert r_hp.json()["data"]["state"]["current_hp"] == 9

            r_slot = client.post(
                f"/session/{sid}/command", json={"command": "slot", "slot": "1st use"}
            )
            assert r_slot.status_code == 200
            assert r_slot.json()["data"]["state"]["spell_slots"]["1st"] == 2

            r_cond = client.post(
                f"/session/{sid}/command",
                json={"command": "condition", "condition": "add Charmed"},
            )
            assert r_cond.status_code == 200
            assert "Charmed" in r_cond.json()["data"]["state"]["conditions"]

            r_loot = client.post(
                f"/session/{sid}/command",
                json={"command": "loot", "loot": "add 12 gp"},
            )
            assert r_loot.status_code == 200
            assert r_loot.json()["data"]["state"]["gold"] == 20

            r_status = client.post(
                f"/session/{sid}/command", json={"command": "status"}
            )
            assert r_status.status_code == 200
            s_data = r_status.json()["data"]
            assert s_data["hit_points"] == 9
            assert s_data["max_hit_points"] == 14
            assert s_data["spell_slots"]["1st"] == 2
            assert "Charmed" in s_data["conditions"]
            assert s_data["gold"] == 20

            r_rest = client.post(
                f"/session/{sid}/command", json={"command": "rest", "rest": "long"}
            )
            assert r_rest.status_code == 200
            assert r_rest.json()["data"]["state"]["current_hp"] == 14
            assert r_rest.json()["data"]["state"]["spell_slots"]["1st"] == 3

            r_bad = client.post(
                f"/session/{sid}/command", json={"command": "rest", "rest": "forever"}
            )
            assert r_bad.status_code == 400
            assert "Usage: /rest" in r_bad.json()["detail"]
        finally:
            _sessions.pop(sid, None)


def test_character_live_state_model_defaults() -> None:
    s = CharacterLiveState(name="Test", current_hp=10, max_hp=10)
    assert s.temp_hp == 0
    assert s.spell_slots == {}
    assert s.conditions == []


def test_removing_one_duplicate_base_item_keeps_the_other(tmp_path: Path) -> None:
    char = _wizard().model_copy(
        update={
            "equipment": [
                {"item": "Dagger", "notes": "1d4"},
                {"item": "Dagger", "notes": "1d4"},
            ]
        }
    )
    store = CharacterStateStore(tmp_path)
    store.apply_loot(char, "remove Dagger")
    inv = effective_inventory(char, store.ensure(char))
    assert [e["item"] for e in inv] == ["Dagger"]
    store.apply_loot(char, "remove Dagger")
    assert effective_inventory(char, store.ensure(char)) == []
    with pytest.raises(ValueError, match="not found"):
        store.apply_loot(char, "remove Dagger")
