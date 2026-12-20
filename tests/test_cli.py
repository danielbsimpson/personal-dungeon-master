"""Tests for CLI speaker attribution (Phase 15)."""

from __future__ import annotations

from io import StringIO

from rich.console import Console

from src.campaign.parser import AbilityScores, Character
from src.dice.die import Die, RollResult
from src.interface import cli
from src.interface.cli import _match_party_member, parse_speaker


def _char(name: str) -> Character:
    return Character(
        name=name,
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


_PARTY = [_char("Aldric Stormblade"), _char("Mira")]


class TestParseSpeaker:
    def test_no_prefix_returns_none(self):
        speaker, action = parse_speaker("I attack the goblin.", _PARTY)
        assert speaker is None
        assert action == "I attack the goblin."

    def test_exact_name_prefix_matches(self):
        speaker, action = parse_speaker("Mira: I cast fireball.", _PARTY)
        assert speaker is not None
        assert speaker.name == "Mira"
        assert action == "I cast fireball."

    def test_first_name_prefix_matches(self):
        speaker, action = parse_speaker("Aldric: I raise my shield.", _PARTY)
        assert speaker is not None
        assert speaker.name == "Aldric Stormblade"
        assert action == "I raise my shield."

    def test_unknown_name_falls_back_to_raw(self):
        speaker, action = parse_speaker("Gandalf: you shall not pass.", _PARTY)
        assert speaker is None
        assert action == "Gandalf: you shall not pass."

    def test_sentence_with_colon_is_not_treated_as_speaker(self):
        raw = "I say to the guard: halt there."
        speaker, action = parse_speaker(raw, _PARTY)
        assert speaker is None
        assert action == raw

    def test_case_insensitive_match(self):
        speaker, _ = parse_speaker("mira: I duck.", _PARTY)
        assert speaker is not None
        assert speaker.name == "Mira"


class TestMatchPartyMember:
    def test_match_by_number_is_not_this_helper(self):
        # _match_party_member is name-based only; digits do not match names.
        assert _match_party_member(_PARTY, "1") is None

    def test_prefix_match(self):
        member = _match_party_member(_PARTY, "Ald")
        assert member is not None
        assert member.name == "Aldric Stormblade"

    def test_no_match_returns_none(self):
        assert _match_party_member(_PARTY, "Zephyr") is None


class TestPrintRollResults:
    def _render(self, results: list[RollResult]) -> str:
        buf = StringIO()
        test_console = Console(file=buf, force_terminal=False, width=120)
        orig = cli.console
        cli.console = test_console
        try:
            cli.print_roll_results(results)
        finally:
            cli.console = orig
        return buf.getvalue()

    def test_highlights_nat20_and_nat1(self):
        crit = RollResult(die=Die.D20, rolls=[20], modifier=3, total=23, label="attack", kept=20)
        fumble = RollResult(die=Die.D20, rolls=[1], modifier=2, total=3, label="save", kept=1)
        out = self._render([crit, fumble])
        assert "NAT 20" in out
        assert "NAT 1" in out

    def test_shows_advantage_and_kept_die(self):
        adv = RollResult(
            die=Die.D20, rolls=[4, 17], modifier=2, total=19, label="stealth", advantage=True, kept=17
        )
        out = self._render([adv])
        assert "Advantage" in out
        assert "kept 17" in out
        assert "4, 17" in out

    def test_handles_physical_roll(self):
        phys = RollResult(die=Die.D20, rolls=[], modifier=3, total=15, label="check")
        out = self._render([phys])
        assert "Physical roll" in out
        assert "15" in out


class TestCmdScene:
    def test_cmd_scene_shows_and_advances_scene(self):
        from unittest.mock import MagicMock

        dm = MagicMock()
        dm.get_scene_info.return_value = {
            "index": 0,
            "number": 1,
            "total": 3,
            "title": "Arrival in Millhaven",
            "unlocked_scenes": [{"number": 1, "title": "Arrival in Millhaven"}],
        }
        dm.advance_scene.return_value = {
            "index": 1,
            "number": 2,
            "total": 3,
            "title": "The Old Mill",
            "unlocked_scenes": [
                {"number": 1, "title": "Arrival in Millhaven"},
                {"number": 2, "title": "The Old Mill"},
            ],
            "advanced": True,
        }

        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            cli._cmd_scene(dm)
            cli._cmd_scene(dm, "next")
        finally:
            cli.console = orig

        out = buf.getvalue()
        assert "Scene 1 of 3" in out
        assert "Arrival in Millhaven" in out
        assert "Scene 2 of 3" in out
        assert "The Old Mill" in out


class TestMemoryWarnings:
    def test_print_memory_warnings_outputs_only_when_degraded(self):
        from unittest.mock import MagicMock

        mem = MagicMock()
        mem.consume_health_warnings.side_effect = [
            [],
            ["Embedding server unavailable (RuntimeError: down); semantic retrieval is degraded."],
        ]

        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            cli._print_memory_warnings(mem)
            assert buf.getvalue() == ""
            cli._print_memory_warnings(mem)
        finally:
            cli.console = orig

        out = buf.getvalue()
        assert "Memory degraded" in out
        assert "Embedding server unavailable" in out
