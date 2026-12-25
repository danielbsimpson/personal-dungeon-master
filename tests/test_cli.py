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


class TestPromptAndCombatCommand:
    def _make_dm(self, characters: list[Character], state):
        from unittest.mock import MagicMock

        from src.dm.dungeon_master import DungeonMaster
        from src.rules.loader import RulesReference

        campaign = MagicMock()
        campaign.characters = characters
        campaign.scene_titles = []
        llm = MagicMock()
        llm.complete = MagicMock(return_value="ok")
        rules = RulesReference(edition="5e", sections={"core": "core"})
        memory = MagicMock()
        memory.campaign_progress = 0
        dm = DungeonMaster(llm, campaign, rules, memory)
        dm._state = state
        return dm

    def test_format_player_prompt_single_and_multi_character(self):
        from src.rules.reference import NarrativeState

        solo_dm = self._make_dm([_char("Aldric")], NarrativeState.EXPLORATION)
        solo_prompt = cli.format_player_prompt(solo_dm)
        assert "EXPLORATION" in solo_prompt
        assert "You" in solo_prompt

        party_dm = self._make_dm(_PARTY, NarrativeState.COMBAT)
        p1 = cli.format_player_prompt(party_dm)
        assert "COMBAT" in p1
        assert "Aldric Stormblade" in p1

        party_dm.set_active_character(1)
        p2 = cli.format_player_prompt(party_dm)
        assert "COMBAT" in p2
        assert "Mira" in p2

    def test_cmd_combat_start_end_toggle_and_invalid(self):
        from src.rules.reference import NarrativeState

        dm = self._make_dm([_char("Aldric")], NarrativeState.EXPLORATION)
        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            cli._cmd_combat(dm, "start")
            assert dm.in_combat is True
            cli._cmd_combat(dm, "end")
            assert dm.in_combat is False
            cli._cmd_combat(dm, "toggle")
            assert dm.in_combat is True
            cli._cmd_combat(dm, "bogus")
        finally:
            cli.console = orig

        out = buf.getvalue()
        assert "Combat mode" in out or "COMBAT" in out
        assert "Usage: /combat" in out


class TestPersonalityFlag:
    def test_unknown_personality_flag_exits_with_clear_error(self):
        from typer.testing import CliRunner

        from src import main

        runner = CliRunner()
        result = runner.invoke(main.app, ["--personality", "The Nonexistent"])
        assert result.exit_code == 1
        assert "Unknown DM personality" in result.output

    def test_valid_personality_flag_skips_interactive_picker(self, monkeypatch):
        from unittest.mock import AsyncMock, MagicMock, patch

        from src import main
        from src.dm.personality import get_personality

        fake_campaign = MagicMock()
        fake_campaign.name = "example-campaign"
        fake_parsed = MagicMock()
        fake_parsed.name = "example-campaign"
        fake_memory = MagicMock()
        fake_memory.load = AsyncMock()
        fake_memory.embed = AsyncMock(return_value=[[0.1]])

        mock_console = MagicMock()
        mock_console.input = MagicMock(side_effect=AssertionError("picker should be skipped"))

        captured = {}

        def _fake_dm(**kwargs):
            captured.update(kwargs)
            return MagicMock()

        with (
            patch.object(main, "console", mock_console),
            patch.object(main, "print_banner"),
            patch.object(main, "print_campaign_header"),
            patch.object(main, "load_campaigns", return_value=[fake_campaign]),
            patch.object(main, "parse_campaign", return_value=fake_parsed),
            patch.object(main, "load_rules", return_value=MagicMock()),
            patch.object(main, "create_provider", return_value=MagicMock(context_window=4096)),
            patch.object(main, "MemoryManager", return_value=fake_memory),
            patch("src.campaign.loader.enrich_campaign", new_callable=AsyncMock),
            patch.object(main, "DungeonMaster", side_effect=_fake_dm),
            patch.object(main, "run_session", new_callable=AsyncMock),
        ):
            import asyncio

            asyncio.run(
                main._run_session(
                    campaign_name="example-campaign",
                    edition=None,
                    model=None,
                    reset=False,
                    voice=False,
                    personality="The Bard",
                )
            )

        mock_console.input.assert_not_called()
        assert captured["personality"] == get_personality("The Bard")

    def test_provider_cli_option_removed(self):
        import inspect

        from src import main

        assert "provider" not in inspect.signature(main.run).parameters
        assert "provider" not in inspect.signature(main._run_session).parameters


class TestStreamingTwoPhaseCLI:
    def test_unused_single_phase_stream_helper_removed(self):
        assert not hasattr(cli, "_stream_dm_response")

    async def test_two_phase_streaming_no_roll_turn(self):
        from unittest.mock import MagicMock

        dm = MagicMock()
        dm.pending_roll_requests = []
        dm.last_stream_interrupted = False

        async def _p1(*_args, **_kwargs):
            yield "The door "
            yield "creaks open."

        dm.stream_first_pass = _p1

        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            interrupted = await cli._stream_dm_response_two_phase(dm, "I open the door.", speaker="Mira")
        finally:
            cli.console = orig

        assert interrupted is False
        assert "The door creaks open." in buf.getvalue()

    async def test_two_phase_streaming_roll_turn_and_speaker(self, monkeypatch):
        from unittest.mock import MagicMock

        from src.dice.die import RollRequest

        req = RollRequest(label="attack", die=Die.D20, count=1, modifier=5)
        dm = MagicMock()
        dm.pending_roll_requests = [req]
        dm.last_stream_interrupted = False
        seen = {}

        async def _p1(player_input, *, cancel_event=None, speaker=None):
            seen["p1"] = (player_input, speaker)
            yield "You lunge!"

        async def _p2(player_input, roll_results, *, cancel_event=None, speaker=None):
            seen["p2"] = (player_input, speaker, roll_results[0].total)
            yield "A solid hit!"

        dm.stream_first_pass = _p1
        dm.stream_with_rolls = _p2

        fake_result = RollResult(die=Die.D20, rolls=[], modifier=5, total=19, label="attack")
        monkeypatch.setattr(cli, "prompt_player_rolls", lambda _reqs: [fake_result])

        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            interrupted = await cli._stream_dm_response_two_phase(dm, "I strike!", speaker="Mira")
        finally:
            cli.console = orig

        assert interrupted is False
        assert seen["p1"] == ("I strike!", "Mira")
        assert seen["p2"] == ("I strike!", "Mira", 19)
        assert "You lunge!" in buf.getvalue()
        assert "A solid hit!" in buf.getvalue()

    async def test_two_phase_streaming_phase1_interrupt_skips_roll_prompt(self, monkeypatch):
        import threading
        from unittest.mock import MagicMock

        from src.dice.die import RollRequest

        req = RollRequest(label="attack", die=Die.D20, count=1, modifier=5)
        dm = MagicMock()
        dm.pending_roll_requests = [req]
        dm.last_stream_interrupted = True

        async def _p1(_player_input, *, cancel_event=None, speaker=None):
            assert cancel_event is not None and cancel_event.is_set()
            yield "Partial "

        dm.stream_first_pass = _p1
        monkeypatch.setattr(
            cli,
            "prompt_player_rolls",
            lambda _reqs: (_ for _ in ()).throw(AssertionError("should not prompt after interrupt")),
        )

        ev = threading.Event()
        ev.set()
        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            interrupted = await cli._stream_dm_response_two_phase(
                dm, "I attack!", first_pass_cancel=ev
            )
        finally:
            cli.console = orig

        assert interrupted is True
        assert "interrupted" in buf.getvalue().lower()


class TestSessionResumeCLI:
    async def test_run_session_shows_previously_on_title_when_resuming(self, monkeypatch):
        from unittest.mock import AsyncMock, MagicMock

        dm = MagicMock()
        dm.has_saved_session = True
        dm.personality.name = "The Sage"
        dm.campaign.characters = [_char("Aldric")]
        dm.active_character_index = 0
        dm.last_roll_results = []
        dm.rules = MagicMock()
        dm.start_campaign = AsyncMock(return_value="**Previously on…**\n\nYou met Bram.")
        dm.end_session = AsyncMock()
        dm.full_reset = AsyncMock()

        mem = MagicMock()
        mem.consume_health_warnings.return_value = []

        monkeypatch.setattr(cli.Prompt, "ask", lambda *_a, **_kw: "/quit")
        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            await cli.run_session(dm, mem)
        finally:
            cli.console = orig

        out = buf.getvalue()
        assert "Welcome back" in out
        assert "Previously on" in out
        assert "You met Bram." in out

    async def test_fullreset_command_invokes_dm_full_reset(self, monkeypatch):
        from unittest.mock import AsyncMock, MagicMock

        dm = MagicMock()
        dm.has_saved_session = False
        dm.personality.name = "The Sage"
        dm.campaign.characters = [_char("Aldric")]
        dm.active_character_index = 0
        dm.last_roll_results = []
        dm.rules = MagicMock()
        dm.start_campaign = AsyncMock(return_value="Opening scene.")
        dm.end_session = AsyncMock()
        dm.full_reset = AsyncMock()

        mem = MagicMock()
        mem.consume_health_warnings.return_value = []
        mem.full_reset = AsyncMock()

        inputs = iter(["/fullreset", "/quit"])
        monkeypatch.setattr(cli.Prompt, "ask", lambda *_a, **_kw: next(inputs))
        monkeypatch.setattr(cli, "_confirm", lambda *_a, **_kw: True)
        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            await cli.run_session(dm, mem)
        finally:
            cli.console = orig

        dm.full_reset.assert_awaited_once()
        mem.full_reset.assert_not_awaited()


class TestUndoAndRetryCLI:
    async def test_undo_and_retry_handle_empty_and_prior_turn(self, monkeypatch):
        from unittest.mock import AsyncMock, MagicMock

        dm = MagicMock()
        dm.has_saved_session = False
        dm.personality.name = "The Sage"
        dm.campaign.characters = [_char("Aldric")]
        dm.active_character_index = 0
        dm.last_roll_results = []
        dm.rules = MagicMock()
        dm.start_campaign = AsyncMock(return_value="Opening scene.")
        dm.end_session = AsyncMock()
        dm.undo_last_turn = AsyncMock(
            side_effect=[
                None,
                None,
                {
                    "player_input": "I pick the lock.",
                    "speaker": None,
                    "dm_response": "Bad reply.",
                    "turn": 2,
                    "ingestion_cancelled": True,
                },
                {
                    "player_input": "I check for traps.",
                    "speaker": "Aldric",
                    "dm_response": "Old reply.",
                    "turn": 2,
                    "ingestion_cancelled": False,
                },
            ]
        )

        mem = MagicMock()
        mem.consume_health_warnings.return_value = []

        retried: list[tuple[str, str | None]] = []

        async def _fake_stream(_dm, action, speaker=None):
            retried.append((action, speaker))
            return False

        monkeypatch.setattr(cli, "_stream_dm_response_two_phase", _fake_stream)
        inputs = iter(["/undo", "/retry", "/undo", "/retry", "/quit"])
        monkeypatch.setattr(cli.Prompt, "ask", lambda *_a, **_kw: next(inputs))

        buf = StringIO()
        orig = cli.console
        cli.console = Console(file=buf, force_terminal=False, width=120)
        try:
            await cli.run_session(dm, mem)
        finally:
            cli.console = orig

        out = buf.getvalue()
        assert "Nothing to undo" in out
        assert "Nothing to retry" in out
        assert "Undid" in out
        assert "Retrying" in out
        assert retried == [("I check for traps.", "Aldric")]

