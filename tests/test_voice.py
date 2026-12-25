"""Tests for the voice interface (Phase 14).

These cover the pure, dependency-free pieces: sentence chunking, speech text
cleanup, and the threaded :class:`SentenceStreamer` pipeline (with audio
playback monkeypatched out so no real sound device is required).
"""

from __future__ import annotations

from src.interface.voice import (
    SentenceAccumulator,
    SentenceStreamer,
    clean_for_speech,
    extract_sentences,
)

# ---------------------------------------------------------------------------
# extract_sentences
# ---------------------------------------------------------------------------


def test_extract_sentences_basic():
    sentences, remainder = extract_sentences("Hello there. How are you? ")
    assert sentences == ["Hello there.", "How are you?"]
    assert remainder.strip() == ""


def test_extract_sentences_keeps_incomplete_remainder():
    sentences, remainder = extract_sentences("The orc snarls and lunges")
    assert sentences == []
    assert remainder == "The orc snarls and lunges"


def test_extract_sentences_waits_for_whitespace_after_punctuation():
    """Punctuation at the very end (no trailing space) is held back."""
    sentences, remainder = extract_sentences("A sudden noise.")
    assert sentences == []
    assert remainder == "A sudden noise."


def test_extract_sentences_paragraph_break():
    sentences, remainder = extract_sentences("First line\n\nSecond part keeps going")
    assert sentences == ["First line"]
    assert remainder == "Second part keeps going"


def test_extract_sentences_handles_quotes_and_brackets():
    # A closing quote after terminal punctuation is treated as a boundary, so a
    # quoted exclamation becomes its own spoken chunk — fine for TTS pacing.
    sentences, remainder = extract_sentences('"Run!" she shouted. Then silence ')
    assert sentences == ['"Run!"', "she shouted."]
    assert remainder.strip() == "Then silence"


# ---------------------------------------------------------------------------
# SentenceAccumulator — incremental streaming
# ---------------------------------------------------------------------------


def test_accumulator_streams_across_chunks():
    acc = SentenceAccumulator()
    out: list[str] = []
    for chunk in ["The torch ", "flickers. ", "Shadows ", "dance on the wall. "]:
        out.extend(acc.push(chunk))
    assert out == ["The torch flickers.", "Shadows dance on the wall."]
    # No trailing partial sentence remains.
    assert acc.flush() == []


def test_accumulator_flush_returns_trailing_partial():
    acc = SentenceAccumulator()
    assert acc.push("A lingering thought") == []
    assert acc.flush() == ["A lingering thought"]


def test_accumulator_sentence_split_across_chunk_boundary():
    acc = SentenceAccumulator()
    assert acc.push("The torch flickers") == []
    # Punctuation arrives with no trailing whitespace yet — held back.
    assert acc.push(".") == []
    # Whitespace in the next chunk completes the sentence.
    completed = acc.push(" Then darkness.")
    assert completed == ["The torch flickers."]
    assert acc.flush() == ["Then darkness."]


# ---------------------------------------------------------------------------
# clean_for_speech
# ---------------------------------------------------------------------------


def test_clean_for_speech_strips_markdown():
    assert clean_for_speech("**Bold** and _italic_ and `code`") == "Bold and italic and code"


def test_clean_for_speech_strips_emoji_and_collapses_space():
    assert clean_for_speech("✨ You rolled   a   19 🎲") == "You rolled a 19"


def test_clean_for_speech_empty_when_only_decoration():
    assert clean_for_speech("***") == ""


# ---------------------------------------------------------------------------
# SentenceStreamer — threaded pipeline (audio mocked out)
# ---------------------------------------------------------------------------


class _FakeTTS:
    """Records synthesised text and returns a tiny silent waveform."""

    sample_rate = 24_000

    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str):
        import numpy as np

        self.calls.append(text)
        return np.zeros(240, dtype="float32"), self.sample_rate


def _silent_streamer(tts, speak=True):
    """A SentenceStreamer with audio playback and text reveal neutralised."""
    streamer = SentenceStreamer(tts, speak=speak, display=False)
    streamer._play_audio = lambda samples, sr: None  # type: ignore[assignment]
    streamer._wait_audio = lambda: None  # type: ignore[assignment]
    return streamer


def test_streamer_dispatches_sentences_in_order():
    tts = _FakeTTS()
    streamer = _silent_streamer(tts)
    for chunk in ["The door opens. ", "A guard ", "steps forward. "]:
        streamer.feed(chunk)
    streamer.finish()

    assert streamer.dispatched == ["The door opens.", "A guard steps forward."]
    # Each dispatched sentence is synthesised (markdown-cleaned).
    assert tts.calls == ["The door opens.", "A guard steps forward."]


def test_streamer_flushes_trailing_partial_on_finish():
    tts = _FakeTTS()
    streamer = _silent_streamer(tts)
    streamer.feed("No terminal punctuation here")
    streamer.finish()
    assert streamer.dispatched == ["No terminal punctuation here"]


def test_streamer_does_not_synthesize_when_muted():
    tts = _FakeTTS()
    streamer = SentenceStreamer(tts, speak=False, display=False)
    streamer.feed("Silent narration here. ")
    streamer.finish()
    assert streamer.dispatched == ["Silent narration here."]
    assert tts.calls == []


async def test_voice_session_speaks_resume_recap_and_calls_dm_full_reset(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from src.interface import cli, voice

    dm = MagicMock()
    dm.has_saved_session = True
    dm.personality.name = "The Sage"
    dm.campaign.characters = []
    dm.active_character_index = 0
    dm.last_roll_results = []
    dm.rules = MagicMock()
    dm.start_campaign = AsyncMock(return_value="**Previously on…**\n\nYou found the shrine.")
    dm.end_session = AsyncMock()
    dm.full_reset = AsyncMock()

    mem = MagicMock()
    mem.full_reset = AsyncMock()

    spoken: list[str] = []
    monkeypatch.setattr(voice, "_speak_text", lambda text, _tts: spoken.append(text))
    monkeypatch.setattr(cli, "_confirm", lambda *_a, **_kw: True)
    inputs = iter(["/fullreset", "/quit"])
    monkeypatch.setattr(voice.console, "input", lambda *_a, **_kw: next(inputs))

    await voice.run_voice_session(dm, mem, MagicMock(), MagicMock())
    assert spoken == ["**Previously on…**\n\nYou found the shrine."]
    dm.full_reset.assert_awaited_once()
    mem.full_reset.assert_not_awaited()


# ---------------------------------------------------------------------------
# Ticket #11 — two-phase dice, keypress barge-in, and party support
# ---------------------------------------------------------------------------


def _make_voice_dm(chunks_by_call: list, *, characters=None):
    from unittest.mock import AsyncMock, MagicMock

    from src.campaign.parser import AbilityScores, Character, ParsedCampaign
    from src.dm.dungeon_master import DungeonMaster
    from src.rules.loader import RulesReference

    if characters is None:
        characters = [
            Character(
                name="Aldric Stormblade",
                character_class="Fighter",
                level=3,
                hit_points=28,
                armor_class=16,
                speed=30,
                proficiency_bonus=2,
                passive_perception=11,
                ability_scores=AbilityScores(strength=16),
                raw_markdown="",
            ),
            Character(
                name="Mira",
                character_class="Wizard",
                level=3,
                hit_points=18,
                armor_class=12,
                speed=30,
                proficiency_bonus=2,
                passive_perception=12,
                ability_scores=AbilityScores(intelligence=16),
                raw_markdown="",
            ),
        ]
    campaign = ParsedCampaign(
        summary="Voice test campaign",
        characters=characters,
        creatures=[],
        scenes=["Scene 1"],
        scene_titles=["Scene 1"],
        raw_book="Scene 1",
    )
    rules = RulesReference(edition="5e", sections={"core": "core"})
    mem = MagicMock()
    mem.campaign_progress = 0
    mem.turn_count = 0
    mem.session_messages = MagicMock(return_value=[])
    mem.record_turn = AsyncMock()
    mem.get_context = AsyncMock(return_value="")
    mem.flush_pending = AsyncMock()
    mem.character_state = None
    mem.memo_store = None

    idx = 0

    def _stream(_messages, **_kwargs):
        nonlocal idx
        seq = chunks_by_call[idx]
        idx += 1
        return seq() if callable(seq) else iter(seq)

    llm = MagicMock()
    llm.complete = MagicMock(return_value="Opening scene.")
    llm.stream = MagicMock(side_effect=_stream)
    llm.context_window = 4096
    return DungeonMaster(llm=llm, campaign=campaign, rules=rules, memory=mem), mem


def test_streamer_barge_in_stops_audio_and_tracks_delivered_text():
    import threading
    import time

    import numpy as np

    class _SlowFakeTTS:
        sample_rate = 24_000

        def __init__(self) -> None:
            self.calls: list[str] = []

        def synthesize(self, text: str):
            self.calls.append(text)
            # 1 second clip so reveal takes real time and can be interrupted mid-sentence.
            return np.zeros(24_000, dtype="float32"), self.sample_rate

    stopped = threading.Event()
    cancel_ev = threading.Event()
    tts = _SlowFakeTTS()
    streamer = SentenceStreamer(tts, speak=True, display=True, cancel_event=cancel_ev)
    streamer._play_audio = lambda _samples, _sr: None  # type: ignore[assignment]
    streamer._wait_audio = lambda: None  # type: ignore[assignment]
    streamer._stop_audio = lambda: stopped.set()  # type: ignore[assignment]

    streamer.feed("First sentence plays partially. Second sentence must never play. ")
    # Give reveal a short moment to begin emitting characters, then barge in.
    time.sleep(0.15)
    t0 = time.monotonic()
    streamer.cancel()
    elapsed = time.monotonic() - t0

    assert elapsed < 0.8
    assert streamer.interrupted is True
    assert stopped.is_set()
    assert "Second sentence" not in streamer.delivered_text
    assert len(streamer.delivered_text) < len("First sentence plays partially.")


async def test_voice_two_phase_dice_speaks_preroll_announces_roll_and_speaks_outcome(
    monkeypatch,
):
    from src.dice.die import Die, RollResult
    from src.interface import cli, voice

    dm, mem = _make_voice_dm(
        [
            ["You lunge forward! [ROLL: attack 1d20+5] ignored"],
            ["Your blade strikes true!"],
        ]
    )
    spoken_sentences: list[str] = []

    class _RecordingStreamer:
        def __init__(self, _tts, speak=True, display=True, cancel_event=None):
            self._buf = ""
            self._parts: list[str] = []
            self._cancel_event = cancel_event

        def feed(self, chunk: str) -> None:
            self._buf += chunk

        def finish(self) -> None:
            if self._buf.strip():
                self._parts.append(self._buf.strip())
                spoken_sentences.append(self._buf.strip())
            self._buf = ""

        def cancel(self) -> None:
            self._buf = ""

        @property
        def delivered_text(self) -> str:
            return " ".join(self._parts)

    monkeypatch.setattr(voice, "SentenceStreamer", _RecordingStreamer)
    monkeypatch.setattr(
        cli,
        "prompt_player_rolls",
        lambda reqs: [
            RollResult(die=Die.D20, rolls=[15], modifier=5, total=20, label=reqs[0].label)
        ],
    )

    interrupted = await voice._stream_and_speak(
        dm, "I attack the goblin!", _FakeTTS(), speaker="Mira"
    )
    assert interrupted is False
    assert spoken_sentences[0] == "You lunge forward!"
    assert "20" in spoken_sentences[1]
    assert "critical" in spoken_sentences[1].lower() or "attack" in spoken_sentences[1].lower()
    assert spoken_sentences[2] == "Your blade strikes true!"

    rec_args = mem.record_turn.call_args[0]
    assert rec_args[0] == "I attack the goblin!"
    assert "Your blade strikes true!" in rec_args[1]
    assert "[Rolls this turn: Attack 20]" in rec_args[1]
    assert rec_args[3] == "Mira"


async def test_voice_barge_in_pass1_skips_roll_prompt_and_records_only_delivered(monkeypatch):
    import threading

    from src.interface import cli, voice

    dm, mem = _make_voice_dm([["First line. [ROLL: stealth 1d20+2]"]])
    cancel_ev = threading.Event()

    class _PartialStreamer:
        def __init__(self, _tts, speak=True, display=True, cancel_event=None):
            self._cancel_event = cancel_event

        def feed(self, _chunk: str) -> None:
            cancel_ev.set()

        def finish(self) -> None:
            pass

        def cancel(self) -> None:
            pass

        @property
        def delivered_text(self) -> str:
            return "First"

    monkeypatch.setattr(voice, "SentenceStreamer", _PartialStreamer)
    monkeypatch.setattr(
        cli,
        "prompt_player_rolls",
        lambda _reqs: (_ for _ in ()).throw(AssertionError("should not prompt after barge-in")),
    )

    interrupted = await voice._stream_and_speak(
        dm, "I hide.", _FakeTTS(), first_pass_cancel=cancel_ev
    )
    assert interrupted is True
    assert dm.pending_roll_requests == []
    mem.record_turn.assert_called_once_with("I hide.", "First", 1, None)


async def test_voice_barge_in_pass2_records_only_delivered_outcome(monkeypatch):
    import threading

    from src.dice.die import Die, RollResult
    from src.interface import cli, voice

    dm, mem = _make_voice_dm(
        [
            ["Brace yourself! [ROLL: save 1d20+2]"],
            ["You stumble back but survive the blast!"],
        ]
    )
    cancel_ev2 = threading.Event()
    calls = {"n": 0}

    class _Pass2InterruptStreamer:
        def __init__(self, _tts, speak=True, display=True, cancel_event=None):
            calls["n"] += 1
            self._is_pass2 = calls["n"] == 3  # 1: pass1, 2: roll announce, 3: pass2
            self._text = ""

        def feed(self, chunk: str) -> None:
            if self._is_pass2:
                self._text = "You stumble"
                cancel_ev2.set()
            else:
                self._text += chunk

        def finish(self) -> None:
            pass

        def cancel(self) -> None:
            pass

        @property
        def delivered_text(self) -> str:
            return self._text.strip()

    monkeypatch.setattr(voice, "SentenceStreamer", _Pass2InterruptStreamer)
    monkeypatch.setattr(
        cli,
        "prompt_player_rolls",
        lambda reqs: [RollResult(die=Die.D20, rolls=[], modifier=2, total=14, label=reqs[0].label)],
    )

    interrupted = await voice._stream_and_speak(
        dm, "I duck.", _FakeTTS(), second_pass_cancel=cancel_ev2
    )
    assert interrupted is True
    recorded = mem.record_turn.call_args[0][1]
    assert recorded.startswith("You stumble")
    assert "survive the blast" not in recorded
    assert "[Rolls this turn: Save 14]" in recorded


async def test_voice_session_supports_party_commands_and_speaker_prefix(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from src.interface import voice

    dm, mem = _make_voice_dm([["Mira hears the whisper."], ["Aldric guards the door."]])
    dm.start_campaign = AsyncMock(return_value="The party arrives.")
    dm.end_session = AsyncMock()

    monkeypatch.setattr(voice, "_speak_text", lambda *_a, **_kw: None)
    seen_calls: list[tuple[str, str | None]] = []

    async def _fake_stream(dm_obj, player_input, _tts, *, speaker=None, **_kw):
        seen_calls.append((player_input, speaker))
        async for _ in dm_obj.stream_first_pass(player_input, speaker=speaker):
            pass
        return False

    monkeypatch.setattr(voice, "_stream_and_speak", _fake_stream)

    inputs = iter(["/party", "/party Mira", "I listen.", "Aldric: I bar the door.", "/quit"])
    monkeypatch.setattr(voice.console, "input", lambda *_a, **_kw: next(inputs))

    await voice.run_voice_session(dm, mem, MagicMock(), MagicMock())
    assert seen_calls == [
        ("I listen.", "Mira"),
        ("I bar the door.", "Aldric Stormblade"),
    ]
    assert dm.active_character.name == "Aldric Stormblade"


async def test_voice_session_uses_public_voice_sample_rate_accessor(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from src.config import Settings
    from src.dm.dungeon_master import DungeonMaster
    from src.interface import voice

    dm_base, mem = _make_voice_dm([])
    cfg = Settings(voice_sample_rate=22050)
    dm = DungeonMaster(
        llm=dm_base._llm,
        campaign=dm_base.campaign,
        rules=dm_base.rules,
        memory=mem,
        settings=cfg,
    )
    dm.start_campaign = AsyncMock(return_value="Opening scene.")
    dm.end_session = AsyncMock()

    seen_sample_rates: list[int] = []
    monkeypatch.setattr(voice, "_speak_text", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        voice,
        "record_until_enter",
        lambda sample_rate=16_000: seen_sample_rates.append(sample_rate) or [],
    )

    stt = MagicMock()
    stt.transcribe = MagicMock(return_value="/quit")
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(voice.console, "input", lambda *_a, **_kw: next(inputs))

    await voice.run_voice_session(dm, mem, stt, MagicMock())
    assert seen_sample_rates == [22050]

    # Ensure Voice mode never reaches into private _settings.
    class _NoPrivateSettingsDM:
        has_saved_session = False
        voice_sample_rate = 24000
        last_roll_results: list = []

        @property
        def _settings(self):
            raise AssertionError("voice mode must not access dm._settings")

        @property
        def rules(self):
            return dm_base.rules

        @property
        def active_character(self):
            return dm_base.active_character

        @property
        def campaign(self):
            return dm_base.campaign

        @property
        def personality(self):
            return dm_base.personality

        async def start_campaign(self):
            return "Opening scene."

        async def end_session(self):
            return None

    seen_sample_rates.clear()
    inputs2 = iter(["", "/quit"])
    monkeypatch.setattr(voice.console, "input", lambda *_a, **_kw: next(inputs2))

    await voice.run_voice_session(_NoPrivateSettingsDM(), mem, stt, MagicMock())
    assert seen_sample_rates == [24000]


