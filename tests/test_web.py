"""
Integration tests for the Phase 12 web interface (src/interface/web.py).

Uses httpx + FastAPI's async test client so we can test REST endpoints and
WebSocket sessions without a running server.  All heavy I/O (DM bootstrap,
LLM calls, memory) is mocked so tests stay fast.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_mock_session(session_id: str = "test-session-id") -> tuple:
    """Return (mock_session_state, patched sessions dict)."""
    from src.interface.web import SessionState

    mock_dm = MagicMock()
    mock_dm.last_roll_results = []
    mock_dm.start_campaign = AsyncMock(return_value="You find yourself in a tavern.")
    mock_dm.personality.name = "The Sage"
    mock_dm.campaign.character = _mock_character()
    mock_dm.rules = MagicMock()

    mock_memory = MagicMock()
    mock_memory.get_entities = AsyncMock(return_value=[
        {"name": "Aela", "summary": "A fierce warrior."}
    ])
    mock_memory.search_entity = AsyncMock(return_value=[
        {"fact": "Aela wielded a silver axe."}
    ])
    mock_memory.reset_session = MagicMock()
    mock_memory.full_reset = AsyncMock()

    mock_campaign = MagicMock()
    mock_campaign.character = _mock_character()

    mock_rules = MagicMock()

    session = SessionState(
        dm=mock_dm,
        memory=mock_memory,
        campaign=mock_campaign,
        rules=mock_rules,
        started=False,
    )
    return session, session_id


def _mock_character():
    char = MagicMock()
    char.name = "Aldric"
    char.race = "Human"
    char.character_class = "Fighter"
    char.subclass = "Champion"
    char.level = 3
    char.hit_points = 28
    char.armor_class = 16
    char.speed = 30
    char.proficiency_bonus = 2
    char.passive_perception = 11
    char.equipment = [{"item": "Longsword"}, {"item": "Shield"}]
    scores = MagicMock()
    scores.strength = 16
    scores.dexterity = 12
    scores.constitution = 14
    scores.intelligence = 10
    scores.wisdom = 12
    scores.charisma = 10
    char.ability_scores = scores
    return char


# ---------------------------------------------------------------------------
# Sync client fixture (used for simple REST tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    from src.interface.web import app
    return TestClient(app)


# ---------------------------------------------------------------------------
# GET /campaigns
# ---------------------------------------------------------------------------

def test_get_campaigns_returns_list(client):
    from pathlib import Path

    from src.campaign.loader import Campaign

    mock_campaigns = [
        Campaign(
            name="example-campaign",
            path=Path("/fake/example-campaign"),
            readme_path=Path("/fake/README.md"),
            character_path=Path("/fake/character.md"),
            creature_path=Path("/fake/creature.md"),
            book_path=Path("/fake/example-campaign.txt"),
        )
    ]
    with patch("src.interface.web.load_campaigns", return_value=mock_campaigns):
        resp = client.get("/campaigns")

    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert data[0]["name"] == "example-campaign"


def test_get_campaigns_empty_raises_500(client):
    with patch("src.interface.web.load_campaigns", side_effect=ValueError("no campaigns")):
        resp = client.get("/campaigns")
    assert resp.status_code == 500


# ---------------------------------------------------------------------------
# GET /personalities
# ---------------------------------------------------------------------------

def test_get_personalities_returns_all_six(client):
    resp = client.get("/personalities")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 6
    names = {p["name"] for p in data}
    assert "The Sage" in names
    assert "The Warden" in names
    assert "The Bard" in names


def test_personalities_have_required_fields(client):
    resp = client.get("/personalities")
    for p in resp.json():
        assert "name" in p
        assert "slug" in p
        assert "tone" in p
        assert "verbosity" in p
        assert "description" in p


# ---------------------------------------------------------------------------
# POST /session/start
# ---------------------------------------------------------------------------

def test_start_session_returns_session_id(client):
    from pathlib import Path

    from src.campaign.loader import Campaign

    mock_campaign_meta = Campaign(
        name="example-campaign",
        path=Path("/fake"),
        readme_path=Path("/fake/README.md"),
        character_path=Path("/fake/character.md"),
        creature_path=Path("/fake/creature.md"),
        book_path=Path("/fake/example-campaign.txt"),
    )
    mock_parsed = MagicMock()
    mock_rules = MagicMock()
    mock_llm = MagicMock()
    mock_memory = MagicMock()
    mock_memory.load = AsyncMock()
    mock_memory.embed = AsyncMock(return_value=[[0.1] * 768])

    with (
        patch("src.interface.web.load_campaigns", return_value=[mock_campaign_meta]),
        patch("src.interface.web.parse_campaign", return_value=mock_parsed),
        patch("src.interface.web.load_rules", return_value=mock_rules),
        patch("src.interface.web.create_provider", return_value=mock_llm),
        patch("src.interface.web.MemoryManager", return_value=mock_memory),
        patch("src.interface.web.enrich_campaign", new_callable=AsyncMock),
    ):
        resp = client.post(
            "/session/start",
            json={"campaign": "example-campaign", "personality": "The Sage"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert "session_id" in data
    assert len(data["session_id"]) == 36  # UUID format
    assert data["campaign"] == "example-campaign"
    assert data["personality"] == "The Sage"


def test_start_session_unknown_campaign_returns_404(client):
    from pathlib import Path

    from src.campaign.loader import Campaign

    mock_campaign_meta = Campaign(
        name="other-campaign",
        path=Path("/fake"),
        readme_path=Path("/fake/README.md"),
        character_path=Path("/fake/character.md"),
        creature_path=Path("/fake/creature.md"),
        book_path=Path("/fake/other-campaign.txt"),
    )
    with patch("src.interface.web.load_campaigns", return_value=[mock_campaign_meta]):
        resp = client.post(
            "/session/start",
            json={"campaign": "nonexistent", "personality": "The Sage"},
        )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /session/{id}/command
# ---------------------------------------------------------------------------

@pytest.fixture
def session_client():
    """Client with a pre-populated session in _sessions."""
    from src.interface.web import _sessions, app

    session, sid = _make_mock_session()
    _sessions[sid] = session
    yield TestClient(app), sid
    _sessions.pop(sid, None)


def test_command_status(session_client):
    client, sid = session_client
    resp = client.post(f"/session/{sid}/command", json={"command": "status"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["command"] == "status"
    assert data["data"]["name"] == "Aldric"


def test_command_roll(session_client):
    client, sid = session_client
    resp = client.post(f"/session/{sid}/command", json={"command": "roll", "expr": "d20"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["command"] == "roll"
    assert 1 <= data["data"]["total"] <= 20


def test_command_roll_bad_expr(session_client):
    client, sid = session_client
    resp = client.post(f"/session/{sid}/command", json={"command": "roll", "expr": "zzzz"})
    assert resp.status_code == 400


def test_command_roll_advantage_metadata(session_client):
    client, sid = session_client
    resp = client.post(f"/session/{sid}/command", json={"command": "roll", "expr": "d20+3 adv"})
    assert resp.status_code == 200
    roll_data = resp.json()["data"]
    assert roll_data["advantage"] is True
    assert roll_data["disadvantage"] is False
    assert len(roll_data["rolls"]) == 2
    assert roll_data["kept"] == max(roll_data["rolls"])
    assert "critical_success" in roll_data
    assert "critical_failure" in roll_data


def test_command_journal(session_client):
    client, sid = session_client
    resp = client.post(f"/session/{sid}/command", json={"command": "journal"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["command"] == "journal"
    assert len(data["data"]) == 1
    assert data["data"][0]["name"] == "Aela"


def test_command_unknown_session_returns_404(client):
    resp = client.post("/session/does-not-exist/command", json={"command": "status"})
    assert resp.status_code == 404


def test_command_unknown_command_returns_400(session_client):
    client, sid = session_client
    resp = client.post(f"/session/{sid}/command", json={"command": "foobar"})
    assert resp.status_code == 400


def test_command_reset(session_client):
    client, sid = session_client
    resp = client.post(f"/session/{sid}/command", json={"command": "reset"})
    assert resp.status_code == 200
    assert resp.json()["command"] == "reset"


def test_command_personality_switch(session_client):
    client, sid = session_client
    resp = client.post(
        f"/session/{sid}/command",
        json={"command": "personality", "personality": "The Bard"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["command"] == "personality"
    assert data["data"]["name"] == "The Bard"


def test_command_personality_unknown(session_client):
    client, sid = session_client
    resp = client.post(
        f"/session/{sid}/command",
        json={"command": "personality", "personality": "The Ghost"},
    )
    assert resp.status_code == 400


def test_command_scene_info_and_advance(session_client):
    client, sid = session_client
    from src.interface.web import _sessions

    dm = _sessions[sid].dm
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

    r_info = client.post(f"/session/{sid}/command", json={"command": "scene"})
    assert r_info.status_code == 200
    assert r_info.json()["data"]["number"] == 1

    r_next = client.post(f"/session/{sid}/command", json={"command": "scene", "scene": "next"})
    assert r_next.status_code == 200
    assert r_next.json()["data"]["number"] == 2

    dm.advance_scene.side_effect = ValueError("Cannot move backwards")
    r_bad = client.post(f"/session/{sid}/command", json={"command": "scene", "scene": "1"})
    assert r_bad.status_code == 400


# ---------------------------------------------------------------------------
# Path traversal guard — GET /campaign/{name}/image/{filename}
# (The endpoint is defined in Phase 13; this test verifies the guard logic
#  in the web module is wired before that phase lands.)
# ---------------------------------------------------------------------------

def test_image_endpoint_traversal_rejected(client):
    resp = client.get("/campaign/example-campaign/image/../../../etc/passwd")
    # Must not return 200 with file contents; 404 or 400 are both acceptable
    assert resp.status_code in (404, 400, 422)


# ---------------------------------------------------------------------------
# WebSocket — opening narration cycle
# ---------------------------------------------------------------------------

def test_websocket_sends_opening_narration():
    """
    The WebSocket should send an 'opening' message on first connect
    after start_campaign() completes.
    """
    from src.interface.web import _sessions, app

    session, sid = _make_mock_session()
    session.dm.last_roll_results = []
    _sessions[sid] = session

    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                data = ws.receive_json()
                assert data["type"] == "opening"
                assert "tavern" in data["content"]
    finally:
        _sessions.pop(sid, None)


def test_websocket_unknown_session_sends_error():
    from src.interface.web import app

    with TestClient(app) as client:
        with client.websocket_connect("/session/no-such-id/chat") as ws:
            data = ws.receive_json()
            assert data["type"] == "error"


def test_start_session_includes_memory_health(client):
    from pathlib import Path

    from src.campaign.loader import Campaign

    mock_campaign_meta = Campaign(
        name="example-campaign",
        path=Path("/fake"),
        readme_path=Path("/fake/README.md"),
        character_path=Path("/fake/character.md"),
        creature_path=Path("/fake/creature.md"),
        book_path=Path("/fake/example-campaign.txt"),
    )
    mock_memory = MagicMock()
    mock_memory.load = AsyncMock()
    mock_memory.embed = AsyncMock(return_value=[[0.1] * 768])
    mock_memory.is_degraded = True
    mock_memory.health_issues = {"embeddings": "Embedding server unavailable"}
    mock_memory.consume_health_warnings = MagicMock(return_value=["Embedding server unavailable"])

    with (
        patch("src.interface.web.load_campaigns", return_value=[mock_campaign_meta]),
        patch("src.interface.web.parse_campaign", return_value=MagicMock()),
        patch("src.interface.web.load_rules", return_value=MagicMock()),
        patch("src.interface.web.create_provider", return_value=MagicMock()),
        patch("src.interface.web.MemoryManager", return_value=mock_memory),
        patch("src.interface.web.enrich_campaign", new_callable=AsyncMock),
    ):
        resp = client.post(
            "/session/start",
            json={"campaign": "example-campaign", "personality": "The Sage"},
        )

    assert resp.status_code == 200
    health = resp.json()["memory_health"]
    assert health["degraded"] is True
    assert "Embedding server unavailable" in health["warnings"]


def test_websocket_emits_memory_status_when_degraded():
    from src.interface.web import _sessions, app

    session, sid = _make_mock_session()
    session.memory.is_degraded = True
    session.memory.consume_health_warnings = MagicMock(
        return_value=["Graph memory ingestion failed (RuntimeError: boom)."]
    )
    _sessions[sid] = session

    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                opening = ws.receive_json()
                assert opening["type"] == "opening"
                status = ws.receive_json()
                assert status["type"] == "memory_status"
                assert status["degraded"] is True
                assert "Graph memory ingestion failed" in status["warnings"][0]
    finally:
        _sessions.pop(sid, None)


def test_command_combat_start_end_toggle_and_invalid(session_client):
    client, sid = session_client
    from src.interface.web import _sessions

    dm = _sessions[sid].dm
    dm.set_combat_mode.side_effect = [
        {"state": "combat", "in_combat": True, "changed": True},
        {"state": "exploration", "in_combat": False, "changed": True},
        {"state": "combat", "in_combat": True, "changed": True},
        ValueError("Usage: /combat [start|end|toggle]"),
    ]

    r_start = client.post(f"/session/{sid}/command", json={"command": "combat", "combat": "start"})
    assert r_start.status_code == 200
    assert r_start.json()["data"]["in_combat"] is True

    r_end = client.post(f"/session/{sid}/command", json={"command": "combat", "combat": "end"})
    assert r_end.status_code == 200
    assert r_end.json()["data"]["in_combat"] is False

    r_toggle = client.post(f"/session/{sid}/command", json={"command": "combat", "combat": "toggle"})
    assert r_toggle.status_code == 200
    assert r_toggle.json()["data"]["in_combat"] is True

    r_bad = client.post(f"/session/{sid}/command", json={"command": "combat", "combat": "nope"})
    assert r_bad.status_code == 400


def test_start_session_includes_state_and_active_character(client):
    from pathlib import Path

    from src.campaign.loader import Campaign
    from src.rules.reference import NarrativeState

    mock_campaign_meta = Campaign(
        name="example-campaign",
        path=Path("/fake"),
        readme_path=Path("/fake/README.md"),
        character_path=Path("/fake/character.md"),
        creature_path=Path("/fake/creature.md"),
        book_path=Path("/fake/example-campaign.txt"),
    )
    mock_parsed = MagicMock()
    mock_parsed.characters = [_mock_character()]
    mock_memory = MagicMock()
    mock_memory.load = AsyncMock()
    mock_memory.embed = AsyncMock(return_value=[[0.1] * 768])
    mock_memory.is_degraded = False
    mock_memory.health_issues = {}

    mock_dm = MagicMock()
    mock_dm.narrative_state = NarrativeState.EXPLORATION
    mock_dm.in_combat = False
    mock_dm.active_character = _mock_character()

    with (
        patch("src.interface.web.load_campaigns", return_value=[mock_campaign_meta]),
        patch("src.interface.web.parse_campaign", return_value=mock_parsed),
        patch("src.interface.web.load_rules", return_value=MagicMock()),
        patch("src.interface.web.create_provider", return_value=MagicMock()),
        patch("src.interface.web.MemoryManager", return_value=mock_memory),
        patch("src.interface.web.enrich_campaign", new_callable=AsyncMock),
        patch("src.interface.web.DungeonMaster", return_value=mock_dm),
    ):
        resp = client.post(
            "/session/start",
            json={"campaign": "example-campaign", "personality": "The Sage"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["narrative_state"] == "exploration"
    assert data["in_combat"] is False
    assert data["active_character"] == "Aldric"


def test_websocket_opening_marks_resumed_session():
    from src.interface.web import _sessions, app

    session, sid = _make_mock_session()
    session.dm.has_saved_session = True
    session.dm.start_campaign = AsyncMock(return_value="**Previously on…**\n\nYou entered the vault.")
    _sessions[sid] = session

    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                data = ws.receive_json()
                assert data["type"] == "opening"
                assert data["resumed"] is True
                assert "Previously on" in data["content"]
    finally:
        _sessions.pop(sid, None)


def test_command_fullreset_uses_dm_full_reset(session_client):
    client, sid = session_client
    from src.interface.web import _sessions

    session = _sessions[sid]
    session.started = True
    session.dm.full_reset = AsyncMock()
    resp = client.post(f"/session/{sid}/command", json={"command": "fullreset"})
    assert resp.status_code == 200
    assert resp.json()["command"] == "fullreset"
    assert session.started is False
    session.dm.full_reset.assert_awaited_once()


# ---------------------------------------------------------------------------
# Ticket #10 — non-blocking streaming, two-phase dice, offline & markdown
# ---------------------------------------------------------------------------


def _make_real_dm_session(chunks_by_call: list, *, session_id: str = "real-dm-sid"):
    """Build a SessionState backed by a real DungeonMaster and scripted LLM."""
    from src.campaign.parser import AbilityScores, Character, ParsedCampaign
    from src.dm.dungeon_master import DungeonMaster
    from src.interface.web import SessionState
    from src.rules.loader import RulesReference

    char = Character(
        name="Aldric",
        character_class="Fighter",
        level=3,
        hit_points=28,
        armor_class=16,
        speed=30,
        proficiency_bonus=2,
        passive_perception=11,
        ability_scores=AbilityScores(strength=16, dexterity=12, constitution=14),
        raw_markdown="",
    )
    campaign = ParsedCampaign(
        summary="Test adventure",
        characters=[char],
        creatures=[],
        scenes=["Scene 1"],
        scene_titles=["Scene 1"],
        raw_book="Scene 1",
    )
    rules = RulesReference(edition="5e", sections={"core": "core"})

    memory = MagicMock()
    memory.campaign_progress = 0
    memory.turn_count = 0
    memory.session_messages = MagicMock(return_value=[])
    memory.record_turn = AsyncMock()
    memory.get_context = AsyncMock(return_value="")
    memory.flush_pending = AsyncMock()
    memory.is_degraded = False
    memory.health_issues = {}
    memory.consume_health_warnings = MagicMock(return_value=[])
    memory.character_state = None
    memory.memo_store = None

    call_idx = 0

    def _stream(_messages, **_kwargs):
        nonlocal call_idx
        item = chunks_by_call[call_idx]
        call_idx += 1
        return item() if callable(item) else iter(item)

    llm = MagicMock()
    llm.complete = MagicMock(return_value="You stand in a quiet tavern.")
    llm.stream = MagicMock(side_effect=_stream)
    llm.context_window = 4096

    dm = DungeonMaster(llm=llm, campaign=campaign, rules=rules, memory=memory)
    session = SessionState(dm=dm, memory=memory, campaign=campaign, rules=rules, started=True)
    return session, session_id


def test_websocket_interrupts_slow_blocking_stream_promptly():
    import time

    from src.interface.web import _sessions, app

    def _slow_gen():
        yield "The goblin lunges "
        time.sleep(3.0)
        yield "and hits you!"

    session, sid = _make_real_dm_session([_slow_gen], session_id="slow-interrupt-sid")
    _sessions[sid] = session

    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                assert ws.receive_json()["type"] == "reconnected"
                assert ws.receive_json()["type"] == "state"

                ws.send_json({"type": "message", "content": "I dodge."})
                first = ws.receive_json()
                assert first == {"type": "token", "content": "The goblin lunges "}

                t0 = time.monotonic()
                ws.send_json({"type": "interrupt"})
                events = []
                while True:
                    evt = ws.receive_json()
                    events.append(evt)
                    if evt["type"] == "done":
                        break
                elapsed = time.monotonic() - t0

                assert elapsed < 0.8
                assert any(e["type"] == "interrupted" for e in events)
                assert all("hits you" not in e.get("content", "") for e in events)
    finally:
        _sessions.pop(sid, None)


def test_websocket_two_phase_dice_digital_and_physical_flows():
    from src.interface.web import _sessions, app

    # Digital roll
    session, sid = _make_real_dm_session(
        [
            ["You swing! [ROLL: attack 1d20+5]"],
            ["Your blade ", "strikes true!"],
        ],
        session_id="two-phase-digital-sid",
    )
    _sessions[sid] = session
    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                assert ws.receive_json()["type"] == "reconnected"
                assert ws.receive_json()["type"] == "state"

                ws.send_json({"type": "message", "content": "I attack!"})
                assert ws.receive_json() == {"type": "token", "content": "You swing! "}
                req_msg = ws.receive_json()
                assert req_msg["type"] == "roll_request"
                assert len(req_msg["rolls"]) == 1
                assert req_msg["rolls"][0]["label"] == "attack"
                assert req_msg["rolls"][0]["expression"] == "1d20+5"

                ws.send_json({"type": "roll_response", "rolls": [{"mode": "digital"}]})
                roll_msg = ws.receive_json()
                assert roll_msg["type"] == "roll"
                assert roll_msg["result"]["label"] == "attack"
                assert len(roll_msg["result"]["rolls"]) == 1

                tokens = []
                while True:
                    evt = ws.receive_json()
                    if evt["type"] == "token":
                        tokens.append(evt["content"])
                    elif evt["type"] == "done":
                        break
                assert "".join(tokens) == "Your blade strikes true!"
    finally:
        _sessions.pop(sid, None)

    # Physical total + invalid input recovery
    session2, sid2 = _make_real_dm_session(
        [
            ["Sneak past! [ROLL: stealth 1d20+2]"],
            ["You vanish into shadow."],
        ],
        session_id="two-phase-physical-sid",
    )
    _sessions[sid2] = session2
    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid2}/chat") as ws:
                assert ws.receive_json()["type"] == "reconnected"
                assert ws.receive_json()["type"] == "state"

                ws.send_json({"type": "message", "content": "I sneak."})
                assert ws.receive_json() == {"type": "token", "content": "Sneak past! "}
                assert ws.receive_json()["type"] == "roll_request"

                # Invalid physical total sends error and keeps awaiting a valid roll_response.
                ws.send_json(
                    {"type": "roll_response", "rolls": [{"mode": "physical", "total": "abc"}]}
                )
                err = ws.receive_json()
                assert err["type"] == "error"

                ws.send_json(
                    {"type": "roll_response", "rolls": [{"mode": "physical", "total": 18}]}
                )
                roll_msg = ws.receive_json()
                assert roll_msg["type"] == "roll"
                assert roll_msg["result"]["total"] == 18
                assert roll_msg["result"]["rolls"] == []

                tokens = []
                while True:
                    evt = ws.receive_json()
                    if evt["type"] == "token":
                        tokens.append(evt["content"])
                    elif evt["type"] == "done":
                        break
                assert "".join(tokens) == "You vanish into shadow."
    finally:
        _sessions.pop(sid2, None)


def test_websocket_interrupt_during_roll_request_cancels_pending_rolls():
    from src.interface.web import _sessions, app

    session, sid = _make_real_dm_session(
        [["Steady yourself! [ROLL: save 1d20+1]"]],
        session_id="interrupt-during-roll-sid",
    )
    _sessions[sid] = session
    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                assert ws.receive_json()["type"] == "reconnected"
                assert ws.receive_json()["type"] == "state"

                ws.send_json({"type": "message", "content": "I brace."})
                assert ws.receive_json() == {"type": "token", "content": "Steady yourself! "}
                assert ws.receive_json()["type"] == "roll_request"

                ws.send_json({"type": "interrupt"})
                events = []
                while True:
                    evt = ws.receive_json()
                    events.append(evt)
                    if evt["type"] == "done":
                        break
                assert any(e["type"] == "interrupted" for e in events)
                assert session.dm.pending_roll_requests == []
    finally:
        _sessions.pop(sid, None)


def _run_node_esm(script: str) -> str:
    import json
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    static_dir = Path(__file__).resolve().parent.parent / "src" / "interface" / "static"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_static = Path(tmpdir) / "static"
        tmp_static.mkdir(parents=True, exist_ok=True)
        shutil.copy2(static_dir / "app.js", tmp_static / "app.js")
        js_dir = static_dir / "js"
        if js_dir.is_dir():
            shutil.copytree(js_dir, tmp_static / "js")
        (tmp_static / "package.json").write_text(
            json.dumps({"type": "module"}), encoding="utf-8"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script, str(tmp_static)],
            capture_output=True,
            text=True,
            check=False,
        )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    return proc.stdout.strip()


def test_frontend_markdown_renders_separate_bullet_lists_distinctly():
    import json

    script = r"""
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const staticDir = process.argv[1];
const mdMod = await import(pathToFileURL(path.join(staticDir, 'js', 'markdown.js')).href);
const appMod = await import(pathToFileURL(path.join(staticDir, 'app.js')).href);
const md = [
  'First list:',
  '- Alpha',
  '- Beta',
  '',
  'Middle paragraph stays a paragraph.',
  '',
  '- Gamma',
  '- Delta',
].join('\n');
const html = mdMod.renderMarkdown(md);
console.log(JSON.stringify({
  html,
  appReexports: typeof appMod.renderMarkdown === 'function',
}));
"""
    out = json.loads(_run_node_esm(script))
    html = out["html"]
    assert out["appReexports"] is True
    assert html.count("<ul>") == 2
    assert html.count("</ul>") == 2
    assert "<p>Middle paragraph stays a paragraph.</p>" in html


def test_frontend_offline_avatar_fallback_without_three_or_gsap():
    import json

    script = r"""
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const staticDir = process.argv[1];
const avatarMod = await import(pathToFileURL(path.join(staticDir, 'js', 'avatar.js')).href);
const fakeCtx = {
  ops: [],
  clearRect() { this.ops.push('clear'); },
  createRadialGradient() { return { addColorStop() {} }; },
  fillRect() { this.ops.push('rect'); },
  beginPath() {},
  arc() {},
  fill() {},
  stroke() {},
  fillText(t) { this.ops.push('text:' + t); },
  save() {},
  restore() {},
};
const fakeCanvas = {
  width: 0,
  height: 0,
  offsetWidth: 180,
  offsetHeight: 200,
  classList: { add() {}, remove() {} },
  getContext(type) { return type === '2d' ? fakeCtx : null; },
};
const avatar = avatarMod.createDmAvatar(fakeCanvas, { name: 'The Sage' });
avatar.switchPersonality({ name: 'The Warden' });
avatar.destroy();

// Explicit fallback element
const explicitFallback = { textContent: '', title: '', style: {}, classList: { add() {}, remove() {} } };
const noCtxCanvas = {
  offsetWidth: 180,
  offsetHeight: 200,
  classList: { add() {}, remove() {} },
  getContext() { return null; },
};
const fbExplicit = avatarMod.createDmAvatar(noCtxCanvas, { name: 'The Bard' }, explicitFallback);
fbExplicit.destroy();

// Default globalThis.document lookup fallback element
const domFallback = { textContent: '', title: '', style: {}, classList: { add() {}, remove() {} } };
globalThis.document = {
  getElementById(id) { return id === 'avatar-fallback' ? domFallback : null; },
  querySelectorAll() { return []; },
};
const fbDom = avatarMod.createDmAvatar(noCtxCanvas, { name: 'The Mentor' });
fbDom.destroy();

console.log(JSON.stringify({
  ok: Boolean(avatar),
  ops: fakeCtx.ops,
  fallbackText: explicitFallback.textContent,
  domFallbackText: domFallback.textContent,
}));
"""
    out = json.loads(_run_node_esm(script))
    assert out["ok"] is True
    assert len(out["ops"]) > 0
    assert any("clear" == op for op in out["ops"])
    assert out["fallbackText"] == "BA"
    assert out["domFallbackText"] == "ME"


def test_web_assets_contain_no_external_urls(client):
    import re
    from pathlib import Path

    static_dir = Path(__file__).resolve().parent.parent / "src" / "interface" / "static"
    js_assets = [
        "/static/app.js",
        "/static/js/markdown.js",
        "/static/js/avatar.js",
        "/static/js/party_sheet.js",
        "/static/js/chat.js",
        "/static/js/commands.js",
    ]
    for path in ["/", "/static/style.css", *js_assets]:
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed to load {path}"
        body = resp.text
        assert "http://" not in body, f"Unexpected http:// URL in {path}"
        assert "https://" not in body, f"Unexpected https:// URL in {path}"
        if path.endswith(".js"):
            content_type = resp.headers.get("content-type", "").lower()
            assert "javascript" in content_type, (
                f"Expected JavaScript MIME type for {path}, got {content_type!r}"
            )

    index_html = client.get("/").text
    assert '<script type="module" src="/static/app.js"></script>' in index_html
    assert '<script defer src="/static/app.js"></script>' not in index_html

    import_re = re.compile(r"""import\s+(?:[^'"]+?\s+from\s+)?['"]([^'"]+)['"]""")
    for asset_url in js_assets:
        rel = asset_url.removeprefix("/static/")
        source_file = (static_dir / rel).resolve()
        source = source_file.read_text(encoding="utf-8")
        for spec in import_re.findall(source):
            assert spec.startswith(("./", "../")), (
                f"Non-relative import {spec!r} in {asset_url}"
            )
            assert spec.endswith(".js"), (
                f"Expected explicit .js extension for import {spec!r} in {asset_url}"
            )
            target = (source_file.parent / spec).resolve()
            assert target.is_relative_to(static_dir.resolve()), (
                f"Import {spec!r} escapes static dir in {asset_url}"
            )
            assert target.is_file(), f"Missing imported module {target} from {asset_url}"
            target_url = "/static/" + target.relative_to(static_dir.resolve()).as_posix()
            assert client.get(target_url).status_code == 200


def test_frontend_submit_locks_input_shows_thinking_and_prevents_double_submit():
    import json

    script = r"""
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const makeEl = (tag = 'div', id = '') => {
  const classes = new Set();
  const children = [];
  return {
    id,
    tagName: tag.toUpperCase(),
    value: '',
    disabled: false,
    textContent: '',
    innerHTML: '',
    style: {},
    dataset: {},
    scrollHeight: 100,
    scrollTop: 0,
    parentNode: null,
    children,
    classList: {
      add(...cs) { cs.forEach(c => classes.add(c)); },
      remove(...cs) { cs.forEach(c => classes.delete(c)); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
      },
      contains(c) { return classes.has(c); },
    },
    addEventListener() {},
    setAttribute() {},
    focus() {},
    appendChild(child) { child.parentNode = this; children.push(child); return child; },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx >= 0) { children.splice(idx, 1); child.parentNode = null; }
    },
    querySelectorAll() { return []; },
    querySelector() { return null; },
  };
};

const els = {
  'chat-log': makeEl('div', 'chat-log'),
  'player-input': makeEl('textarea', 'player-input'),
  'send-btn': makeEl('button', 'send-btn'),
  'interrupt-btn': makeEl('button', 'interrupt-btn'),
};
const sent = [];
globalThis.WebSocket = { OPEN: 1 };
globalThis.document = {
  getElementById: id => els[id] || null,
  createElement: tag => makeEl(tag),
  querySelectorAll: () => [],
};

const staticDir = process.argv[1];
const appMod = await import(pathToFileURL(path.join(staticDir, 'app.js')).href);
appMod.state.ws = { readyState: 1, send: data => sent.push(JSON.parse(data)) };

els['player-input'].value = 'I inspect the door.';
appMod.sendMessage();
const afterFirstSend = {
  disabled: els['player-input'].disabled,
  sendDisabled: els['send-btn'].disabled,
  pending: appMod.state.pending,
  hasThinking: els['chat-log'].children.some(c => (c.className || '').includes('msg-thinking')),
  sentCount: sent.length,
};

// Attempt duplicate submit while thinking
els['player-input'].value = 'Duplicate click!';
appMod.sendMessage();
const afterDuplicate = {
  sentCount: sent.length,
  pending: appMod.state.pending,
};

appMod.finishStreaming();
const afterDone = {
  disabled: els['player-input'].disabled,
  sendDisabled: els['send-btn'].disabled,
  pending: appMod.state.pending,
  hasThinking: els['chat-log'].children.some(c => (c.className || '').includes('msg-thinking')),
};

console.log(JSON.stringify({ afterFirstSend, afterDuplicate, afterDone }));
"""
    out = json.loads(_run_node_esm(script))
    assert out["afterFirstSend"] == {
        "disabled": True,
        "sendDisabled": True,
        "pending": True,
        "hasThinking": True,
        "sentCount": 1,
    }
    assert out["afterDuplicate"] == {"sentCount": 1, "pending": True}
    assert out["afterDone"] == {
        "disabled": False,
        "sendDisabled": False,
        "pending": False,
        "hasThinking": False,
    }


def test_frontend_streaming_interrupt_and_two_phase_dice_prompt():
    import json

    script = r"""
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const makeEl = (tag = 'div', id = '') => {
  const classes = new Set();
  const children = [];
  const listeners = {};
  const matches = (node, sel) => {
    if (sel.startsWith('.')) return (node.className || '').split(/\s+/).includes(sel.slice(1));
    if (sel.includes(',')) return sel.split(',').some(s => matches(node, s.trim()));
    return (node.tagName || '').toLowerCase() === sel.toLowerCase();
  };
  const collect = (node, sel, acc = []) => {
    for (const c of node.children || []) {
      if (matches(c, sel)) acc.push(c);
      collect(c, sel, acc);
    }
    return acc;
  };
  return {
    id,
    tagName: tag.toUpperCase(),
    className: '',
    value: '',
    disabled: false,
    textContent: '',
    innerHTML: '',
    style: {},
    dataset: {},
    scrollHeight: 120,
    scrollTop: 0,
    parentNode: null,
    children,
    classList: {
      add(...cs) {
        cs.forEach(c => {
          classes.add(c);
          if (!this._sync) return;
        });
        this._syncClass();
      },
      remove(...cs) {
        cs.forEach(c => classes.delete(c));
        this._syncClass();
      },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
        this._syncClass();
      },
      contains(c) { return classes.has(c) || (this._owner.className || '').split(/\s+/).includes(c); },
      _owner: null,
      _syncClass() {
        const base = (this._owner.className || '').split(/\s+/).filter(Boolean);
        for (const c of classes) if (!base.includes(c)) base.push(c);
        this._owner.className = base.filter(c => classes.has(c) || !c).join(' ');
      },
    },
    addEventListener(ev, fn) { listeners[ev] = fn; },
    dispatch(ev, evtObj) { if (listeners[ev]) listeners[ev](evtObj); },
    setAttribute() {},
    focus() {},
    appendChild(child) { child.parentNode = this; children.push(child); return child; },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx >= 0) { children.splice(idx, 1); child.parentNode = null; }
    },
    querySelectorAll(sel) { return collect(this, sel); },
    querySelector(sel) { return collect(this, sel)[0] || null; },
  };
};
const initEl = (tag = 'div', id = '') => {
  const el = makeEl(tag, id);
  el.classList._owner = el;
  return el;
};

const els = {
  'chat-log': initEl('div', 'chat-log'),
  'player-input': initEl('textarea', 'player-input'),
  'send-btn': initEl('button', 'send-btn'),
  'interrupt-btn': initEl('button', 'interrupt-btn'),
};
const sent = [];
globalThis.WebSocket = { OPEN: 1 };
globalThis.document = {
  getElementById: id => els[id] || null,
  createElement: tag => initEl(tag),
  querySelectorAll: () => [],
};

const staticDir = process.argv[1];
const appMod = await import(pathToFileURL(path.join(staticDir, 'app.js')).href);
appMod.state.ws = { readyState: 1, send: data => sent.push(JSON.parse(data)) };

els['player-input'].value = 'I strike!';
appMod.sendMessage();
appMod.handleServerMsg({ type: 'token', content: '**Clash!**' });
const duringStream = {
  streaming: appMod.state.streaming,
  sendHidden: els['send-btn'].classList.contains('hidden'),
  stopHidden: els['interrupt-btn'].classList.contains('hidden'),
  bubbleHtml: appMod.state.currentDmBubble ? appMod.state.currentDmBubble.innerHTML : '',
};

appMod.handleServerMsg({
  type: 'roll_request',
  rolls: [
    { label: 'attack', die: 20, expression: '1d20+5', advantage: true },
    { label: 'damage', die: 6, expression: '2d6' },
  ],
});
const cards = els['chat-log'].querySelectorAll('.roll-prompt-card');
const card = cards[0];
const inputs = card.querySelectorAll('input');
const buttons = card.querySelectorAll('button');
const submitBtn = buttons.find(b => b.textContent.includes('Submit'));
const errEl = card.querySelector('.error-msg');

inputs[0].value = 'abc';
submitBtn.dispatch('click');
const badValidation = {
  errorHidden: errEl.classList.contains('hidden'),
  errorText: errEl.textContent,
  sentTypes: sent.map(s => s.type),
};

inputs[0].value = '17';
inputs[1].value = '';
submitBtn.dispatch('click');
const afterRollSubmit = {
  lastPayload: sent[sent.length - 1],
  resolved: card.classList.contains('roll-prompt-card--resolved'),
  disabledInputs: inputs.every(i => i.disabled),
  pending: appMod.state.pending,
};

appMod.handleServerMsg({ type: 'token', content: 'A grazing hit.' });
const streamingBubble = appMod.state.currentDmBubble;
appMod.handleServerMsg({ type: 'interrupted' });
const interruptedFlag = streamingBubble.classList.contains('interrupted');
appMod.handleServerMsg({ type: 'done' });
const afterDone = {
  streaming: appMod.state.streaming,
  inputDisabled: els['player-input'].disabled,
  sendHidden: els['send-btn'].classList.contains('hidden'),
  stopHidden: els['interrupt-btn'].classList.contains('hidden'),
};

console.log(JSON.stringify({
  duringStream,
  cardCount: cards.length,
  badValidation,
  afterRollSubmit,
  interruptedFlag,
  afterDone,
}));
"""
    out = json.loads(_run_node_esm(script))
    assert out["duringStream"]["streaming"] is True
    assert out["duringStream"]["sendHidden"] is True
    assert out["duringStream"]["stopHidden"] is False
    assert "<strong>Clash!</strong>" in out["duringStream"]["bubbleHtml"]
    assert out["cardCount"] == 1
    assert out["badValidation"]["errorHidden"] is False
    assert "whole number" in out["badValidation"]["errorText"].lower()
    assert out["badValidation"]["sentTypes"] == ["message"]
    assert out["afterRollSubmit"]["lastPayload"] == {
        "type": "roll_response",
        "rolls": [{"mode": "physical", "total": 17}, {"mode": "digital"}],
    }
    assert out["afterRollSubmit"]["resolved"] is True
    assert out["afterRollSubmit"]["disabledInputs"] is True
    assert out["afterRollSubmit"]["pending"] is True
    assert out["interruptedFlag"] is True
    assert out["afterDone"] == {
        "streaming": False,
        "inputDisabled": False,
        "sendHidden": False,
        "stopHidden": True,
    }


def test_frontend_slash_commands_confirm_modals_and_queued_rolls():
    import json

    script = r"""
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const makeEl = (tag = 'div', id = '') => {
  const classes = new Set();
  const children = [];
  const listeners = {};
  return {
    id,
    tagName: tag.toUpperCase(),
    className: '',
    value: '',
    checked: false,
    disabled: false,
    textContent: '',
    innerHTML: '',
    style: {},
    dataset: {},
    scrollHeight: 60,
    scrollTop: 0,
    children,
    classList: {
      add(...cs) { cs.forEach(c => classes.add(c)); },
      remove(...cs) { cs.forEach(c => classes.delete(c)); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
      },
      contains(c) { return classes.has(c); },
    },
    addEventListener(ev, fn) { listeners[ev] = fn; },
    dispatch(ev, evtObj) { if (listeners[ev]) listeners[ev](evtObj); },
    appendChild(child) { children.push(child); return child; },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx >= 0) children.splice(idx, 1);
    },
    setAttribute() {},
    focus() {},
    querySelectorAll() { return []; },
    querySelector() { return null; },
  };
};

const els = {
  'chat-log': makeEl('div', 'chat-log'),
  'player-input': makeEl('textarea', 'player-input'),
  'send-btn': makeEl('button', 'send-btn'),
  'interrupt-btn': makeEl('button', 'interrupt-btn'),
  'queued-rolls-bar': makeEl('div', 'queued-rolls-bar'),
  'roll-to-chat-toggle': makeEl('input', 'roll-to-chat-toggle'),
  'confirm-modal': makeEl('div', 'confirm-modal'),
  'confirm-modal-title': makeEl('h2', 'confirm-modal-title'),
  'confirm-modal-message': makeEl('p', 'confirm-modal-message'),
  'confirm-modal-cancel': makeEl('button', 'confirm-modal-cancel'),
  'confirm-modal-ok': makeEl('button', 'confirm-modal-ok'),
};
els['confirm-modal'].classList.add('hidden');
els['queued-rolls-bar'].classList.add('hidden');
els['roll-to-chat-toggle'].checked = true;

const fetchCalls = [];
const wsCalls = [];
globalThis.WebSocket = { OPEN: 1 };
globalThis.fetch = async (url, opts) => {
  fetchCalls.push({ url, body: JSON.parse(opts.body) });
  return {
    ok: true,
    json: async () => ({ command: JSON.parse(opts.body).command, data: { message: 'ok', active_character: 'Mira' } }),
  };
};
globalThis.document = {
  getElementById: id => els[id] || null,
  createElement: tag => makeEl(tag),
  querySelectorAll: () => [],
};

const staticDir = process.argv[1];
const appMod = await import(pathToFileURL(path.join(staticDir, 'app.js')).href);
appMod.state.sessionId = 'sid-123';
appMod.state.ws = { readyState: 1, send: data => wsCalls.push(JSON.parse(data)) };

els['player-input'].value = '/hp -5';
appMod.sendMessage();
els['player-input'].value = '/party Mira';
appMod.sendMessage();
await new Promise(r => setTimeout(r, 10));

const afterSlash = {
  fetchBodies: fetchCalls.map(c => c.body),
  wsCount: wsCalls.length,
};

els['player-input'].value = '/reset';
appMod.sendMessage();
const resetModalOpen = !els['confirm-modal'].classList.contains('hidden');
const fetchCountBeforeConfirm = fetchCalls.length;
els['confirm-modal-ok'].dispatch('click');
await new Promise(r => setTimeout(r, 10));

els['player-input'].value = '/fullreset';
appMod.sendMessage();
const fullResetTitle = els['confirm-modal-title'].textContent;
els['confirm-modal-cancel'].dispatch('click');

// Queue a roll and attach to next chat message
const manualRoll = { label: 'check', die: 20, rolls: [15], modifier: 2, total: 17 };
appMod.renderCommandResult({ command: 'roll', data: manualRoll });
const barHiddenWhileQueued = els['queued-rolls-bar'].classList.contains('hidden');
els['player-input'].value = 'I check for traps.';
appMod.sendMessage();

console.log(JSON.stringify({
  afterSlash,
  resetModalOpen,
  fetchCountBeforeConfirm,
  fetchCountAfterConfirm: fetchCalls.length,
  lastConfirmedCmd: fetchCalls[fetchCalls.length - 1]?.body,
  fullResetTitle,
  barHiddenWhileQueued,
  queuedAfterSend: appMod.state.queuedManualRolls.length,
  barHiddenAfterSend: els['queued-rolls-bar'].classList.contains('hidden'),
  sentMessage: wsCalls[0],
}));
"""
    out = json.loads(_run_node_esm(script))
    assert out["afterSlash"] == {
        "fetchBodies": [
            {"command": "hp", "hp": "-5"},
            {"command": "party", "party": "Mira"},
        ],
        "wsCount": 0,
    }
    assert out["resetModalOpen"] is True
    assert out["fetchCountBeforeConfirm"] == 2
    assert out["fetchCountAfterConfirm"] == 3
    assert out["lastConfirmedCmd"] == {"command": "reset"}
    assert "Full" in out["fullResetTitle"]
    assert out["barHiddenWhileQueued"] is False
    assert out["queuedAfterSend"] == 0
    assert out["barHiddenAfterSend"] is True
    assert out["sentMessage"] == {
        "type": "message",
        "content": "I check for traps.",
        "manual_rolls": [{"label": "check", "die": 20, "rolls": [15], "modifier": 2, "total": 17}],
    }


# ---------------------------------------------------------------------------
# Ticket #12 — /retry and /undo turn recovery in Web UI
# ---------------------------------------------------------------------------


def test_command_undo_and_retry_empty_and_active(session_client):
    client, sid = session_client
    from src.interface.web import _sessions

    dm = _sessions[sid].dm
    dm.undo_last_turn = AsyncMock(
        side_effect=[
            None,
            {
                "player_input": "I search the desk.",
                "speaker": "Aldric",
                "dm_response": "Old reply.",
                "turn": 2,
                "ingestion_cancelled": True,
            },
        ]
    )
    dm.retry_last_turn = AsyncMock(
        side_effect=[
            None,
            {
                "player_input": "I open the door.",
                "speaker": "Aldric",
                "dm_response": "Old reply.",
                "turn": 2,
                "ingestion_cancelled": True,
                "response": "A cool breeze greets you.",
            },
        ]
    )

    r_undo_empty = client.post(f"/session/{sid}/command", json={"command": "undo"})
    assert r_undo_empty.status_code == 200
    assert r_undo_empty.json()["data"]["undone"] is False

    r_undo = client.post(f"/session/{sid}/command", json={"command": "undo"})
    assert r_undo.status_code == 200
    assert r_undo.json()["data"]["undone"] is True
    assert r_undo.json()["data"]["ingestion_cancelled"] is True

    r_retry_empty = client.post(f"/session/{sid}/command", json={"command": "retry"})
    assert r_retry_empty.status_code == 200
    assert r_retry_empty.json()["data"]["retried"] is False

    r_retry = client.post(f"/session/{sid}/command", json={"command": "retry"})
    assert r_retry.status_code == 200
    assert r_retry.json()["data"]["retried"] is True
    assert r_retry.json()["data"]["response"] == "A cool breeze greets you."


def test_websocket_retry_regenerates_last_turn_and_handles_empty():
    from src.interface.web import _sessions, app

    session, sid = _make_real_dm_session(
        [
            ["Hallucinated response."],
            ["Corrected ", "response."],
        ],
        session_id="ws-retry-sid",
    )
    _sessions[sid] = session
    # Wire real undo behavior against a simple list for the test
    history: list[dict] = []

    async def _rec(player_input, dm_response, turn, speaker=None):
        history.append({"player_input": player_input, "dm_response": dm_response, "turn": turn, "speaker": speaker})

    async def _undo():
        if not history:
            return None
        last = history.pop()
        return {**last, "ingestion_cancelled": True}

    session.memory.record_turn = AsyncMock(side_effect=_rec)
    session.memory.undo_last_turn = AsyncMock(side_effect=_undo)

    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                assert ws.receive_json()["type"] == "reconnected"
                assert ws.receive_json()["type"] == "state"

                # Retry before any turn gives graceful feedback.
                ws.send_json({"type": "retry"})
                empty_evt = ws.receive_json()
                assert empty_evt["type"] == "retry_result"
                assert empty_evt["retried"] is False
                assert ws.receive_json()["type"] == "done"

                # Play turn 1
                ws.send_json({"type": "message", "content": "I knock softly."})
                assert ws.receive_json() == {"type": "token", "content": "Hallucinated response."}
                assert ws.receive_json()["type"] == "state"
                assert ws.receive_json()["type"] == "done"

                # Retry turn 1
                ws.send_json({"type": "retry"})
                started = ws.receive_json()
                assert started["type"] == "retry_started"
                assert started["player_input"] == "I knock softly."
                assert started["ingestion_cancelled"] is True
                tokens = []
                while True:
                    evt = ws.receive_json()
                    if evt["type"] == "token":
                        tokens.append(evt["content"])
                    elif evt["type"] == "done":
                        break
                assert "".join(tokens) == "Corrected response."
                assert len(history) == 1
                assert history[0]["dm_response"] == "Corrected response."
    finally:
        _sessions.pop(sid, None)


# ---------------------------------------------------------------------------
# Ticket #13 — live Character/Party sheet, party switching, session controls
# ---------------------------------------------------------------------------


def _make_party_web_session(tmp_path, chunks_by_call=None, *, session_id="party-web-sid"):
    from src.campaign.parser import AbilityScores, Character, ParsedCampaign
    from src.dm.dungeon_master import DungeonMaster
    from src.dm.memory.character_state import CharacterStateStore
    from src.interface.web import SessionState
    from src.rules.loader import RulesReference

    aldric = Character(
        name="Aldric Stormblade",
        race="Human",
        character_class="Fighter",
        subclass="Champion",
        level=3,
        hit_points=28,
        armor_class=16,
        speed=30,
        proficiency_bonus=2,
        passive_perception=11,
        equipment=[{"item": "Longsword"}, {"item": "15 gp"}],
        ability_scores=AbilityScores(strength=16, dexterity=12, constitution=14),
        raw_markdown="",
    )
    mira = Character(
        name="Mira",
        race="Elf",
        character_class="Wizard",
        level=3,
        hit_points=18,
        armor_class=12,
        speed=30,
        proficiency_bonus=2,
        passive_perception=12,
        spell_slots={"1st": 4, "2nd": 2},
        equipment=[{"item": "Quarterstaff"}, {"item": "Spellbook"}],
        ability_scores=AbilityScores(intelligence=16, wisdom=12, dexterity=14),
        raw_markdown="",
    )
    campaign = ParsedCampaign(
        summary="Party test campaign",
        characters=[aldric, mira],
        creatures=[],
        scenes=["Scene 1"],
        scene_titles=["Scene 1"],
        raw_book="Scene 1",
    )
    rules = RulesReference(edition="5e", sections={"core": "core"})
    store = CharacterStateStore(tmp_path)
    store.sync_party(campaign.characters)

    memory = MagicMock()
    memory.campaign_progress = 0
    memory.turn_count = 0
    memory.session_messages = MagicMock(return_value=[])
    memory.record_turn = AsyncMock()
    memory.get_context = AsyncMock(return_value="")
    memory.flush_pending = AsyncMock()
    memory.is_degraded = False
    memory.health_issues = {}
    memory.consume_health_warnings = MagicMock(return_value=[])
    memory.character_state = store
    memory.memo_store = None
    memory.search_entity = AsyncMock(return_value=[{"fact": "Mira studied at the Spire."}])
    memory.reset_session = MagicMock()
    memory.full_reset = AsyncMock()

    seqs = list(chunks_by_call or [["Ok."]])
    idx = 0

    def _stream(_messages, **_kwargs):
        nonlocal idx
        seq = seqs[min(idx, len(seqs) - 1)]
        idx += 1
        return iter(seq)

    llm = MagicMock()
    llm.complete = MagicMock(return_value="Opening scene.")
    llm.stream = MagicMock(side_effect=_stream)
    llm.context_window = 4096

    dm = DungeonMaster(llm=llm, campaign=campaign, rules=rules, memory=memory)
    session = SessionState(dm=dm, memory=memory, campaign=campaign, rules=rules, started=True)
    return session, session_id


def test_party_switching_and_state_mutations_return_synced_ui_state(tmp_path):
    from src.interface.web import _sessions, app

    session, sid = _make_party_web_session(tmp_path, session_id="party-sync-sid")
    _sessions[sid] = session
    try:
        client = TestClient(app)
        # Switch by first name
        r_switch = client.post(
            f"/session/{sid}/command", json={"command": "party", "party": "Mira"}
        )
        assert r_switch.status_code == 200
        ui = r_switch.json()["ui_state"]
        assert ui["active_character"] == "Mira"
        assert ui["active_character_index"] == 1
        assert [c["name"] for c in ui["party_details"]] == ["Aldric Stormblade", "Mira"]

        # Switch back by 1-based number
        r_num = client.post(
            f"/session/{sid}/command", json={"command": "party", "party": "1"}
        )
        assert r_num.status_code == 200
        assert r_num.json()["ui_state"]["active_character"] == "Aldric Stormblade"

        # Mutate HP / condition / loot on active character and check ui_state stays synced
        r_hp = client.post(f"/session/{sid}/command", json={"command": "hp", "hp": "-6"})
        assert r_hp.status_code == 200
        aldric_ui = r_hp.json()["ui_state"]["party_details"][0]
        assert aldric_ui["hit_points"] == 22
        assert aldric_ui["max_hit_points"] == 28

        # Switch to Mira and spend a spell slot
        client.post(f"/session/{sid}/command", json={"command": "party", "party": "2"})
        r_slot = client.post(
            f"/session/{sid}/command", json={"command": "slot", "slot": "1st use"}
        )
        assert r_slot.status_code == 200
        mira_ui = r_slot.json()["ui_state"]["party_details"][1]
        assert mira_ui["spell_slots"]["1st"] == 3

        # Graph search, reset, fullreset endpoints
        r_graph_missing = client.post(f"/session/{sid}/command", json={"command": "graph"})
        assert r_graph_missing.status_code == 400
        r_graph = client.post(
            f"/session/{sid}/command", json={"command": "graph", "entity": "Mira"}
        )
        assert r_graph.status_code == 200
        assert r_graph.json()["data"][0]["fact"] == "Mira studied at the Spire."

        r_reset = client.post(f"/session/{sid}/command", json={"command": "reset"})
        assert r_reset.status_code == 200
        session.memory.reset_session.assert_called_once()

        r_full = client.post(f"/session/{sid}/command", json={"command": "fullreset"})
        assert r_full.status_code == 200
        assert "ui_state" in r_full.json()
    finally:
        _sessions.pop(sid, None)


def test_websocket_speaker_prefix_and_manual_roll_context(tmp_path):
    from src.interface.web import _sessions, app

    session, sid = _make_party_web_session(
        tmp_path,
        chunks_by_call=[["Mira unleashes flames!"]],
        session_id="ws-speaker-sid",
    )
    _sessions[sid] = session
    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/session/{sid}/chat") as ws:
                assert ws.receive_json()["type"] == "reconnected"
                init_state = ws.receive_json()
                assert init_state["type"] == "state"
                assert len(init_state["party_details"]) == 2

                ws.send_json(
                    {
                        "type": "message",
                        "content": "Mira: I cast fireball!",
                        "manual_rolls": [
                            {"label": "damage", "die": 6, "total": 24, "rolls": [4, 4, 4, 4, 4, 4]}
                        ],
                    }
                )
                switched = ws.receive_json()
                assert switched["type"] == "state"
                assert switched["active_character"] == "Mira"

                tokens = []
                while True:
                    evt = ws.receive_json()
                    if evt["type"] == "token":
                        tokens.append(evt["content"])
                    elif evt["type"] == "done":
                        break
                assert "".join(tokens) == "Mira unleashes flames!"

                sent_user_msg = session.dm._llm.stream.call_args[0][0][-1]["content"]
                assert sent_user_msg.startswith("[Mira] ")
                assert "I cast fireball!" in sent_user_msg
                assert "24" in sent_user_msg
                assert session.dm.active_character.name == "Mira"
    finally:
        _sessions.pop(sid, None)


def test_ticket_13_frontend_controls_textarea_and_party_sheet_escaping():
    import json
    from pathlib import Path

    html = (
        Path(__file__).resolve().parent.parent / "src" / "interface" / "static" / "index.html"
    ).read_text(encoding="utf-8")
    assert '<textarea id="player-input"' in html
    for needle in (
        'id="party-sheet"',
        'id="confirm-modal"',
        'id="toggle-sidebar-btn"',
        'data-cmd="graph"',
        'data-cmd="reset"',
        'data-cmd="fullreset"',
        'data-cmd="retry"',
        'data-cmd="undo"',
        'id="roll-to-chat-toggle"',
    ):
        assert needle in html

    script = r"""
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const makeEl = (tag = 'div', id = '') => {
  const classes = new Set();
  const listeners = {};
  return {
    id,
    tagName: tag.toUpperCase(),
    value: '',
    innerHTML: '',
    textContent: '',
    disabled: false,
    style: {},
    dataset: {},
    scrollHeight: 48,
    classList: {
      add(...cs) { cs.forEach(c => classes.add(c)); },
      remove(...cs) { cs.forEach(c => classes.delete(c)); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
      },
      contains(c) { return classes.has(c); },
    },
    addEventListener(ev, fn) { listeners[ev] = fn; },
    dispatch(ev, evtObj) { if (listeners[ev]) listeners[ev](evtObj); },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    appendChild() {},
    setAttribute() {},
    focus() {},
  };
};

const els = {
  'party-switcher': makeEl('div', 'party-switcher'),
  'active-char-sheet': makeEl('div', 'active-char-sheet'),
  'player-input': makeEl('textarea', 'player-input'),
  'send-btn': makeEl('button', 'send-btn'),
  'interrupt-btn': makeEl('button', 'interrupt-btn'),
  'chat-log': makeEl('div', 'chat-log'),
};
const sent = [];
globalThis.WebSocket = { OPEN: 1 };
globalThis.document = {
  getElementById: id => els[id] || null,
  createElement: tag => makeEl(tag),
  querySelectorAll: () => [],
};

const staticDir = process.argv[1];
const appMod = await import(pathToFileURL(path.join(staticDir, 'app.js')).href);

appMod.renderPartySheet([
  {
    name: 'Aldric <script>',
    race: 'Human',
    character_class: 'Fighter',
    level: 3,
    hit_points: 20,
    max_hit_points: 28,
    temp_hp: 4,
    armor_class: 16,
    speed: 30,
    proficiency_bonus: 2,
    passive_perception: 11,
    ability_scores: { strength: 16, dexterity: 12, constitution: 14, intelligence: 10, wisdom: 12, charisma: 10 },
    spell_slots: { '1st': 2 },
    max_spell_slots: { '1st': 3 },
    conditions: ['Poisoned'],
    gold: 15,
    equipment: [{ item: 'Longsword' }],
  },
  {
    name: 'Mira',
    race: 'Elf',
    character_class: 'Wizard',
    level: 3,
    hit_points: 18,
    max_hit_points: 18,
    temp_hp: 0,
    armor_class: 12,
    speed: 30,
    proficiency_bonus: 2,
    passive_perception: 12,
    ability_scores: { strength: 8, dexterity: 14, constitution: 12, intelligence: 16, wisdom: 12, charisma: 10 },
    spell_slots: { '1st': 4 },
    max_spell_slots: { '1st': 4 },
    conditions: [],
    gold: 5,
    equipment: [{ item: 'Spellbook' }],
  },
], 'Aldric <script>');

// Test Enter vs Shift+Enter on textarea
appMod.state.ws = { readyState: 1, send: d => sent.push(JSON.parse(d)) };
els['player-input'].value = 'Line 1';
let preventedShift = false;
els['player-input'].dispatch('keydown', { key: 'Enter', shiftKey: true, preventDefault() { preventedShift = true; } });
const afterShiftEnter = { sent: sent.length, prevented: preventedShift };

let preventedPlain = false;
els['player-input'].dispatch('keydown', { key: 'Enter', shiftKey: false, preventDefault() { preventedPlain = true; } });
const afterPlainEnter = { sent: sent.length, prevented: preventedPlain };

console.log(JSON.stringify({
  switcherHtml: els['party-switcher'].innerHTML,
  sheetHtml: els['active-char-sheet'].innerHTML,
  afterShiftEnter,
  afterPlainEnter,
}));
"""
    out = json.loads(_run_node_esm(script))
    assert "&lt;script&gt;" in out["switcherHtml"]
    assert "<script>" not in out["switcherHtml"]
    assert "Mira" in out["switcherHtml"]
    assert "Poisoned" in out["sheetHtml"]
    assert "Longsword" in out["sheetHtml"]
    assert "20/28" in out["sheetHtml"]
    assert "2/3" in out["sheetHtml"]
    assert out["afterShiftEnter"] == {"sent": 0, "prevented": False}
    assert out["afterPlainEnter"] == {"sent": 1, "prevented": True}


def test_status_returns_active_party_member_in_data(client):
    from src.interface import web as web_mod

    session, sid = _make_mock_session("status-active-party")
    aldric = _mock_character()
    mira = _mock_character()
    mira.name = "Mira"
    mira.character_class = "Wizard"
    mira.hit_points = 18
    session.campaign.characters = [aldric, mira]
    session.campaign.character = aldric
    session.dm.campaign = session.campaign
    session.dm.active_character_index = 1
    session.dm.party_live_states = MagicMock(return_value={})

    with patch.dict(web_mod._sessions, {sid: session}):
        resp = client.post(f"/session/{sid}/command", json={"command": "status"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["data"]["name"] == "Mira"
    assert [c["name"] for c in body["party"]] == ["Aldric", "Mira"]


def test_journal_and_graph_include_degraded_memory_health(client, tmp_path):
    from src.config import Settings
    from src.dm.memory.manager import MemoryManager
    from src.interface import web as web_mod

    session, sid = _make_mock_session("health-journal-graph")
    real_memory = MemoryManager(
        memory_dir=tmp_path,
        settings=Settings(memory_dir=tmp_path, raptor_enabled=False, memorag_enabled=False),
    )
    real_memory._campaign_name = "test-camp"
    mock_graph = MagicMock()
    mock_graph.get_entities = AsyncMock(side_effect=RuntimeError("graph offline"))
    mock_graph.search_entity = AsyncMock(side_effect=RuntimeError("graph offline"))
    real_memory._graph = mock_graph
    session.memory = real_memory

    with patch.dict(web_mod._sessions, {sid: session}):
        j_resp = client.post(f"/session/{sid}/command", json={"command": "journal"})
        j_repeat = client.post(f"/session/{sid}/command", json={"command": "journal"})
        g_resp = client.post(
            f"/session/{sid}/command", json={"command": "graph", "entity": "Aela"}
        )

    assert j_resp.status_code == 200
    assert j_repeat.status_code == 200
    assert g_resp.status_code == 200
    assert j_resp.json()["memory_health"]["degraded"] is True
    assert any("graph offline" in w for w in j_resp.json()["memory_health"]["warnings"])
    # Same failure is not re-emitted as duplicate chat warnings on repeated calls.
    assert j_repeat.json()["memory_health"]["degraded"] is True
    assert j_repeat.json()["memory_health"]["warnings"] == []
    assert g_resp.json()["memory_health"]["degraded"] is True
    assert g_resp.json()["memory_health"]["warnings"] == []

    # Recovery clears degraded state.
    mock_graph.get_entities = AsyncMock(return_value=[])
    with patch.dict(web_mod._sessions, {sid: session}):
        recovered = client.post(f"/session/{sid}/command", json={"command": "journal"})
    assert recovered.json()["memory_health"]["degraded"] is False


def test_dead_party_to_dict_helper_removed():
    import inspect

    from src.interface import web as web_mod

    assert not hasattr(web_mod, "_party_to_dict")
    assert "settings" not in inspect.signature(web_mod.get_campaigns).parameters


def test_frontend_render_command_result_updates_memory_health_badge():
    import json

    script = r"""
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const makeEl = () => {
  const classes = new Set(['hidden']);
  return {
    title: '',
    textContent: '',
    innerHTML: '',
    scrollHeight: 0,
    scrollTop: 0,
    children: [],
    appendChild(c) { this.children.push(c); },
    classList: {
      add(...cs) { cs.forEach(c => classes.add(c)); },
      remove(...cs) { cs.forEach(c => classes.delete(c)); },
      toggle(c, force) {
        if (force === true) classes.add(c);
        else if (force === false) classes.delete(c);
      },
      contains(c) { return classes.has(c); },
    },
    addEventListener() {},
  };
};
const badge = makeEl();
const chatLog = makeEl();
globalThis.document = {
  getElementById(id) {
    if (id === 'memory-health-badge') return badge;
    if (id === 'chat-log') return chatLog;
    return null;
  },
  querySelectorAll() { return []; },
  createElement() { return makeEl(); },
};

const staticDir = process.argv[1];
const appMod = await import(pathToFileURL(path.join(staticDir, 'app.js')).href);
appMod.renderCommandResult({
  command: 'journal',
  data: [],
  memory_health: { degraded: true, warnings: ['Graph search offline'] },
});
console.log(JSON.stringify({
  badgeHidden: badge.classList.contains('hidden'),
  badgeTitle: badge.title,
  messages: chatLog.children.map(c => c.textContent),
}));
"""
    out = json.loads(_run_node_esm(script))
    assert out["badgeHidden"] is False
    assert "Graph search offline" in out["badgeTitle"]
    assert any("Graph search offline" in m for m in out["messages"])





