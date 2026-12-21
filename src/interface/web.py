"""
Web interface for Personal Dungeon Master (Phase 12).

A FastAPI application that serves the browser-based UI and exposes:

- ``GET  /``                              — single-page frontend
- ``GET  /campaigns``                     — available campaign list
- ``GET  /personalities``                 — all six DM personalities
- ``POST /session/start``                 — bootstrap a DM session
- ``POST /session/{id}/command``          — execute a non-streaming command
- ``WS   /session/{id}/chat``             — WebSocket streaming chat loop

WebSocket message contract
--------------------------
Client → Server::

    {"type": "message",       "content": "..."}      # player turn
    {"type": "roll_response", "rolls":   [...]}      # digital/physical roll results
    {"type": "interrupt"}                             # cancel current stream

Server → Client::

    {"type": "opening",       "content": "..."}      # first DM narration (on connect)
    {"type": "token",         "content": "..."}      # one streamed token
    {"type": "roll_request",  "rolls":   [...]}      # interactive dice prompt
    {"type": "roll",          "result":  {...}}      # dice roll panel data
    {"type": "interrupted"}                           # stream was cancelled
    {"type": "done"}                                  # stream complete
    {"type": "error",         "message": "..."}      # something went wrong

Run via ``src/main.py --interface web`` (adds ``--host``/``--port`` flags).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.campaign.loader import enrich_campaign, load_campaigns
from src.campaign.parser import ParsedCampaign, parse_campaign
from src.config import Settings
from src.config import settings as _default_settings
from src.dice.die import RollRequest, RollResult
from src.dice.roller import roll as roll_dice
from src.dm.dungeon_master import DungeonMaster
from src.dm.memory.character_state import CharacterLiveState, effective_inventory
from src.dm.memory.manager import MemoryManager
from src.dm.personality import DEFAULT_PERSONALITY, PERSONALITIES, get_personality
from src.interface.cli import _match_party_member, parse_speaker
from src.llm.factory import create_provider
from src.rules.loader import RulesReference, load_rules
from src.rules.reference import NarrativeState

log = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    """All runtime state for one browser session."""

    dm: DungeonMaster
    memory: MemoryManager
    campaign: ParsedCampaign
    rules: RulesReference
    started: bool = False  # True after start_campaign() has been called


# Global in-memory session store (local single-user app).
_sessions: dict[str, SessionState] = {}


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Personal Dungeon Master", docs_url=None, redoc_url=None)

# Serve static files (HTML/CSS/JS) if the directory exists.
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class StartRequest(BaseModel):
    campaign: str
    personality: str = "The Sage"


class CommandRequest(BaseModel):
    command: str
    entity: Optional[str] = None   # /graph <entity>
    expr: Optional[str] = None     # /roll <expr>
    personality: Optional[str] = None  # /personality switch
    topic: Optional[str] = None    # /rules <topic>
    scene: Optional[str] = None    # /scene [next|<number>]
    combat: Optional[str] = None   # /combat [start|end|toggle]
    party: Optional[str] = None    # /party [name|number]
    arg: Optional[str] = None      # generic command argument
    hp: Optional[str] = None       # /hp <+N|-N|N|temp N>
    slot: Optional[str] = None     # /slot <level> [use|restore|+N|-N]
    condition: Optional[str] = None  # /condition <add|remove> <name>
    rest: Optional[str] = None     # /rest <short|long> [hp]
    loot: Optional[str] = None     # /loot <add|remove> <item|N gp>


# ---------------------------------------------------------------------------
# Routes — static frontend
# ---------------------------------------------------------------------------


@app.get("/")
async def index() -> FileResponse:
    html = _STATIC_DIR / "index.html"
    if not html.exists():
        raise HTTPException(status_code=404, detail="Frontend not built")
    return FileResponse(str(html))


# ---------------------------------------------------------------------------
# Routes — metadata
# ---------------------------------------------------------------------------


@app.get("/campaigns")
async def get_campaigns(settings: Settings = None) -> list[dict]:
    cfg = settings or _default_settings
    try:
        campaigns = load_campaigns(cfg.campaigns_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return [{"name": c.name} for c in campaigns]


@app.get("/personalities")
async def get_personalities() -> list[dict]:
    return [
        {
            "name": p.name,
            "slug": p.slug,
            "description": p.description,
            "tone": p.tone,
            "verbosity": p.verbosity,
        }
        for p in PERSONALITIES
    ]


# ---------------------------------------------------------------------------
# Routes — session lifecycle
# ---------------------------------------------------------------------------


@app.post("/session/start")
async def start_session(body: StartRequest) -> dict:
    """
    Bootstrap a full DM session.

    Loads the campaign, rules, LLM provider, and memory in exactly the same
    order as ``src/main.py``.  Returns a ``session_id`` the frontend uses
    for all subsequent requests.

    The opening narration is **not** sent here — it is sent as a
    ``{"type": "opening", ...}`` message on the first WebSocket connect so
    the client can display it inside the chat panel.
    """
    cfg = _default_settings

    # -- Campaign ----------------------------------------------------------
    try:
        campaigns = load_campaigns(cfg.campaigns_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Cannot load campaigns: {exc}") from exc

    matches = [c for c in campaigns if c.name.lower() == body.campaign.lower()]
    if not matches:
        available = ", ".join(c.name for c in campaigns)
        raise HTTPException(
            status_code=404,
            detail=f"Campaign '{body.campaign}' not found. Available: {available}",
        )
    selected = matches[0]

    try:
        parsed = parse_campaign(selected)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Campaign parse error: {exc}") from exc

    # -- Rules -------------------------------------------------------------
    try:
        rules = load_rules(cfg)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Rules error: {exc}") from exc

    # -- LLM ---------------------------------------------------------------
    try:
        llm = create_provider(cfg)
    except (NotImplementedError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"LLM error: {exc}") from exc

    # -- Personality -------------------------------------------------------
    try:
        personality = get_personality(body.personality)
    except ValueError:
        personality = DEFAULT_PERSONALITY

    # -- Memory ------------------------------------------------------------
    memory = MemoryManager(memory_dir=cfg.memory_dir, settings=cfg)
    try:
        await memory.load(selected.name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Memory init error: {exc}") from exc

    # -- Campaign index / enrichment (best-effort) -------------------------
    async def _summarise(prompt: str) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: llm.complete([{"role": "user", "content": prompt}]),
        )

    try:
        await enrich_campaign(
            parsed=parsed,
            embed_fn=memory.embed,
            summarise_fn=_summarise,
            memory_dir=cfg.memory_dir,
            campaign_name=selected.name,
        )
    except Exception as exc:
        log.warning("enrich_campaign skipped: %s", exc)

    # -- DungeonMaster -----------------------------------------------------
    dm = DungeonMaster(
        llm=llm,
        campaign=parsed,
        rules=rules,
        memory=memory,
        settings=cfg,
        personality=personality,
    )

    session_id = str(uuid.uuid4())
    _sessions[session_id] = SessionState(
        dm=dm,
        memory=memory,
        campaign=parsed,
        rules=rules,
    )
    log.info("Session created: id=%s campaign='%s' personality='%s'",
             session_id, selected.name, personality.name)

    response = {
        "session_id": session_id,
        "campaign": selected.name,
        "personality": personality.name,
        "personality_slug": personality.slug,
        "memory_health": _memory_health_payload(memory, consume=False),
    }
    ui_state = _session_ui_state(dm)
    if ui_state is not None:
        response.update(ui_state)
    return response


# ---------------------------------------------------------------------------
# Routes — commands (non-streaming)
# ---------------------------------------------------------------------------


@app.post("/session/{session_id}/command")
async def handle_command(session_id: str, body: CommandRequest) -> dict:
    """Execute a non-streaming player command and return structured JSON."""
    session = _sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    cmd = body.command

    if cmd == "status":
        party_payload = _party_sheet_payload(session.dm, fallback_campaign=session.campaign)
        primary_data = (
            party_payload[0]
            if party_payload
            else _character_to_dict(session.campaign.character, None)
        )
        return {
            "command": "status",
            "data": primary_data,
            "party": party_payload,
        }

    if cmd in ("hp", "slot", "condition", "rest", "loot"):
        handlers = {
            "hp": (session.dm.update_hp, body.hp),
            "slot": (session.dm.update_spell_slot, body.slot),
            "condition": (session.dm.update_condition, body.condition),
            "rest": (session.dm.take_rest, body.rest),
            "loot": (session.dm.update_loot, body.loot),
        }
        handler, raw_arg = handlers[cmd]
        value = raw_arg if raw_arg is not None else (body.arg or "")
        try:
            result = handler(value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        resp: dict = {"command": cmd, "data": result}
        ui_state = _session_ui_state(session.dm)
        if ui_state is not None:
            resp["ui_state"] = ui_state
        return resp

    if cmd == "journal":
        entities = await session.memory.get_entities()
        return {"command": "journal", "data": entities}

    if cmd == "graph":
        if not body.entity:
            raise HTTPException(status_code=400, detail="entity is required for /graph")
        results = await session.memory.search_entity(body.entity)
        return {"command": "graph", "entity": body.entity, "data": results}

    if cmd == "roll":
        if not body.expr:
            raise HTTPException(status_code=400, detail="expr is required for /roll")
        from src.dice.roller import parse_player_expression, roll  # noqa: PLC0415
        req = parse_player_expression(body.expr, label="player roll")
        if req is None:
            raise HTTPException(status_code=400, detail=f"Unknown dice expression: {body.expr}")
        result = roll(req)
        return {"command": "roll", "data": _roll_to_dict(result)}

    if cmd == "rules":
        if not body.topic:
            raise HTTPException(status_code=400, detail="topic is required for /rules")
        from src.rules.reference import search_rules  # noqa: PLC0415
        text = search_rules(session.rules, body.topic)
        return {"command": "rules", "topic": body.topic, "data": text}

    if cmd == "reset":
        session.memory.reset_session()
        return {"command": "reset"}

    if cmd == "fullreset":
        reset_fn = getattr(session.dm, "full_reset", None)
        if callable(reset_fn) and inspect.iscoroutinefunction(reset_fn):
            await reset_fn()
        else:
            await session.memory.full_reset()
        session.started = False
        resp_full: dict = {"command": "fullreset"}
        ui_state = _session_ui_state(session.dm)
        if ui_state is not None:
            resp_full["ui_state"] = ui_state
        return resp_full

    if cmd == "save":
        return {"command": "save"}

    if cmd == "undo":
        undone = await session.dm.undo_last_turn()
        if undone is None:
            return {
                "command": "undo",
                "data": {
                    "undone": False,
                    "message": "Nothing to undo — no prior turn to revert.",
                },
            }
        note = (
            " (pending memory ingestion cancelled)"
            if undone.get("ingestion_cancelled")
            else ""
        )
        return {
            "command": "undo",
            "data": {
                "undone": True,
                "player_input": undone["player_input"],
                "speaker": undone.get("speaker"),
                "ingestion_cancelled": bool(undone.get("ingestion_cancelled")),
                "message": f"Undid the last turn{note}.",
            },
        }

    if cmd == "retry":
        retried = await session.dm.retry_last_turn()
        if retried is None:
            return {
                "command": "retry",
                "data": {
                    "retried": False,
                    "message": "Nothing to retry — no prior turn to regenerate.",
                },
            }
        rolls = getattr(session.dm, "last_roll_results", [])
        return {
            "command": "retry",
            "data": {
                "retried": True,
                "player_input": retried["player_input"],
                "speaker": retried.get("speaker"),
                "response": retried["response"],
                "ingestion_cancelled": bool(retried.get("ingestion_cancelled")),
                "rolls": [
                    _roll_to_dict(r) for r in (rolls if isinstance(rolls, list) else [])
                ],
            },
        }

    if cmd == "personality":
        if not body.personality:
            raise HTTPException(status_code=400, detail="personality is required")
        try:
            new_p = get_personality(body.personality)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        session.dm.set_personality(new_p)
        return {
            "command": "personality",
            "data": {"name": new_p.name, "slug": new_p.slug, "description": new_p.description},
        }

    if cmd == "scene":
        try:
            info = (
                session.dm.advance_scene(body.scene)
                if body.scene
                else session.dm.get_scene_info()
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"command": "scene", "data": info}

    if cmd == "combat":
        try:
            result = session.dm.set_combat_mode(body.combat)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        resp_combat: dict = {"command": "combat", "data": result}
        ui_state = _session_ui_state(session.dm)
        if ui_state is not None:
            resp_combat["ui_state"] = ui_state
        return resp_combat

    if cmd == "party":
        characters = session.campaign.characters
        if body.party:
            target = body.party.strip()
            idx: Optional[int] = None
            if target.isdigit():
                candidate = int(target) - 1
                if 0 <= candidate < len(characters):
                    idx = candidate
            else:
                member = _match_party_member(characters, target)
                if member is not None:
                    idx = characters.index(member)
            if idx is None:
                raise HTTPException(status_code=400, detail=f"No party member matches '{body.party}'")
            session.dm.set_active_character(idx)
        resp_party: dict = {
            "command": "party",
            "data": {
                "active_character": session.dm.active_character.name,
                "active_index": session.dm.active_character_index,
                "party": [c.name for c in characters],
            },
        }
        ui_state = _session_ui_state(session.dm)
        if ui_state is not None:
            resp_party["ui_state"] = ui_state
        return resp_party

    raise HTTPException(status_code=400, detail=f"Unknown command: {cmd}")


# ---------------------------------------------------------------------------
# WebSocket — streaming chat
# ---------------------------------------------------------------------------


@app.websocket("/session/{session_id}/chat")
async def ws_chat(websocket: WebSocket, session_id: str) -> None:
    """
    WebSocket endpoint for the streaming chat loop.

    On first connect, sends the opening narration as
    ``{"type": "opening", "content": "..."}``.

    Subsequently handles ``{"type": "message"}`` turns and
    ``{"type": "interrupt"}`` signals.
    """
    await websocket.accept()

    session = _sessions.get(session_id)
    if session is None:
        await websocket.send_json({"type": "error", "message": "Session not found"})
        await websocket.close()
        return

    # ---- Single receiver task → feeds a queue ----------------------------
    # FastAPI/Starlette only allows one active receive at a time, so we
    # funnel all incoming messages through one background task and a queue.
    msg_queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def _receiver() -> None:
        try:
            while True:
                data = await websocket.receive_json()
                await msg_queue.put(data)
        except WebSocketDisconnect:
            await msg_queue.put(None)
        except Exception as exc:
            log.warning("WebSocket receive error: %s", exc)
            await msg_queue.put(None)

    recv_task = asyncio.create_task(_receiver())

    try:
        # -- Opening narration or resume recap (sent only once) -----------
        if not session.started:
            resuming = getattr(session.dm, "has_saved_session", False) is True
            try:
                opening = await session.dm.start_campaign()
                session.started = True
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": f"Start error: {exc}"})
                return

            for result in session.dm.last_roll_results:
                await websocket.send_json({"type": "roll", "result": _roll_to_dict(result)})
            await websocket.send_json(
                {"type": "opening", "content": opening, "resumed": resuming}
            )
        else:
            await websocket.send_json({"type": "reconnected"})

        last_degraded = await _send_memory_health(websocket, session.memory, last_degraded=False)
        await _send_ui_state(websocket, session.dm)

        # -- Main message loop ---------------------------------------------
        while True:
            msg = await msg_queue.get()
            if msg is None:
                break  # client disconnected

            msg_type = msg.get("type")

            if msg_type == "message":
                player_input = msg.get("content", "").strip()
                if not player_input:
                    continue

                speaker: str | None = None
                raw_chars = getattr(session.campaign, "characters", None)
                if isinstance(raw_chars, list) and len(raw_chars) > 1:
                    speaker_char, action = parse_speaker(player_input, raw_chars)
                    if speaker_char is not None:
                        session.dm.set_active_character(raw_chars.index(speaker_char))
                        speaker = speaker_char.name
                        player_input = action
                        await _send_ui_state(websocket, session.dm)
                    elif isinstance(msg.get("speaker"), str) and msg["speaker"].strip():
                        matched = _match_party_member(raw_chars, msg["speaker"])
                        if matched is not None:
                            session.dm.set_active_character(raw_chars.index(matched))
                            speaker = matched.name
                            await _send_ui_state(websocket, session.dm)
                        else:
                            speaker = session.dm.active_character.name
                    else:
                        speaker = session.dm.active_character.name

                manual_rolls_prefix = _format_manual_rolls_context(msg.get("manual_rolls"))
                turn_input = (
                    f"{manual_rolls_prefix}\n{player_input}"
                    if manual_rolls_prefix
                    else player_input
                )
                last_degraded = await _stream_response(
                    websocket,
                    session,
                    turn_input,
                    msg_queue,
                    last_degraded,
                    speaker=speaker,
                )
            elif msg_type == "retry":
                undone = await session.dm.undo_last_turn()
                if undone is None:
                    await websocket.send_json(
                        {
                            "type": "retry_result",
                            "retried": False,
                            "message": "Nothing to retry — no prior turn to regenerate.",
                        }
                    )
                    await websocket.send_json({"type": "done"})
                else:
                    await websocket.send_json(
                        {
                            "type": "retry_started",
                            "player_input": undone["player_input"],
                            "speaker": undone.get("speaker"),
                            "ingestion_cancelled": bool(undone.get("ingestion_cancelled")),
                        }
                    )
                    last_degraded = await _stream_response(
                        websocket,
                        session,
                        undone["player_input"],
                        msg_queue,
                        last_degraded,
                        speaker=undone.get("speaker"),
                    )

    finally:
        recv_task.cancel()
        # Phase H/I: generate MemoRAG clues and rebuild RAPTOR tree on disconnect.
        try:
            await session.dm.end_session()
        except Exception as exc:  # noqa: BLE001
            log.warning("Session-end memory update failed: %s", exc)


async def _stream_with_interrupt(
    websocket: WebSocket,
    stream_gen,
    msg_queue: asyncio.Queue[dict | None],
    cancel_event: threading.Event,
) -> bool:
    """Drain *stream_gen* to *websocket* while watching *msg_queue* for interrupts.

    Returns ``True`` if the client disconnected (``None`` received on queue).
    """
    disconnected = False

    async def _watch_interrupts() -> None:
        nonlocal disconnected
        while not cancel_event.is_set():
            try:
                msg = await asyncio.wait_for(msg_queue.get(), timeout=0.05)
            except asyncio.TimeoutError:
                continue
            if msg is None:
                disconnected = True
                cancel_event.set()
                return
            if msg.get("type") == "interrupt":
                cancel_event.set()
                return
            await msg_queue.put(msg)

    interrupt_task = asyncio.create_task(_watch_interrupts())
    try:
        async for chunk in stream_gen:
            if chunk == "\n\n*[interrupted]*":
                await websocket.send_json({"type": "interrupted"})
            else:
                await websocket.send_json({"type": "token", "content": chunk})
    finally:
        cancel_event.set()
        interrupt_task.cancel()
        try:
            await interrupt_task
        except asyncio.CancelledError:
            pass
    return disconnected


async def _stream_response(
    websocket: WebSocket,
    session: SessionState,
    player_input: str,
    msg_queue: asyncio.Queue[dict | None],
    last_degraded: bool = False,
    *,
    speaker: str | None = None,
) -> bool:
    """
    Stream a single DM response over the WebSocket using two-phase dice flow.

    Runs ``stream_first_pass()`` while watching for ``{"type": "interrupt"}``.
    If the DM requests dice rolls, sends ``{"type": "roll_request", ...}``,
    waits for ``{"type": "roll_response", ...}`` (or interrupt/disconnect),
    emits each resolved ``{"type": "roll", ...}`` card, and streams phase 2
    via ``stream_with_rolls()``.
    """
    emitted_interrupted = False
    disconnected = False

    try:
        cancel_event = threading.Event()
        disconnected = await _stream_with_interrupt(
            websocket,
            session.dm.stream_first_pass(
                player_input, cancel_event=cancel_event, speaker=speaker
            ),
            msg_queue,
            cancel_event,
        )
        if getattr(session.dm, "last_stream_interrupted", False):
            emitted_interrupted = True
            await websocket.send_json({"type": "interrupted"})
            return last_degraded

        if disconnected:
            return last_degraded

        pending_rolls = list(getattr(session.dm, "pending_roll_requests", []) or [])
        if pending_rolls:
            await websocket.send_json(
                {
                    "type": "roll_request",
                    "rolls": [
                        _roll_request_to_dict(i, req)
                        for i, req in enumerate(pending_rolls)
                    ],
                }
            )
            roll_results: list[RollResult] | None = None
            while True:
                msg = await msg_queue.get()
                if msg is None:
                    disconnected = True
                    await session.dm.cancel_pending_rolls()
                    return last_degraded
                mtype = msg.get("type")
                if mtype == "interrupt":
                    await session.dm.cancel_pending_rolls()
                    emitted_interrupted = True
                    await websocket.send_json({"type": "interrupted"})
                    return last_degraded
                if mtype == "roll_response":
                    try:
                        roll_results = _resolve_web_roll_response(
                            pending_rolls, msg.get("rolls", [])
                        )
                    except ValueError as exc:
                        await websocket.send_json({"type": "error", "message": str(exc)})
                        continue
                    break

            for result in roll_results:
                await websocket.send_json({"type": "roll", "result": _roll_to_dict(result)})

            cancel_event2 = threading.Event()
            disconnected = await _stream_with_interrupt(
                websocket,
                session.dm.stream_with_rolls(
                    player_input,
                    roll_results,
                    cancel_event=cancel_event2,
                    speaker=speaker,
                ),
                msg_queue,
                cancel_event2,
            )
            if getattr(session.dm, "last_stream_interrupted", False):
                emitted_interrupted = True
                await websocket.send_json({"type": "interrupted"})
    except Exception as exc:
        log.error("stream_response error: %s", exc)
        if not disconnected:
            await websocket.send_json({"type": "error", "message": "Stream error occurred"})
    finally:
        if not disconnected:
            if not emitted_interrupted:
                last_roll_results = getattr(session.dm, "last_roll_results", None)
                # Phase-2 rolls were already emitted immediately before streaming outcomes.
                if not pending_rolls_emitted_check(locals()):
                    if isinstance(last_roll_results, list):
                        for result in last_roll_results:
                            await websocket.send_json(
                                {"type": "roll", "result": _roll_to_dict(result)}
                            )
            last_degraded = await _send_memory_health(
                websocket, session.memory, last_degraded
            )
            await _send_ui_state(websocket, session.dm)
            await websocket.send_json({"type": "done"})
    return last_degraded


def pending_rolls_emitted_check(frame_locals: dict) -> bool:
    """Return True if roll cards were already sent during two-phase resolution."""
    return bool(frame_locals.get("roll_results"))


def _format_manual_rolls_context(manual_rolls) -> str:
    """Format optional player-submitted manual dice rolls for DM turn context."""
    if not isinstance(manual_rolls, list) or not manual_rolls:
        return ""
    lines: list[str] = []
    for entry in manual_rolls:
        if not isinstance(entry, dict):
            continue
        total = entry.get("total")
        if total is None or isinstance(total, bool):
            continue
        label = str(entry.get("label") or "roll").strip()
        die = entry.get("die")
        rolls = entry.get("rolls")
        die_tag = f"d{die}" if die else "roll"
        detail = (
            f" [{', '.join(str(r) for r in rolls)}]"
            if isinstance(rolls, list) and rolls
            else ""
        )
        lines.append(f"[Player roll — {label} ({die_tag}){detail}: total {total}]")
    return "\n".join(lines)


def _party_sheet_payload(dm, *, fallback_campaign=None) -> list[dict]:
    """Serialise live character sheets for every character in the party."""
    campaign = getattr(dm, "campaign", None) or fallback_campaign
    raw_chars = getattr(campaign, "characters", None)
    if not isinstance(raw_chars, list):
        return []
    party_states: dict[str, CharacterLiveState] = {}
    get_party = getattr(dm, "party_live_states", None)
    if callable(get_party):
        raw_states = get_party()
        if isinstance(raw_states, dict):
            party_states = {
                k: v for k, v in raw_states.items() if isinstance(v, CharacterLiveState)
            }
    result: list[dict] = []
    for char in raw_chars:
        name = getattr(char, "name", None)
        scores = getattr(char, "ability_scores", None)
        if not isinstance(name, str) or scores is None:
            continue
        if not isinstance(getattr(scores, "strength", None), int):
            continue
        result.append(_character_to_dict(char, party_states.get(name)))
    return result


def _session_ui_state(dm) -> dict | None:
    """Return narrative mode, active character, and live party sheets."""
    state = getattr(dm, "narrative_state", None)
    if not isinstance(state, NarrativeState):
        return None
    active_char = getattr(dm, "active_character", None)
    active_name = (
        active_char.name
        if active_char is not None and isinstance(getattr(active_char, "name", None), str)
        else ""
    )
    active_idx_raw = getattr(dm, "active_character_index", 0)
    active_idx = (
        active_idx_raw
        if isinstance(active_idx_raw, int) and not isinstance(active_idx_raw, bool)
        else 0
    )
    campaign = getattr(dm, "campaign", None)
    raw_chars = getattr(campaign, "characters", None)
    party = (
        [c.name for c in raw_chars if isinstance(getattr(c, "name", None), str)]
        if isinstance(raw_chars, list)
        else []
    )
    payload: dict = {
        "narrative_state": state.value,
        "in_combat": state == NarrativeState.COMBAT,
        "active_character": active_name,
        "active_character_index": active_idx,
        "party": party,
    }
    party_details = _party_sheet_payload(dm)
    if party_details:
        payload["party_details"] = party_details
    return payload


async def _send_ui_state(websocket: WebSocket, dm) -> None:
    """Emit a ``state`` WebSocket event with the active mode and character."""
    payload = _session_ui_state(dm)
    if payload is not None:
        await websocket.send_json({"type": "state", **payload})


def _memory_health_payload(memory, *, consume: bool = False) -> dict:
    """Build a safe JSON-serialisable memory health payload."""
    degraded_raw = getattr(memory, "is_degraded", False)
    degraded = degraded_raw if isinstance(degraded_raw, bool) else False
    warnings: list[str] = []
    if consume:
        consume_fn = getattr(memory, "consume_health_warnings", None)
        if callable(consume_fn):
            raw = consume_fn()
            if isinstance(raw, list):
                warnings = [str(w) for w in raw]
    else:
        issues_raw = getattr(memory, "health_issues", None)
        if isinstance(issues_raw, dict):
            warnings = [str(v) for v in issues_raw.values()]
    return {"degraded": degraded, "warnings": warnings}


async def _send_memory_health(
    websocket: WebSocket, memory, last_degraded: bool
) -> bool:
    """Send a ``memory_status`` WebSocket message when warnings or status change."""
    payload = _memory_health_payload(memory, consume=True)
    if payload["warnings"] or payload["degraded"] != last_degraded:
        await websocket.send_json({"type": "memory_status", **payload})
    return payload["degraded"]


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _roll_request_to_dict(index: int, req: RollRequest) -> dict:
    expr = f"{req.count}d{req.die.value}"
    if req.modifier > 0:
        expr += f"+{req.modifier}"
    elif req.modifier < 0:
        expr += str(req.modifier)
    if req.advantage:
        expr += " (advantage)"
    elif req.disadvantage:
        expr += " (disadvantage)"
    return {
        "index": index,
        "label": req.label,
        "die": req.die.value,
        "count": req.count,
        "modifier": req.modifier,
        "advantage": bool(req.advantage),
        "disadvantage": bool(req.disadvantage),
        "expression": expr,
    }


def _resolve_web_roll_response(
    requests: list[RollRequest],
    submitted: list[dict] | None,
) -> list[RollResult]:
    """Validate and resolve a WebSocket ``roll_response`` payload."""
    entries = submitted if isinstance(submitted, list) else []
    results: list[RollResult] = []
    for i, req in enumerate(requests):
        entry = entries[i] if i < len(entries) and isinstance(entries[i], dict) else {}
        mode = str(entry.get("mode", "digital")).strip().lower()
        raw_total = entry.get("total")
        if mode == "digital" or raw_total is None or str(raw_total).strip() == "":
            results.append(roll_dice(req))
            continue
        if isinstance(raw_total, bool):
            raise ValueError(f"Invalid roll total for '{req.label}': must be an integer.")
        try:
            total = int(str(raw_total).strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid roll total for '{req.label}': '{raw_total}' is not an integer."
            ) from exc
        results.append(
            RollResult(
                die=req.die,
                rolls=[],
                modifier=req.modifier,
                total=total,
                label=req.label,
                advantage=req.advantage,
                disadvantage=req.disadvantage,
            )
        )
    return results


def _roll_to_dict(result) -> dict:
    return {
        "label": result.label,
        "die": result.die.value,
        "rolls": result.rolls,
        "modifier": result.modifier,
        "total": result.total,
        "advantage": bool(result.advantage),
        "disadvantage": bool(result.disadvantage),
        "kept": result.kept_roll,
        "critical_success": bool(result.is_critical_success),
        "critical_failure": bool(result.is_critical_failure),
    }


def _character_to_dict(
    char, live_state: CharacterLiveState | None = None
) -> dict:
    scores = char.ability_scores
    data: dict = {
        "name": char.name,
        "race": char.race,
        "character_class": char.character_class,
        "subclass": char.subclass,
        "level": char.level,
        "hit_points": char.hit_points,
        "armor_class": char.armor_class,
        "speed": char.speed,
        "proficiency_bonus": char.proficiency_bonus,
        "passive_perception": char.passive_perception,
        "ability_scores": {
            "strength": scores.strength,
            "dexterity": scores.dexterity,
            "constitution": scores.constitution,
            "intelligence": scores.intelligence,
            "wisdom": scores.wisdom,
            "charisma": scores.charisma,
        },
        "equipment": char.equipment[:10],
    }
    if live_state is not None:
        equipment = effective_inventory(char, live_state)
        data.update({
            "hit_points": live_state.current_hp,
            "max_hit_points": live_state.max_hp,
            "temp_hp": live_state.temp_hp,
            "spell_slots": dict(live_state.spell_slots),
            "max_spell_slots": dict(live_state.max_spell_slots),
            "conditions": list(live_state.conditions),
            "gold": live_state.gold,
            "inventory": [e.get("item") or e.get("name") or "" for e in equipment],
            "notes": list(live_state.notes),
            "equipment": equipment,
        })
    return data


def _party_to_dict(
    characters,
    live_states: dict[str, CharacterLiveState] | None = None,
) -> list[dict]:
    """Serialise every party member for the ``/status`` response."""
    states = live_states or {}
    return [
        _character_to_dict(char, states.get(getattr(char, "name", "")))
        for char in characters
    ]
