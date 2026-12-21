"""
Text-based CLI for Personal Dungeon Master (Phase 8).

Handles all terminal I/O: welcome banner, campaign display, DM narration
rendering, dice panels, special commands, and graceful exit.

Special commands
----------------
/help           List available commands
/quit, /exit    Save and exit gracefully
/journal        Render a human-readable view of the knowledge graph
/status         Display current character stats and inventory
/party          List party members or switch the active one (/party <name>)
/save           Explicitly trigger a session save
/reset          Wipe the short-term session window (graph preserved)
/fullreset      Wipe session window AND knowledge graph
/roll <expr>    Roll dice (e.g. /roll d20+3, /roll 2d6)
/graph <entity> Look up a named entity in the knowledge graph
"""

from __future__ import annotations

import inspect
import re
import sys
import threading
from typing import Optional

from rich import box
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from src.campaign.parser import Character, ParsedCampaign
from src.dice.die import RollRequest, RollResult
from src.dice.roller import parse_player_expression, roll
from src.dm.dungeon_master import DungeonMaster
from src.dm.memory.character_state import (
    CharacterLiveState,
    effective_inventory,
    format_slot_summary,
)
from src.dm.memory.manager import MemoryManager
from src.dm.personality import PERSONALITIES, get_personality
from src.rules.loader import RulesReference
from src.rules.reference import NarrativeState, search_rules

console = Console()

_BANNER = r"""
 ____                                     _   ____  __  __
|  _ \ ___ _ __ ___  ___  _ __   __ _  | | |  _ \|  \/  |
| |_) / _ \ '__/ __|/ _ \| '_ \ / _` | | | | | | | |\/| |
|  __/  __/ |  \__ \ (_) | | | | (_| | | | | |_| | |  | |
|_|   \___|_|  |___/\___/|_| |_|\__,_| |_| |____/|_|  |_|
"""

_COMMANDS: dict[str, str] = {
    "/help": "List available commands",
    "/quit | /exit": "Save and exit gracefully",
    "/journal": "Show knowledge graph entities and relationships",
    "/status": "Show character stats, live HP/slots/conditions, and inventory",
    "/hp <+N|-N|N|temp N>": "Adjust active character HP or temporary HP",
    "/slot <lvl> [use|restore|+N|-N]": "Spend or restore a spell slot",
    "/condition <add|remove> <name>": "Add or remove an active condition",
    "/rest <short|long> [hp]": "Take a short or long rest",
    "/loot <add|remove> <item|N gp>": "Add or remove gold or inventory items",
    "/party": "List party members or switch active  e.g. /party Aldric  /party 2",
    "/scene [next|<n>]": "Show current scene or advance to the next/numbered scene",
    "/combat [start|end|toggle]": "Enter, exit, or toggle combat mode",
    "/save": "Explicitly save the session state",
    "/retry": "Regenerate the last DM response for the same player input",
    "/undo": "Remove the last player+DM exchange from the session window",
    "/reset": "Wipe the session window (graph preserved)",
    "/fullreset": "Wipe session window AND knowledge graph (restart campaign)",
    "/roll <expr>": "Roll dice  e.g. /roll d20+3  /roll 2d6",
    "/graph <entity>": "Look up an entity in the knowledge graph",
    "/rules <topic>": "Look up a rules topic  e.g. /rules grapple  /rules concentration",
    "/personality": "View or switch the active DM personality",
}


# ---------------------------------------------------------------------------
# Banner & startup
# ---------------------------------------------------------------------------


def print_banner() -> None:
    """Print the styled welcome banner."""
    console.print(Text(_BANNER, style="bold dark_orange"), justify="center")
    console.print(
        Rule(style="dim orange3"),
    )


def print_campaign_header(campaign: ParsedCampaign) -> None:
    """Print campaign name and summary before the adventure starts."""
    console.print()
    panel = Panel(
        Markdown(campaign.summary),
        title="[bold gold1]Campaign[/bold gold1]",
        border_style="gold1",
        padding=(1, 2),
    )
    console.print(panel)
    console.print()


# ---------------------------------------------------------------------------
# DM narration rendering
# ---------------------------------------------------------------------------


def print_dm_response(text: str, *, title: str = "Dungeon Master") -> None:
    """Render the DM's narration as a rich Markdown panel."""
    console.print()
    console.print(
        Panel(
            Markdown(text),
            title=f"[bold green]{title}[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )


# ---------------------------------------------------------------------------
# Streaming helpers (Phase 10 + Ticket #6 two-phase streaming)
# ---------------------------------------------------------------------------


def _stdin_is_tty() -> bool:
    """Return True when stdin is an interactive terminal."""
    return sys.stdin is not None and hasattr(sys.stdin, "isatty") and sys.stdin.isatty()


class _InterruptWatcher:
    """Context manager that watches for a single keypress without stealing input."""

    def __init__(self, cancel_event: threading.Event | None = None) -> None:
        self.cancel_event = cancel_event if cancel_event is not None else threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> threading.Event:
        if not _stdin_is_tty():
            return self.cancel_event

        def _listen() -> None:
            try:
                if sys.platform == "win32":
                    import msvcrt  # noqa: PLC0415

                    while not self._stop_event.is_set() and not self.cancel_event.is_set():
                        if msvcrt.kbhit():
                            msvcrt.getwch()
                            self.cancel_event.set()
                            return
                        self._stop_event.wait(0.025)
                else:
                    import select  # noqa: PLC0415
                    import termios  # noqa: PLC0415
                    import tty  # noqa: PLC0415

                    fd = sys.stdin.fileno()
                    old_settings = termios.tcgetattr(fd)
                    try:
                        tty.setraw(fd)
                        while not self._stop_event.is_set() and not self.cancel_event.is_set():
                            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                            if ready:
                                sys.stdin.read(1)
                                self.cancel_event.set()
                                return
                    finally:
                        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:  # noqa: BLE001
                pass

        self._thread = threading.Thread(target=_listen, daemon=True)
        self._thread.start()
        return self.cancel_event

    def __exit__(self, *_exc) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)


async def _stream_live_panel(
    stream_factory,
    dm: DungeonMaster,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[str, bool]:
    """Render an async text stream into a live Rich Markdown panel."""
    if _stdin_is_tty():
        console.print()
        console.print("[dim]   (Press any key to interrupt the DM…)[/dim]")
    console.print()

    accumulated = ""

    with _InterruptWatcher(cancel_event) as ev:
        with Live(
            Text(""),
            console=console,
            refresh_per_second=12,
            vertical_overflow="visible",
        ) as live:
            async for chunk in stream_factory(ev):
                accumulated += chunk
                live.update(
                    Panel(
                        Markdown(accumulated),
                        title="[bold green]Dungeon Master[/bold green]",
                        border_style="green",
                        padding=(1, 2),
                    )
                )

            interrupted = bool(getattr(dm, "last_stream_interrupted", False))
            if interrupted:
                display_text = (
                    f"{accumulated}\n\n*[interrupted]*" if accumulated else "*[interrupted]*"
                )
                live.update(
                    Panel(
                        Markdown(display_text),
                        title="[bold yellow]Dungeon Master — interrupted[/bold yellow]",
                        border_style="yellow",
                        padding=(1, 2),
                    )
                )

    return accumulated, interrupted


# ---------------------------------------------------------------------------
# Two-phase roll prompting (ACTION plan)
# ---------------------------------------------------------------------------


def prompt_player_rolls(roll_requests: list[RollRequest]) -> list[RollResult]:
    """
    Prompt the player to execute each requested dice roll in turn.

    For each :class:`~src.dice.die.RollRequest`:

    - Blank input → auto-roll via :func:`~src.dice.roller.roll`.
    - Integer input → use the provided total (physical dice support); an empty
      ``rolls`` list is stored since individual die values are not known.
    - Non-integer, non-blank input → re-prompt once, then auto-roll.

    The result of each roll is rendered immediately via
    :func:`print_roll_results`.

    Parameters
    ----------
    roll_requests:
        Roll requests in tag-appearance order, from :func:`~src.dice.roller.parse_roll_tags`.

    Returns
    -------
    list[RollResult]
        One result per request, in the same order.
    """
    results: list[RollResult] = []

    for req in roll_requests:
        die_str = f"{req.count}d{req.die.value}"
        if req.modifier > 0:
            die_str += f"+{req.modifier}"
        elif req.modifier < 0:
            die_str += str(req.modifier)
        if req.advantage:
            die_str += " (advantage)"
        elif req.disadvantage:
            die_str += " (disadvantage)"

        console.print()
        console.print(
            Panel(
                f"[bold yellow]🎲  Roll for {req.label.title()} — {die_str}[/bold yellow]\n"
                f"[dim]   Press Enter to roll digitally, or type your total:[/dim]",
                border_style="yellow",
                padding=(0, 2),
                expand=False,
            )
        )

        result: RollResult | None = None
        for attempt in range(2):
            raw = Prompt.ask("   [bold cyan]Your roll[/bold cyan]", default="").strip()
            if raw == "":
                result = roll(req)
                break
            try:
                total = int(raw)
                result = RollResult(
                    die=req.die,
                    rolls=[],
                    modifier=req.modifier,
                    total=total,
                    label=req.label,
                )
                break
            except ValueError:
                if attempt == 0:
                    console.print(
                        "[red]Invalid input — please enter a number or "
                        "press Enter to auto-roll.[/red]"
                    )
                else:
                    console.print("[dim]Auto-rolling…[/dim]")
                    result = roll(req)

        print_roll_results([result])
        results.append(result)

    return results


async def _stream_dm_response_two_phase(
    dm: DungeonMaster,
    player_input: str,
    speaker: str | None = None,
    *,
    first_pass_cancel: threading.Event | None = None,
    second_pass_cancel: threading.Event | None = None,
) -> bool:
    """Stream a turn live with unified two-phase dice rolling and interruption.

    Returns ``True`` if either streaming pass was interrupted.
    """
    _, interrupted = await _stream_live_panel(
        lambda ev: dm.stream_first_pass(
            player_input, cancel_event=ev, speaker=speaker
        ),
        dm,
        cancel_event=first_pass_cancel,
    )
    if interrupted or not dm.pending_roll_requests:
        return interrupted

    roll_results = prompt_player_rolls(dm.pending_roll_requests)

    _, second_interrupted = await _stream_live_panel(
        lambda ev: dm.stream_with_rolls(
            player_input, roll_results, cancel_event=ev, speaker=speaker
        ),
        dm,
        cancel_event=second_pass_cancel,
    )
    return second_interrupted


# ---------------------------------------------------------------------------
# Dice panels
# ---------------------------------------------------------------------------


def print_roll_results(results: list[RollResult]) -> None:
    """
    Render a styled dice panel for every roll result.

    Shown between the player's input and the DM's narration.
    """
    if not results:
        return

    console.print()
    for result in results:
        die_badge = f"[bold white on dark_red] d{result.die.value} [/bold white on dark_red]"
        mod_str = ""
        if result.modifier > 0:
            mod_str = f"  +{result.modifier}"
        elif result.modifier < 0:
            mod_str = f"  {result.modifier}"

        if not result.rolls:
            rolls_part = "[dim]Physical roll[/dim]"
        elif result.advantage or result.disadvantage:
            mode_label = "Advantage" if result.advantage else "Disadvantage"
            rolls_str = ", ".join(str(r) for r in result.rolls)
            kept_val = result.kept_roll
            rolls_part = (
                f"[dim]{mode_label}:[/dim] [cyan]{rolls_str}[/cyan] "
                f"[dim](kept {kept_val})[/dim]{mod_str}"
            )
        else:
            rolls_str = ", ".join(str(r) for r in result.rolls)
            rolls_part = f"[dim]Rolls:[/dim] [cyan]{rolls_str}[/cyan]{mod_str}"

        border_style = "yellow"
        crit_part = ""
        if result.is_critical_success:
            border_style = "bold bright_green"
            crit_part = "  [bold bright_green]★ NAT 20 — CRITICAL![/bold bright_green]"
        elif result.is_critical_failure:
            border_style = "bold red"
            crit_part = "  [bold red]💀 NAT 1 — FUMBLE![/bold red]"

        body = (
            f"{die_badge}  "
            f"{rolls_part}  "
            f"[dim]Total:[/dim] [bold white]{result.total}[/bold white]{crit_part}"
        )
        console.print(
            Panel(
                body,
                title=f"[bold yellow]🎲 {result.label.title()}[/bold yellow]",
                border_style=border_style,
                padding=(0, 1),
                expand=False,
            )
        )


# ---------------------------------------------------------------------------
# Special commands
# ---------------------------------------------------------------------------


def _cmd_help() -> None:
    table = Table(
        title="Available Commands",
        box=box.ROUNDED,
        border_style="dim",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Command", style="bold cyan", no_wrap=True)
    table.add_column("Description", style="white")
    for cmd, desc in _COMMANDS.items():
        table.add_row(cmd, desc)
    console.print()
    console.print(table)
    console.print()


def _render_character_status(
    character: Character,
    *,
    active: bool = False,
    live_state: Optional[CharacterLiveState] = None,
) -> None:
    # Ability scores table
    scores = character.ability_scores
    score_table = Table(box=box.MINIMAL_DOUBLE_HEAD, show_header=True, header_style="bold")
    for attr in ("STR", "DEX", "CON", "INT", "WIS", "CHA"):
        score_table.add_column(attr, justify="center", style="cyan", width=6)
    score_table.add_row(
        str(scores.strength),
        str(scores.dexterity),
        str(scores.constitution),
        str(scores.intelligence),
        str(scores.wisdom),
        str(scores.charisma),
    )

    if live_state is not None:
        temp_part = f" (+{live_state.temp_hp} temp)" if live_state.temp_hp > 0 else ""
        hp_text = f"{live_state.current_hp}/{live_state.max_hp}{temp_part}"
        equipment_entries = effective_inventory(character, live_state)
    else:
        hp_text = str(character.hit_points)
        equipment_entries = character.equipment

    # Main stats
    stats_lines = [
        f"[bold]{character.name}[/bold]  "
        f"[dim]{character.race} {character.character_class}"
        + (f" ({character.subclass})" if character.subclass else "")
        + f" — Level {character.level}[/dim]",
        "",
        f"[green]HP[/green] {hp_text}  "
        f"[blue]AC[/blue] {character.armor_class}  "
        f"[yellow]Speed[/yellow] {character.speed} ft  "
        f"[magenta]Proficiency[/magenta] +{character.proficiency_bonus}  "
        f"[dim]Passive Perception[/dim] {character.passive_perception}",
    ]
    if live_state is not None and (live_state.max_spell_slots or live_state.spell_slots):
        slots_str = format_slot_summary(
            live_state.spell_slots, live_state.max_spell_slots, colon=False
        )
        stats_lines.append(f"[cyan]Spell Slots[/cyan] {slots_str}")
    elif character.spell_slots:
        slots_str = ", ".join(f"{k} {v}" for k, v in character.spell_slots.items())
        stats_lines.append(f"[cyan]Spell Slots[/cyan] {slots_str}")
    if live_state is not None:
        cond_str = ", ".join(live_state.conditions) if live_state.conditions else "None"
        stats_lines.append(f"[red]Conditions[/red] {cond_str}  [gold1]Gold[/gold1] {live_state.gold} gp")
        if live_state.notes:
            stats_lines.append(f"[dim]Notes:[/dim] {' | '.join(live_state.notes)}")
    stats_text = "\n".join(stats_lines)

    equipment_lines = []
    for item in equipment_entries:
        name = item.get("item") or item.get("name") or next(iter(item.values()), "?")
        equipment_lines.append(f"• {name}")
    equip_text = "\n".join(equipment_lines) if equipment_lines else "[dim]None[/dim]"

    title = "[bold cyan]Character Status[/bold cyan]"
    if active:
        title += " [bold green](active)[/bold green]"

    console.print()
    console.print(
        Panel(
            stats_text,
            title=title,
            border_style="green" if active else "cyan",
            padding=(1, 2),
        )
    )
    console.print(score_table)
    console.print()
    console.print(
        Panel(
            equip_text,
            title="[bold cyan]Equipment[/bold cyan]",
            border_style="cyan",
            expand=False,
            padding=(0, 2),
        )
    )
    console.print()


def _cmd_status(
    characters: list[Character],
    active_index: int = 0,
    live_states: Optional[dict[str, CharacterLiveState]] = None,
) -> None:
    party = characters if isinstance(characters, list) else [characters]
    states = live_states or {}
    multi = len(party) > 1
    for i, character in enumerate(party):
        _render_character_status(
            character,
            active=multi and i == active_index,
            live_state=states.get(character.name),
        )


def _run_state_cmd(action_fn, arg: str) -> None:
    try:
        result = action_fn(arg)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return
    console.print(f"[green]{result['message']}[/green]")


def _cmd_hp(dm: DungeonMaster, arg: str = "") -> None:
    """Update the active character's HP or temporary HP."""
    _run_state_cmd(dm.update_hp, arg)


def _cmd_slot(dm: DungeonMaster, arg: str = "") -> None:
    """Spend or restore a spell slot for the active character."""
    _run_state_cmd(dm.update_spell_slot, arg)


def _cmd_condition(dm: DungeonMaster, arg: str = "") -> None:
    """Add or remove a condition on the active character."""
    _run_state_cmd(dm.update_condition, arg)


def _cmd_rest(dm: DungeonMaster, arg: str = "") -> None:
    """Take a short or long rest for the active character."""
    _run_state_cmd(dm.take_rest, arg)


def _cmd_loot(dm: DungeonMaster, arg: str = "") -> None:
    """Add or remove gold or inventory items for the active character."""
    _run_state_cmd(dm.update_loot, arg)


# Matches a leading ``Name: action`` speaker attribution.
_SPEAKER_RE = re.compile(r"^\s*(?P<name>[A-Za-z][\w' -]*?)\s*:\s*(?P<action>.+)$", re.DOTALL)


def _match_party_member(characters: list[Character], name: str) -> Character | None:
    """Resolve *name* to a party member (exact, first-name, or prefix match)."""
    name_l = name.strip().lower()
    if not name_l:
        return None
    for char in characters:
        if char.name.lower() == name_l:
            return char
    for char in characters:
        first = char.name.split()[0].lower() if char.name else ""
        if first == name_l or char.name.lower().startswith(name_l):
            return char
    return None


def parse_speaker(
    raw: str, characters: list[Character]
) -> tuple[Character | None, str]:
    """
    Detect an optional ``Name: action`` speaker prefix.

    Returns the matched party member and the remaining action text.  When no
    ``Name:`` prefix is present, or the name does not match a party member,
    returns ``(None, raw)`` so the caller falls back to the active character.
    """
    m = _SPEAKER_RE.match(raw)
    if not m:
        return None, raw
    member = _match_party_member(characters, m.group("name"))
    if member is None:
        return None, raw
    return member, m.group("action").strip()


def _cmd_party(dm: DungeonMaster, characters: list[Character], selector: str = "") -> None:
    """List the party, or switch the active member when *selector* is given."""
    if selector:
        target: Character | None = None
        if selector.isdigit():
            idx = int(selector) - 1
            if 0 <= idx < len(characters):
                target = characters[idx]
        if target is None:
            target = _match_party_member(characters, selector)
        if target is None:
            console.print(f"[red]No party member matches '{selector}'.[/red]")
            return
        dm.set_active_character(characters.index(target))
        console.print(f"[green]{target.name} is now the active character.[/green]")
        return

    table = Table(title="Party", box=box.ROUNDED, border_style="cyan", header_style="bold cyan")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Name", style="bold white")
    table.add_column("Class", style="cyan")
    table.add_column("", style="green")
    for i, char in enumerate(characters):
        marker = "◀ active" if i == dm.active_character_index else ""
        cls = char.character_class + (f" ({char.subclass})" if char.subclass else "")
        table.add_row(str(i + 1), char.name, f"{cls} L{char.level}", marker)
    console.print()
    console.print(table)
    console.print("[dim]Switch with /party <name|number>, or prefix input with 'Name: …'.[/dim]")
    console.print()


def _cmd_combat(dm: DungeonMaster, arg: str = "") -> None:
    """Enter, exit, or toggle combat mode via ``/combat``."""
    try:
        result = dm.set_combat_mode(arg)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return

    if result["in_combat"]:
        console.print(
            "[bold red][COMBAT][/bold red] Combat mode active. "
            "[dim]Combat and condition rules stay loaded until combat ends (/combat end).[/dim]"
        )
    else:
        console.print("[green]Combat mode ended.[/green] [dim]Returned to exploration mode.[/dim]")


def format_player_prompt(dm: DungeonMaster) -> str:
    """Format the CLI input prompt with the current mode badge and active character."""
    state = dm.narrative_state
    if state == NarrativeState.COMBAT:
        badge = "[bold red][COMBAT][/bold red]"
    elif state == NarrativeState.SOCIAL:
        badge = "[bold magenta][SOCIAL][/bold magenta]"
    elif state == NarrativeState.REST:
        badge = "[bold blue][REST][/bold blue]"
    else:
        badge = "[dim][EXPLORATION][/dim]"

    characters = dm.campaign.characters
    actor = dm.active_character.name if len(characters) > 1 else "You"
    return f"{badge} [bold cyan]{actor}[/bold cyan]"


def _cmd_scene(dm: DungeonMaster, arg: str = "") -> None:
    """Display the current scene or advance scenes via ``/scene``."""
    try:
        info = dm.advance_scene(arg) if arg.strip() else dm.get_scene_info()
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return

    if info["total"] == 0:
        console.print("[dim]No scene markers found for this campaign.[/dim]")
        return

    header = f"Scene {info['number']} of {info['total']}: {info['title']}"
    if info.get("at_end"):
        console.print(f"[yellow]Already at the final scene ({header}).[/yellow]")
        return

    lines = [f"[bold gold1]{header}[/bold gold1]"]
    if info.get("unlocked_scenes"):
        lines.append("")
        for s in info["unlocked_scenes"]:
            marker = " ◀ current" if s["number"] == info["number"] else ""
            lines.append(f"  {s['number']}. {s['title']}{marker}")
    if info["number"] < info["total"]:
        lines.append("")
        lines.append("[dim]Use /scene next or /scene <number> to advance.[/dim]")

    title = "[bold green]Scene Advanced[/bold green]" if info.get("advanced") else "[bold cyan]Current Scene[/bold cyan]"
    console.print()
    console.print(
        Panel(
            "\n".join(lines),
            title=title,
            border_style="green" if info.get("advanced") else "cyan",
            padding=(0, 2),
            expand=False,
        )
    )
    console.print()


async def _cmd_journal(memory: MemoryManager) -> None:
    entities = await memory.get_entities()
    if not entities:
        console.print("[dim]No entities in the knowledge graph yet.[/dim]")
        return

    table = Table(
        title="Knowledge Graph — Entities",
        box=box.ROUNDED,
        border_style="magenta",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Name", style="bold white", no_wrap=True)
    table.add_column("Summary", style="dim white", overflow="fold")
    for entity in entities:
        table.add_row(entity["name"], entity["summary"] or "[dim]—[/dim]")
    console.print()
    console.print(table)
    console.print()


async def _cmd_graph(memory: MemoryManager, entity_name: str) -> None:
    if not entity_name.strip():
        console.print("[red]Usage: /graph <entity name>[/red]")
        return

    results = await memory.search_entity(entity_name)
    if not results:
        console.print(f"[dim]No facts found for '[bold]{entity_name}[/bold]'.[/dim]")
        return

    console.print()
    console.print(
        Panel(
            "\n".join(f"• {r['fact']}" for r in results),
            title=f"[bold magenta]Graph: {entity_name}[/bold magenta]",
            border_style="magenta",
            padding=(0, 2),
        )
    )
    console.print()


def _cmd_roll(expr: str) -> None:
    if not expr.strip():
        console.print("[red]Usage: /roll <expression>  e.g.  /roll d20+3  /roll 2d6[/red]")
        return

    req = parse_player_expression(expr.strip(), label="player roll")
    if req is None:
        console.print(
            f"[red]Unknown dice expression '[bold]{expr}[/bold]'. "
            "Try formats like d20, 2d6, d20+3, d8-1.[/red]"
        )
        return

    result = roll(req)
    print_roll_results([result])


def _cmd_rules(rules: RulesReference, topic: str) -> None:
    if not topic.strip():
        console.print(
            "[red]Usage: /rules <topic>  e.g.  /rules grapple  /rules concentration[/red]"
        )
        return

    result = search_rules(rules, topic.strip())
    console.print()
    console.print(
        Panel(
            Markdown(result),
            title=f"[bold cyan]Rules: {topic.title()}[/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    console.print()


def _cmd_personality(dm: DungeonMaster) -> None:
    """Display current personality, list all options, and optionally switch."""
    current = dm.personality

    # Show current
    console.print()
    console.print(
        Panel(
            f"[bold white]{current.name}[/bold white]  "
            f"[dim]{current.tone} · {current.verbosity}[/dim]\n"
            f"{current.description}",
            title="[bold magenta]Active DM Personality[/bold magenta]",
            border_style="magenta",
            padding=(0, 2),
            expand=False,
        )
    )

    # List all options
    table = Table(
        box=box.ROUNDED,
        border_style="dim",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("#", style="bold cyan", width=3, justify="right")
    table.add_column("Name", style="bold white", no_wrap=True)
    table.add_column("Tone", style="dim", width=9)
    table.add_column("Verbosity", style="dim", width=10)
    table.add_column("Description", style="white", overflow="fold")
    for i, p in enumerate(PERSONALITIES, start=1):
        marker = " ◀" if p.name == current.name else ""
        table.add_row(str(i), p.name + marker, p.tone, p.verbosity, p.description)
    console.print(table)
    console.print()

    choice = Prompt.ask(
        "[bold cyan]Switch to[/bold cyan] [dim](number, name, or Enter to keep current)[/dim]",
        default="",
    ).strip()

    if not choice:
        return

    new_personality = None
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(PERSONALITIES):
            new_personality = PERSONALITIES[idx]
        else:
            console.print(f"[red]Invalid choice '{choice}'.[/red]")
            return
    else:
        try:
            new_personality = get_personality(choice)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            return

    dm.set_personality(new_personality)
    console.print(
        f"[green]Personality switched to[/green] [bold white]{new_personality.name}[/bold white]. "
        "[dim]Takes effect from the next DM response.[/dim]"
    )
    console.print()


def _confirm(prompt: str) -> bool:
    return Confirm.ask(f"[bold yellow]{prompt}[/bold yellow]", default=False)


def _print_memory_warnings(memory: MemoryManager) -> None:
    """Display concise, non-intrusive degraded-memory warnings if any occurred."""
    consume = getattr(memory, "consume_health_warnings", None)
    if not callable(consume):
        return
    warnings = consume()
    if not isinstance(warnings, list):
        return
    for warning in warnings:
        console.print(f"[yellow]⚠ Memory degraded:[/yellow] [dim]{warning}[/dim]")


# ---------------------------------------------------------------------------
# Main session loop
# ---------------------------------------------------------------------------


async def run_session(
    dm: DungeonMaster,
    memory: MemoryManager,
    rules: Optional[RulesReference] = None,
) -> None:
    """
    Run the interactive DM session until the player quits.

    Parameters
    ----------
    dm:
        Fully initialised :class:`~src.dm.dungeon_master.DungeonMaster`.
    memory:
        Loaded :class:`~src.dm.memory.manager.MemoryManager` (same instance
        used by the DM).
    rules:
        Loaded :class:`~src.rules.loader.RulesReference` — used by the
        ``/rules`` command.  Falls back to ``dm.rules`` when not supplied.
    """
    rules = rules or dm.rules
    characters = dm.campaign.characters

    # Opening narration or session-resume recap — show active personality in banner
    resuming = getattr(dm, "has_saved_session", False) is True
    banner_label = "Welcome back… " if resuming else "The adventure begins… "
    status_label = (
        "[green]Recapping where you left off…[/green]"
        if resuming
        else "[green]The DM is setting the scene…[/green]"
    )
    panel_title = "Previously on…" if resuming else "Dungeon Master"
    console.print()
    console.print(
        Rule(
            f"[dim]{banner_label}[/dim][dim italic]DM: {dm.personality.name}[/dim italic]",
            style="dim green",
        )
    )
    with console.status(status_label, spinner="dots"):
        opening = await dm.start_campaign()
    print_roll_results(dm.last_roll_results)
    print_dm_response(opening, title=panel_title)
    _print_memory_warnings(memory)
    try:
        while True:
            _print_memory_warnings(memory)
            console.print()
            raw = Prompt.ask(format_player_prompt(dm)).strip()

            if not raw:
                continue

            # --- Special commands -----------------------------------------
            lower = raw.lower()

            if lower in ("/quit", "/exit"):
                console.print("[dim]Saving and exiting…[/dim]")
                break

            if lower == "/help":
                _cmd_help()
                continue

            if lower == "/status":
                _cmd_status(characters, dm.active_character_index, dm.party_live_states())
                continue

            if lower == "/hp" or lower.startswith("/hp "):
                _cmd_hp(dm, raw[3:].strip())
                continue

            if lower == "/slot" or lower.startswith("/slot "):
                _cmd_slot(dm, raw[5:].strip())
                continue

            if lower == "/condition" or lower.startswith("/condition "):
                _cmd_condition(dm, raw[10:].strip())
                continue

            if lower == "/rest" or lower.startswith("/rest "):
                _cmd_rest(dm, raw[5:].strip())
                continue

            if lower == "/loot" or lower.startswith("/loot "):
                _cmd_loot(dm, raw[5:].strip())
                continue

            if lower == "/party":
                _cmd_party(dm, characters)
                continue

            if lower.startswith("/party "):
                _cmd_party(dm, characters, raw[7:].strip())
                continue

            if lower == "/scene":
                _cmd_scene(dm)
                continue

            if lower.startswith("/scene "):
                _cmd_scene(dm, raw[7:].strip())
                continue

            if lower == "/combat":
                _cmd_combat(dm)
                continue

            if lower.startswith("/combat "):
                _cmd_combat(dm, raw[8:].strip())
                continue

            if lower == "/journal":
                with console.status("[magenta]Querying knowledge graph…[/magenta]", spinner="dots"):
                    await _cmd_journal(memory)
                continue

            if lower.startswith("/graph "):
                entity = raw[7:].strip()
                with console.status("[magenta]Searching graph…[/magenta]", spinner="dots"):
                    await _cmd_graph(memory, entity)
                continue

            if lower.startswith("/rules "):
                _cmd_rules(rules, raw[7:].strip())
                continue

            if lower == "/rules":
                _cmd_rules(rules, "")
                continue

            if lower.startswith("/roll "):
                _cmd_roll(raw[6:].strip())
                continue

            if lower == "/personality":
                _cmd_personality(dm)
                continue

            if lower == "/save":
                # Session auto-saves on every turn; this is an explicit confirm.
                console.print("[green]Session saved.[/green]")
                continue

            if lower == "/undo":
                undone = await dm.undo_last_turn()
                if undone is None:
                    console.print("[yellow]Nothing to undo — no prior turn to revert.[/yellow]")
                else:
                    note = (
                        " (pending memory ingestion cancelled)"
                        if undone.get("ingestion_cancelled")
                        else ""
                    )
                    console.print(f"[yellow]Undid the last turn{note}.[/yellow]")
                continue

            if lower == "/retry":
                undone = await dm.undo_last_turn()
                if undone is None:
                    console.print("[yellow]Nothing to retry — no prior turn to regenerate.[/yellow]")
                    continue
                console.print("[dim]Retrying last turn…[/dim]")
                await _stream_dm_response_two_phase(
                    dm, undone["player_input"], undone.get("speaker")
                )
                _print_memory_warnings(memory)
                continue

            if lower == "/reset":
                if _confirm("Wipe the session window? (Knowledge graph is preserved)"):
                    memory.reset_session()
                    console.print("[yellow]Session window cleared.[/yellow]")
                continue

            if lower == "/fullreset":
                if _confirm(
                    "Wipe session history, knowledge graph, summaries, scene progress, "
                    "and live character state? This restarts the campaign from Scene 1."
                ):
                    with console.status("[red]Resetting…[/red]", spinner="dots"):
                        reset_fn = getattr(dm, "full_reset", None)
                        if callable(reset_fn) and inspect.iscoroutinefunction(reset_fn):
                            await reset_fn()
                        else:
                            await memory.full_reset()
                    console.print("[red]Full reset complete.[/red]")
                continue

            # --- Normal player input --------------------------------------
            multi = len(characters) > 1
            if multi:
                speaker_char, action = parse_speaker(raw, characters)
                if speaker_char is not None:
                    dm.set_active_character(characters.index(speaker_char))
                speaker = dm.active_character.name
            else:
                action, speaker = raw, None
            await _stream_dm_response_two_phase(dm, action, speaker)
            _print_memory_warnings(memory)

    except KeyboardInterrupt:
        console.print()
        console.print("[dim]Interrupted — saving session and exiting.[/dim]")

    # Phase H/I: generate MemoRAG clues and rebuild RAPTOR tree at session end.
    with console.status("[dim]Saving session memory…[/dim]", spinner="dots"):
        await dm.end_session()

    console.print()
    console.print(Rule("[dim]Session ended.[/dim]", style="dim"))
