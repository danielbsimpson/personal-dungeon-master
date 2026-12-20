"""
Mutable live character & party state overlay (Ticket #7).

Persists per-campaign tabletop character state (current HP, temp HP, remaining
spell slots, active conditions, gold, loot additions/removals, and player
notes) to ``memory/<campaign_name>/character_state.json`` without mutating the
source campaign ``character.md`` file.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.campaign.parser import Character

log = logging.getLogger(__name__)

_GOLD_INLINE_RE = re.compile(r"\b(\d+)\s*(?:gp|gold(?:\s+pieces?)?)\b", re.IGNORECASE)
_GOLD_AMOUNT_RE = re.compile(
    r"^([+-]?\d+)\s*(?:gp|g|gold(?:\s+pieces?)?)$", re.IGNORECASE
)
_SLOT_LEVEL_RE = re.compile(r"^([1-9])(?:st|nd|rd|th)?$", re.IGNORECASE)
_SIGNED_INT_RE = re.compile(r"^([+-])(\d+)$")

_ORDINALS: dict[int, str] = {
    1: "1st",
    2: "2nd",
    3: "3rd",
    4: "4th",
    5: "5th",
    6: "6th",
    7: "7th",
    8: "8th",
    9: "9th",
}


class CharacterLiveState(BaseModel):
    """Authoritative live tabletop state for a single character."""

    name: str
    current_hp: int
    max_hp: int
    temp_hp: int = 0
    spell_slots: dict[str, int] = Field(default_factory=dict)
    max_spell_slots: dict[str, int] = Field(default_factory=dict)
    conditions: list[str] = Field(default_factory=list)
    gold: int = 0
    inventory_added: list[str] = Field(default_factory=list)
    inventory_removed: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _extract_starting_gold(equipment: list[dict[str, str]]) -> int:
    """Sum gold amounts mentioned in a character's base equipment entries."""
    total = 0
    for entry in equipment:
        for key in ("item", "notes"):
            text = entry.get(key, "")
            for m in _GOLD_INLINE_RE.finditer(text):
                total += int(m.group(1))
    return total


def _normalize_slot_level(raw: str) -> str:
    """Normalize ``'1'``..``'9'`` or ``'1st'``..``'9th'`` to canonical ordinal."""
    m = _SLOT_LEVEL_RE.match(raw.strip())
    if not m:
        raise ValueError(
            f"Invalid spell slot level '{raw}'. Use a level from 1st to 9th."
        )
    return _ORDINALS[int(m.group(1))]


def effective_inventory(
    char: Character, state: CharacterLiveState
) -> list[dict[str, str]]:
    """Return base equipment minus removals plus loot additions."""
    removed_lower = {name.lower() for name in state.inventory_removed}
    items: list[dict[str, str]] = []
    for entry in char.equipment:
        item_name = entry.get("item") or entry.get("name") or ""
        if item_name.strip().lower() in removed_lower:
            continue
        items.append(dict(entry))
    for added in state.inventory_added:
        items.append({"item": added, "notes": "loot"})
    return items


def format_slot_summary(
    spell_slots: dict[str, int],
    max_spell_slots: dict[str, int],
    *,
    colon: bool = True,
) -> str:
    """Format spell slots as ``1st: 2/3, 2nd: 1/2`` (or without colon)."""
    keys = list(max_spell_slots.keys()) or list(spell_slots.keys())
    parts: list[str] = []
    sep = ": " if colon else " "
    for key in keys:
        cur = spell_slots.get(key, 0)
        mx = max_spell_slots.get(key, cur)
        parts.append(f"{key}{sep}{cur}/{mx}")
    return ", ".join(parts)


class CharacterStateStore:
    """Persists and mutates live character state for a single campaign."""

    def __init__(self, campaign_path: Path | None) -> None:
        self._path: Path | None = (
            campaign_path / "character_state.json"
            if campaign_path is not None
            else None
        )
        self._states: dict[str, CharacterLiveState] = {}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load saved character states from disk if present."""
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            chars = raw.get("characters", {}) if isinstance(raw, dict) else {}
            loaded: dict[str, CharacterLiveState] = {}
            for name, payload in chars.items():
                loaded[name] = CharacterLiveState.model_validate(payload)
            self._states = loaded
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to load character state (%s); starting fresh.", exc)
            self._states = {}

    def save(self) -> None:
        """Persist current live states to ``character_state.json``."""
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "characters": {
                name: state.model_dump() for name, state in self._states.items()
            }
        }
        self._path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def clear(self) -> None:
        """Clear in-memory states and delete ``character_state.json``."""
        self._states.clear()
        if self._path is not None and self._path.exists():
            self._path.unlink()

    # ------------------------------------------------------------------
    # Lookup / initialization
    # ------------------------------------------------------------------

    def ensure(self, char: Character) -> CharacterLiveState:
        """Return live state for *char*, initializing from its sheet if absent."""
        existing = self._states.get(char.name)
        if existing is not None:
            return existing
        state = CharacterLiveState(
            name=char.name,
            current_hp=char.hit_points,
            max_hp=char.hit_points,
            temp_hp=0,
            spell_slots=dict(char.spell_slots),
            max_spell_slots=dict(char.spell_slots),
            gold=_extract_starting_gold(char.equipment),
        )
        self._states[char.name] = state
        return state

    def sync_party(self, characters: list[Character]) -> None:
        """Ensure every real :class:`Character` in *characters* has live state."""
        added = False
        for char in characters:
            if not isinstance(char, Character):
                continue
            if char.name not in self._states:
                self.ensure(char)
                added = True
        if added and self._path is not None:
            self.save()

    def get(self, name: str) -> CharacterLiveState | None:
        """Return the live state for *name*, or ``None`` if not tracked."""
        return self._states.get(name)

    def all_states(self) -> dict[str, CharacterLiveState]:
        """Return a shallow copy of all tracked live character states."""
        return dict(self._states)

    def to_dict(self, char: Character) -> dict[str, Any]:
        """Return a JSON-serialisable snapshot for *char*."""
        state = self.ensure(char)
        inv = effective_inventory(char, state)
        data = state.model_dump()
        data["inventory"] = [e.get("item") or e.get("name") or "" for e in inv]
        data["equipment"] = inv
        return data

    def _result(self, char: Character, message: str) -> dict[str, Any]:
        return {
            "character": char.name,
            "message": message,
            "state": self.to_dict(char),
        }

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def apply_hp(self, char: Character, expr: str) -> dict[str, Any]:
        """Adjust HP (``-5``, ``+4``, ``12``) or temporary HP (``temp 5``)."""
        usage = "Usage: /hp <+N|-N|N|temp N>"
        raw = expr.strip()
        if not raw:
            raise ValueError(usage)

        state = self.ensure(char)
        tokens = raw.split()

        if len(tokens) == 2 and tokens[0].lower() == "temp":
            if not tokens[1].isdigit():
                raise ValueError(usage)
            amount = int(tokens[1])
            state.temp_hp = amount
            self.save()
            return self._result(
                char,
                f"{char.name} temp HP set to {state.temp_hp} "
                f"(HP {state.current_hp}/{state.max_hp}"
                + (f" +{state.temp_hp} temp" if state.temp_hp > 0 else "")
                + ").",
            )

        if len(tokens) != 1:
            raise ValueError(usage)

        token = tokens[0]
        signed = _SIGNED_INT_RE.match(token)
        if signed:
            sign, digits = signed.groups()
            amount = int(digits)
            if amount <= 0:
                raise ValueError(usage)
            if sign == "-":
                absorbed = min(state.temp_hp, amount)
                state.temp_hp -= absorbed
                remaining_dmg = amount - absorbed
                state.current_hp = max(0, state.current_hp - remaining_dmg)
            else:
                state.current_hp = min(state.max_hp, state.current_hp + amount)
        elif token.isdigit():
            state.current_hp = min(state.max_hp, int(token))
        else:
            raise ValueError(usage)

        self.save()
        temp_part = f" (+{state.temp_hp} temp)" if state.temp_hp > 0 else ""
        return self._result(
            char,
            f"{char.name} HP: {state.current_hp}/{state.max_hp}{temp_part}.",
        )

    def apply_slot(self, char: Character, expr: str) -> dict[str, Any]:
        """Spend or restore a spell slot (``1st [use|restore|+N|-N]``)."""
        usage = "Usage: /slot <level> [use|restore|+N|-N]"
        tokens = expr.strip().split()
        if not tokens or len(tokens) > 2:
            raise ValueError(usage)

        state = self.ensure(char)
        level = _normalize_slot_level(tokens[0])

        matched_key = next(
            (k for k in state.max_spell_slots if k.lower() == level.lower()),
            None,
        )
        if matched_key is None or state.max_spell_slots.get(matched_key, 0) <= 0:
            raise ValueError(f"{char.name} has no {level}-level spell slots.")

        max_slots = state.max_spell_slots[matched_key]
        current = state.spell_slots.get(matched_key, 0)

        action = tokens[1].lower() if len(tokens) == 2 else "use"
        if action == "use":
            delta = -1
        elif action == "restore":
            delta = 1
        else:
            signed = _SIGNED_INT_RE.match(action)
            if not signed:
                raise ValueError(usage)
            sign, digits = signed.groups()
            amount = int(digits)
            if amount <= 0:
                raise ValueError(usage)
            delta = amount if sign == "+" else -amount

        new_val = current + delta
        if delta < 0 and new_val < 0:
            raise ValueError(
                f"Not enough {matched_key}-level spell slots remaining "
                f"({current}/{max_slots})."
            )
        state.spell_slots[matched_key] = min(max_slots, new_val)
        self.save()
        return self._result(
            char,
            f"{char.name} {matched_key}-level spell slots: "
            f"{state.spell_slots[matched_key]}/{max_slots}.",
        )

    def apply_condition(self, char: Character, expr: str) -> dict[str, Any]:
        """Add or remove an active condition (``add|remove <condition>``)."""
        usage = "Usage: /condition <add|remove> <condition>"
        raw = expr.strip()
        parts = raw.split(maxsplit=1)
        if len(parts) < 2:
            raise ValueError(usage)

        action = parts[0].lower()
        name = parts[1].strip()
        if action not in ("add", "remove") or not name:
            raise ValueError(usage)

        state = self.ensure(char)
        if action == "add":
            if not any(c.lower() == name.lower() for c in state.conditions):
                state.conditions.append(name)
            self.save()
            return self._result(
                char,
                f"{char.name} conditions: {', '.join(state.conditions)}.",
            )

        idx = next(
            (i for i, c in enumerate(state.conditions) if c.lower() == name.lower()),
            None,
        )
        if idx is None:
            raise ValueError(f"{char.name} does not have condition '{name}'.")
        removed = state.conditions.pop(idx)
        self.save()
        summary = ", ".join(state.conditions) if state.conditions else "none"
        return self._result(
            char,
            f"Removed '{removed}' from {char.name} (conditions: {summary}).",
        )

    def apply_rest(self, char: Character, expr: str) -> dict[str, Any]:
        """Apply a short or long rest (``short [hp]`` or ``long``)."""
        usage = "Usage: /rest <short|long> [hp]"
        tokens = expr.strip().split()
        if not tokens:
            raise ValueError(usage)

        rest_type = tokens[0].lower()
        state = self.ensure(char)

        if rest_type == "long":
            if len(tokens) != 1:
                raise ValueError(usage)
            state.current_hp = state.max_hp
            state.temp_hp = 0
            state.spell_slots = dict(state.max_spell_slots)
            self.save()
            msg = f"{char.name} completes a long rest (HP {state.current_hp}/{state.max_hp}"
            if state.max_spell_slots:
                msg += f", slots {format_slot_summary(state.spell_slots, state.max_spell_slots, colon=False)}"
            msg += ")."
            return self._result(char, msg)

        if rest_type == "short":
            if len(tokens) > 2:
                raise ValueError(usage)
            if len(tokens) == 2:
                if not tokens[1].isdigit() or int(tokens[1]) <= 0:
                    raise ValueError(usage)
                heal = int(tokens[1])
            else:
                missing = state.max_hp - state.current_hp
                heal = max(1, missing // 2) if missing > 0 else 0
            state.current_hp = min(state.max_hp, state.current_hp + heal)
            if char.character_class.lower() == "warlock":
                state.spell_slots = dict(state.max_spell_slots)
            self.save()
            return self._result(
                char,
                f"{char.name} completes a short rest (HP {state.current_hp}/{state.max_hp}).",
            )

        raise ValueError(usage)

    def apply_loot(self, char: Character, expr: str) -> dict[str, Any]:
        """Add or remove gold or an inventory item."""
        usage = "Usage: /loot <add|remove> <item|amount gp>"
        parts = expr.strip().split(maxsplit=1)
        if len(parts) < 2:
            raise ValueError(usage)

        action = parts[0].lower()
        target = parts[1].strip()
        if action not in ("add", "remove") or not target:
            raise ValueError(usage)

        state = self.ensure(char)
        gold_match = _GOLD_AMOUNT_RE.match(target)
        if gold_match:
            amount = int(gold_match.group(1))
            if amount <= 0:
                raise ValueError(usage)
            if action == "add":
                state.gold += amount
                self.save()
                return self._result(
                    char, f"{char.name} gained {amount} gp (total: {state.gold} gp)."
                )
            if amount > state.gold:
                raise ValueError(
                    f"Cannot remove {amount} gp; {char.name} only has {state.gold} gp."
                )
            state.gold -= amount
            self.save()
            return self._result(
                char, f"{char.name} spent {amount} gp (remaining: {state.gold} gp)."
            )

        target_lower = target.lower()
        if action == "add":
            rem_idx = next(
                (
                    i
                    for i, name in enumerate(state.inventory_removed)
                    if name.lower() == target_lower
                ),
                None,
            )
            if rem_idx is not None:
                restored = state.inventory_removed.pop(rem_idx)
                self.save()
                return self._result(
                    char, f"Restored '{restored}' to {char.name}'s inventory."
                )
            state.inventory_added.append(target)
            self.save()
            return self._result(
                char, f"Added '{target}' to {char.name}'s inventory."
            )

        # remove
        add_idx = next(
            (
                i
                for i, name in enumerate(state.inventory_added)
                if name.lower() == target_lower
            ),
            None,
        )
        if add_idx is not None:
            removed = state.inventory_added.pop(add_idx)
            self.save()
            return self._result(
                char, f"Removed '{removed}' from {char.name}'s inventory."
            )

        removed_lower = {name.lower() for name in state.inventory_removed}
        base_item = next(
            (
                (entry.get("item") or entry.get("name") or "")
                for entry in char.equipment
                if (entry.get("item") or entry.get("name") or "").strip().lower()
                == target_lower
                and (entry.get("item") or entry.get("name") or "").strip().lower()
                not in removed_lower
            ),
            None,
        )
        if base_item is not None:
            state.inventory_removed.append(base_item)
            self.save()
            return self._result(
                char, f"Removed '{base_item}' from {char.name}'s inventory."
            )

        raise ValueError(f"Item '{target}' not found in {char.name}'s inventory.")

    def add_note(self, char: Character, note: str) -> dict[str, Any]:
        """Append a short note to *char*'s live state."""
        text = note.strip()
        if not text:
            raise ValueError("Note cannot be empty.")
        state = self.ensure(char)
        state.notes.append(text)
        self.save()
        return self._result(char, f"Added note for {char.name}: {text}")

    def remove_note(self, char: Character, note: str) -> dict[str, Any]:
        """Remove a matching note from *char*'s live state."""
        text = note.strip()
        if not text:
            raise ValueError("Note cannot be empty.")
        state = self.ensure(char)
        idx = next(
            (i for i, n in enumerate(state.notes) if n.lower() == text.lower()),
            None,
        )
        if idx is None:
            raise ValueError(f"Note '{text}' not found for {char.name}.")
        removed = state.notes.pop(idx)
        self.save()
        return self._result(char, f"Removed note from {char.name}: {removed}")
