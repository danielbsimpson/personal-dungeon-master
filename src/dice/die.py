"""
Die types and roll data structures for the dice engine (Phase 7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Die(Enum):
    """Standard tabletop die types.  The value is the number of faces."""

    D4 = 4
    D6 = 6
    D8 = 8
    D10 = 10
    D12 = 12
    D20 = 20
    D100 = 100


@dataclass
class RollRequest:
    """
    Parameters describing a single dice roll.

    Attributes
    ----------
    label:
        Human-readable label for the roll (e.g. ``"attack"``, ``"damage"``).
    die:
        The :class:`Die` to roll.
    count:
        Number of dice to roll and sum.
    modifier:
        Flat integer bonus/penalty added to the sum of rolls.
    advantage:
        When ``True`` the die is rolled twice and the *higher* result is kept.
        Mutually exclusive with ``disadvantage``.
    disadvantage:
        When ``True`` the die is rolled twice and the *lower* result is kept.
        Mutually exclusive with ``advantage``.
    """

    label: str
    die: Die
    count: int = 1
    modifier: int = 0
    advantage: bool = False
    disadvantage: bool = False


@dataclass
class RollResult:
    """
    The outcome of a :class:`RollRequest`.

    Attributes
    ----------
    die:
        The die that was rolled.
    rolls:
        The individual die results (before modifier).  When advantage or
        disadvantage is in play this contains *all* raw results (both sets),
        not just the kept values.
    modifier:
        The flat modifier that was applied.
    total:
        Final total (sum of kept rolls + modifier, floored at 1).
    label:
        Copied from the originating :class:`RollRequest`.
    advantage:
        Whether the roll was made with advantage (two dice, keep higher).
    disadvantage:
        Whether the roll was made with disadvantage (two dice, keep lower).
    kept:
        The kept die value for single-die rolls (including advantage/disadvantage).
        ``None`` for multi-die sums or physical totals without individual dice.
    """

    die: Die
    rolls: list[int] = field(default_factory=list)
    modifier: int = 0
    total: int = 0
    label: str = ""
    advantage: bool = False
    disadvantage: bool = False
    kept: int | None = None

    @property
    def kept_roll(self) -> int | None:
        """Return the kept die value for single-die or adv/disadv rolls."""
        if not self.rolls:
            return None
        if self.kept is not None:
            return self.kept
        if len(self.rolls) == 1:
            return self.rolls[0]
        if self.advantage:
            return max(self.rolls)
        if self.disadvantage:
            return min(self.rolls)
        return None

    @property
    def natural_d20(self) -> int | None:
        """Return the kept natural d20 value, or ``None`` if not a single d20 roll."""
        if self.die is not Die.D20:
            return None
        return self.kept_roll

    @property
    def is_critical_success(self) -> bool:
        """``True`` when the kept natural d20 value is 20."""
        return self.natural_d20 == 20

    @property
    def is_critical_failure(self) -> bool:
        """``True`` when the kept natural d20 value is 1."""
        return self.natural_d20 == 1
