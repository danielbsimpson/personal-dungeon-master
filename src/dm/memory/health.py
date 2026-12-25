"""Degraded-memory health tracking and player-facing warning formatting."""

from __future__ import annotations


class MemoryHealthTracker:
    """Tracks active component failures and unseen degraded-memory warnings."""

    def __init__(self) -> None:
        self._issues: dict[str, str] = {}
        self._unseen_warnings: list[str] = []

    @staticmethod
    def format_error(exc: Exception) -> str:
        """Format *exc* concisely for player-facing degraded-memory notices."""
        raw = str(exc).strip()
        msg = raw.splitlines()[0] if raw else ""
        if len(msg) > 120:
            msg = msg[:117] + "..."
        return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__

    def record_issue(self, component: str, message: str) -> None:
        """Record a degraded-memory issue, queueing a warning only when new/changed."""
        prev = self._issues.get(component)
        self._issues[component] = message
        if prev != message:
            self._unseen_warnings.append(message)

    def clear_issue(self, component: str) -> None:
        """Clear a degraded-memory issue after *component* recovers."""
        self._issues.pop(component, None)

    def clear_all(self) -> None:
        """Clear all recorded issues and unseen warnings."""
        self._issues.clear()
        self._unseen_warnings.clear()

    @property
    def is_degraded(self) -> bool:
        """True if any memory or embedding component currently has an active failure."""
        return bool(self._issues)

    @property
    def issues(self) -> dict[str, str]:
        """Snapshot of active degraded-memory issues keyed by component name."""
        return dict(self._issues)

    def consume_warnings(self) -> list[str]:
        """Return and clear newly recorded degraded-memory warning messages."""
        warnings = list(self._unseen_warnings)
        self._unseen_warnings.clear()
        return warnings

    def summary(self) -> str | None:
        """Return a concise one-line summary of active memory issues, or ``None``."""
        if not self._issues:
            return None
        return " | ".join(self._issues.values())
