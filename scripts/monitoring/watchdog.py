"""Thin compatibility shim delegating to ``team_memory.monitoring.watchdog``."""

from __future__ import annotations

from team_memory.monitoring.watchdog import main

if __name__ == "__main__":
    main()
