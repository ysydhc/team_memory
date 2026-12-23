"""Watchdog — external health probe + auto-restart / 外部探活 + 自动重启"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from team_memory.monitoring.alerting import AlertManager, AlertSeverity
from team_memory.monitoring.config import MonitoringConfig, load_monitoring_config

logger = logging.getLogger(__name__)

DEFAULT_WATCHDOG_STATE_FILE = "/tmp/tm-watchdog-state.json"


@dataclass
class ServiceState:
    name: str
    url: str
    timeout: int = 10
    expected_status: int = 200
    consecutive_failures: int = 0
    consecutive_degraded: int = 0
    last_check: float = 0.0
    last_ok: float = 0.0
    is_up: bool = True


@dataclass
class ServiceWatchdog:
    config: MonitoringConfig = field(default_factory=load_monitoring_config)
    alert_manager: AlertManager = field(default=None, repr=False)
    _services: dict[str, ServiceState] = field(default_factory=dict, repr=False)
    _running: bool = False
    _task: asyncio.Task | None = field(default=None, repr=False)
    _http_client: Any = field(default=None, init=False, repr=False)
    state_file: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.alert_manager is None:
            self.alert_manager = AlertManager.from_config(self.config)
        self._services["web"] = ServiceState(
            name="team-memory-web",
            url=self.config.web_url,
            timeout=self.config.web_timeout,
            expected_status=self.config.web_expected_status,
        )
        self._services["daemon"] = ServiceState(
            name="team-memory-daemon",
            url=self.config.daemon_url,
            timeout=self.config.daemon_timeout,
            expected_status=self.config.daemon_expected_status,
        )

    def _get_http_client(self, timeout: int) -> Any:
        """Return a shared httpx.AsyncClient to avoid per-check SSL context leaks."""
        if self._http_client is None:
            import httpx

            self._http_client = httpx.AsyncClient(timeout=timeout)
        return self._http_client

    async def aclose(self) -> None:
        """Close the shared HTTP client if open."""
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                pass
            self._http_client = None

    def load_state(self) -> None:
        """Restore service failure counters and alert cooldowns from disk."""
        if not self.state_file:
            return
        path = Path(self.state_file)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.debug("Failed to load watchdog state from %s: %s", path, e)
            return

        for key, svc_data in data.get("services", {}).items():
            svc = self._services.get(key)
            if svc is not None and isinstance(svc_data, dict):
                svc.consecutive_failures = int(svc_data.get("consecutive_failures", 0))
                svc.consecutive_degraded = int(svc_data.get("consecutive_degraded", 0))
                svc.last_check = float(svc_data.get("last_check", 0.0))
                svc.last_ok = float(svc_data.get("last_ok", 0.0))
                svc.is_up = bool(svc_data.get("is_up", True))

        alerts = data.get("alerts", {})
        if isinstance(alerts, dict) and self.alert_manager is not None:
            times = alerts.get("last_alert_times", {})
            counts = alerts.get("alert_counts", {})
            if isinstance(times, dict):
                self.alert_manager._last_alert_times = {str(k): float(v) for k, v in times.items()}
            if isinstance(counts, dict):
                self.alert_manager._alert_counts = {str(k): int(v) for k, v in counts.items()}

    def save_state(self) -> None:
        """Atomically persist service failure counters and alert cooldowns to disk."""
        if not self.state_file:
            return
        path = Path(self.state_file)
        payload = {
            "services": {
                key: {
                    "consecutive_failures": svc.consecutive_failures,
                    "consecutive_degraded": svc.consecutive_degraded,
                    "last_check": svc.last_check,
                    "last_ok": svc.last_ok,
                    "is_up": svc.is_up,
                }
                for key, svc in self._services.items()
            },
            "alerts": {
                "last_alert_times": dict(getattr(self.alert_manager, "_last_alert_times", {})),
                "alert_counts": dict(getattr(self.alert_manager, "_alert_counts", {})),
            },
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_path, path)
        except Exception as e:
            logger.debug("Failed to save watchdog state to %s: %s", path, e)

    async def check_service(self, svc: ServiceState) -> bool:
        """Probe a single service. Returns True if healthy."""
        # Parse health JSON for degraded checks
        degraded_checks: list[str] = []
        severe_degraded = False
        try:
            client = self._get_http_client(svc.timeout)
            resp = await client.get(svc.url, timeout=svc.timeout)
            ok = resp.status_code == svc.expected_status
            if ok and svc.name == "team-memory-web":
                try:
                    data = resp.json()
                    for check_name, check_val in data.get("checks", {}).items():
                        if isinstance(check_val, dict) and check_val.get("status") == "down":
                            err = check_val.get("error", "unknown")
                            degraded_checks.append(f"{check_name}: {err[:60]}")
                except Exception:
                    pass
            elif ok and svc.name == "team-memory-daemon":
                try:
                    data = resp.json()
                    rw = data.get("refinement_worker", {})
                    if isinstance(rw, dict) and rw:
                        rw_consec = int(rw.get("consecutive_failures", 0) or 0)
                        rw_unhealthy = (
                            rw.get("healthy") is False
                            or rw_consec >= self.config.watchdog_refinement_failure_threshold
                        )
                        if rw_unhealthy:
                            degraded_checks.append(
                                f"refinement_worker: unhealthy (fails={rw.get('fail_count', 0)}, "
                                f"consecutive_failures={rw_consec})"
                            )
                            severe_degraded = True
                    maint = data.get("maintenance", {})
                    if isinstance(maint, dict) and maint:
                        if not maint.get("janitor_running", True):
                            degraded_checks.append("janitor: not running")
                        if not maint.get("auto_dream_running", True):
                            degraded_checks.append("auto_dream: not running")
                except Exception:
                    pass
        except Exception:
            ok = False
            degraded_checks = []
            severe_degraded = False

        now = time.time()
        svc.last_check = now

        if ok and not degraded_checks:
            if not svc.is_up:
                logger.info("Service %s recovered", svc.name)
                await self.alert_manager.send_alert(
                    f"{svc.name} recovered", "Service is back online", AlertSeverity.INFO
                )
            if hasattr(self.alert_manager, "clear_alert"):
                self.alert_manager.clear_alert(f"{svc.name} degraded")
                self.alert_manager.clear_alert(f"{svc.name} down")
            svc.consecutive_failures = 0
            svc.consecutive_degraded = 0
            svc.is_up = True
            svc.last_ok = now
        elif ok and degraded_checks:
            # HTTP OK but some checks degraded
            svc.last_ok = now
            svc.is_up = True
            svc.consecutive_failures = 0
            detail = "; ".join(degraded_checks)
            if severe_degraded:
                svc.consecutive_degraded += 1
                logger.warning(
                    "Service %s severely degraded (%d/%d): %s",
                    svc.name,
                    svc.consecutive_degraded,
                    self.config.watchdog_degraded_restart_cycles,
                    detail,
                )
                await self._send_degraded_alert(svc, detail)
                if svc.consecutive_degraded >= self.config.watchdog_degraded_restart_cycles:
                    await self._handle_degraded_restart(svc, detail)
            else:
                svc.consecutive_degraded = 0
                logger.warning("Service %s degraded: %s", svc.name, detail)
                await self._send_degraded_alert(svc, detail)
        else:
            svc.consecutive_failures += 1
            svc.consecutive_degraded = 0
            svc.is_up = False
            logger.warning(
                "Service %s check failed (%d/%d)",
                svc.name,
                svc.consecutive_failures,
                self.config.watchdog_max_failures,
            )
            if svc.consecutive_failures >= self.config.watchdog_max_failures:
                await self._handle_failure(svc)

        return ok

    async def _handle_degraded_restart(self, svc: ServiceState, detail: str) -> None:
        """Auto-restart a persistently degraded daemon (e.g., locked SQLite refinement_worker)."""
        logger.critical(
            "Service %s remained degraded for %d consecutive cycles (%s), attempting restart",
            svc.name,
            svc.consecutive_degraded,
            detail,
        )
        await self.alert_manager.send_alert(
            f"{svc.name} degraded_restart",
            f"Degraded for {svc.consecutive_degraded} consecutive cycles ({detail}). Attempting restart.",
            AlertSeverity.CRITICAL,
        )
        if self.config.restart_allowed:
            restarted = await self._restart_service(svc)
            if restarted:
                svc.consecutive_degraded = 0
                logger.info("Service %s degraded auto-restart initiated", svc.name)
            else:
                await self.alert_manager.send_alert(
                    f"{svc.name} restart_failed",
                    f"Auto-restart on degraded state failed ({detail}). Manual intervention required.",
                    AlertSeverity.CRITICAL,
                )

    async def _send_degraded_alert(self, svc: ServiceState, detail: str) -> None:
        """Send a WARNING alert for degraded checks (respects alert_cooldown)."""
        await self.alert_manager.send_alert(
            f"{svc.name} degraded",
            f"Some checks are down: {detail}",
            AlertSeverity.WARNING,
        )

    async def _handle_failure(self, svc: ServiceState) -> None:
        """Handle consecutive failure threshold reached."""
        logger.critical("Service %s reached failure threshold, attempting restart", svc.name)

        # Alert
        await self.alert_manager.send_alert(
            f"{svc.name} down",
            f"Consecutive failures: {svc.consecutive_failures}. Attempting restart.",
            AlertSeverity.CRITICAL,
        )

        # Restart
        if self.config.restart_allowed:
            restarted = await self._restart_service(svc)
            if restarted:
                svc.consecutive_failures = 0  # reset after restart
                logger.info("Service %s restart initiated", svc.name)
            else:
                await self.alert_manager.send_alert(
                    f"{svc.name} restart_failed",
                    "Auto-restart failed. Manual intervention required.",
                    AlertSeverity.CRITICAL,
                )

    async def _restart_service(self, svc: ServiceState) -> bool:
        """Execute restart command for a service."""
        if svc.name == "team-memory-web":
            cmd = self.config.restart_web_cmd
        else:
            cmd = self.config.restart_daemon_cmd
            if not cmd and os.uname().sysname == "Darwin":
                cmd = f"launchctl kickstart -k gui/{os.getuid()}/com.teammemory.daemon"

        if not cmd:
            logger.warning("No restart command configured for %s", svc.name)
            return False

        # Substitute {workspace}
        cmd = cmd.replace("{workspace}", self.config.workspace)

        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
            if proc.returncode == 0:
                logger.info("Restart command OK: %s", cmd)
                # Wait for service to come up
                await asyncio.sleep(self.config.watchdog_restart_cooldown)
                return True
            else:
                logger.error("Restart failed (rc=%d): %s", proc.returncode, stderr.decode()[:200])
                return False
        except Exception as e:
            logger.error("Restart error: %s", e)
            return False

    async def run_once(self) -> dict[str, bool]:
        """Run a single probe round with optional state persistence, then close HTTP client."""
        self.load_state()
        results: dict[str, bool] = {}
        try:
            for key, svc in self._services.items():
                results[key] = await self.check_service(svc)
            self.save_state()
        finally:
            await self.aclose()
        return results

    async def _loop(self) -> None:
        """Main watchdog loop."""
        logger.info("Watchdog started (interval=%ds)", self.config.watchdog_interval)
        try:
            while self._running:
                for svc in self._services.values():
                    await self.check_service(svc)
                await asyncio.sleep(self.config.watchdog_interval)
        finally:
            await self.aclose()

    def start(self) -> None:
        """Start watchdog background task."""
        self._running = True
        self._task = asyncio.create_task(self._loop())

    def stop(self) -> None:
        """Stop watchdog."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    def get_status(self) -> dict:
        return {
            name: {
                "is_up": svc.is_up,
                "consecutive_failures": svc.consecutive_failures,
                "consecutive_degraded": svc.consecutive_degraded,
                "last_ok": svc.last_ok,
            }
            for name, svc in self._services.items()
        }


def main():
    """Entry point for standalone watchdog."""
    import argparse

    parser = argparse.ArgumentParser(description="TeamMemory service watchdog")
    parser.add_argument("config_path", nargs="?", default=None, help="Optional path to monitoring.yaml")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single probe round (persisting state) and exit immediately",
    )
    parser.add_argument(
        "--state-file",
        default=DEFAULT_WATCHDOG_STATE_FILE,
        help="State file used in --once mode to persist failure counters & alert cooldowns",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_monitoring_config(args.config_path)
    watchdog = ServiceWatchdog(
        config=cfg,
        state_file=args.state_file if args.once else None,
    )

    if args.once:
        asyncio.run(watchdog.run_once())
        return

    loop = asyncio.new_event_loop()
    watchdog._running = True
    try:
        loop.run_until_complete(watchdog._loop())
    except KeyboardInterrupt:
        watchdog.stop()
        logger.info("Watchdog stopped")


if __name__ == "__main__":
    main()
