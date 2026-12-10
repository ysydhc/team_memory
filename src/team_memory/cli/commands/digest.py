"""CLI command for human-centric knowledge digest source aggregation."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def _load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[4] / ".env",
    ]
    for env_file in candidates:
        if env_file.exists():
            load_dotenv(env_file, override=False)
            break


def cmd_digest_source(args: argparse.Namespace) -> None:
    """Export structured TeamMemory materials for human knowledge distillation."""
    from team_memory.bootstrap import _resolve_db_url
    from team_memory.config import load_settings
    from team_memory.services.analysis.knowledge_digest import collect_digest_source

    _load_dotenv_if_present()
    settings = load_settings()
    db_url = _resolve_db_url(settings)

    topics_file = Path(args.topics_file).expanduser().resolve()

    async def _run() -> dict:
        try:
            return await collect_digest_source(
                db_url,
                topics_file,
                mode=args.mode,
                since=args.since,
                topic_filter=args.topic,
                blind_spot_days=args.blind_spot_days,
                max_per_topic=args.max_per_topic,
                max_chars=args.max_chars,
            )
        finally:
            from team_memory.storage.database import close_db

            await close_db()

    try:
        payload = asyncio.run(_run())
    except Exception as exc:
        print(f"Error collecting digest source: {exc}", file=sys.stderr)
        sys.exit(1)

    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized, encoding="utf-8")
        summary = payload.get("stats_summary") or {}
        print(
            f"Exported digest source ({args.mode}) to {out_path} | "
            f"candidates={summary.get('total_candidates_scanned', 0)} "
            f"routed={summary.get('routed_by_topic', {})} "
            f"unassigned={summary.get('unassigned_count', 0)} "
            f"emerging={summary.get('emerging_cluster_count', 0)}"
        )
    else:
        print(serialized)
