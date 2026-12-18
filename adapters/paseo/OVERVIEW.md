# TeamMemory auto archive

Automatically sends archived Paseo agent conversations to a local TeamMemory daemon so valuable sessions are distilled into reusable experiences and structured session archives.

## How it works

1. Keeps an in-memory warm snapshot of top-level agent timelines after completed turns and session close events so worktree-backed sessions remain readable even if the worktree directory is removed during workspace archiving.
2. Listens to `agent.archive.after` and `workspace.archive.after` lifecycle hooks without blocking Paseo archive operations.
3. Skips background helper agents, side-chat temporary threads, subagents, and untrusted workspaces.
4. Forwards conversation turns, tool execution summaries, and repository paths to the local TeamMemory daemon `POST /hooks/archive` endpoint, which deduplicates by content hash, queues experience refinement, and upserts session archives.

## Setup

Requires a running local TeamMemory daemon (`127.0.0.1:3901` by default, or configured via `TM_DAEMON_URL` or `~/.config/tm/config.toml`) on macOS or Linux with Paseo `>=0.21.5`.

## Data and permissions

Reads top-level agent metadata, workspace paths, and conversation timelines from the local Paseo daemon and sends them over loopback HTTP to the local TeamMemory daemon on the same machine. No external third-party endpoints are contacted directly by this plugin.
