import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import type {
  PluginHandlerContext,
  PluginHookAgent,
  PluginHookWorkspace,
} from "@getpaseo/plugin/server";

type PaseoApi = PluginHandlerContext["paseo"];

export interface ArchiveMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ToolObservation {
  tool_name: string;
  command_summary: string;
  target_files: string[];
  exit_code: number | null;
  error_excerpt: string;
  succeeded: boolean;
}

interface WarmAgentSnapshot {
  agentId: string;
  workspaceId: string | null;
  title: string;
  cwd: string;
  repoRoot: string;
  provider: string;
  messages: ArchiveMessage[];
  toolObservations: ToolObservation[];
  skip: boolean;
  updatedAt: number;
}

const MAX_WARM_SNAPSHOTS = 60;
const MAX_DISPATCHED = 200;
const MAX_TIMELINE_PAGES = 20;
const TIMELINE_PAGE_LIMIT = 200;
const HTTP_TIMEOUT_MS = 15_000;

let cachedDaemonUrl: string | null = null;

async function resolveDaemonUrl(): Promise<string> {
  if (process.env.TM_DAEMON_URL?.trim()) {
    return process.env.TM_DAEMON_URL.trim().replace(/\/+$/, "");
  }
  if (cachedDaemonUrl) return cachedDaemonUrl;

  let host = "127.0.0.1";
  let port = 3901;
  try {
    const raw = await readFile(join(homedir(), ".config", "tm", "config.toml"), "utf8");
    const daemonSection = raw.match(/\[daemon\]([\s\S]*?)(?:\n\[|$)/);
    if (daemonSection?.[1]) {
      const hostMatch = daemonSection[1].match(/^\s*host\s*=\s*"([^"]+)"/m);
      const portMatch = daemonSection[1].match(/^\s*port\s*=\s*(\d+)/m);
      if (hostMatch?.[1]) host = hostMatch[1].trim();
      if (portMatch?.[1]) port = Number(portMatch[1]);
    }
  } catch {
    // Default 127.0.0.1:3901 applies when config.toml is absent or has no [daemon] section.
  }

  cachedDaemonUrl = `http://${host}:${port}`;
  return cachedDaemonUrl;
}

function shouldSkipAgent(
  agent: {
    background?: boolean;
    parentAgentId?: string | null;
    title?: string | null;
  },
  labels?: Record<string, string>,
): boolean {
  if (agent.background) return true;
  if (agent.parentAgentId) return true;
  if (labels?.btw === "side-question" || labels?.["paseo.parent-agent-id"]) return true;
  const title = (agent.title ?? "").trim();
  if (title.startsWith("[btw]")) return true;
  return false;
}

function extractRepoRoot(projectPlacement: unknown): string {
  if (!projectPlacement || typeof projectPlacement !== "object") return "";
  const rec = projectPlacement as Record<string, unknown>;
  for (const key of ["repoRoot", "directory", "root", "path"]) {
    const val = rec[key];
    if (typeof val === "string" && val.trim()) return val.trim();
  }
  return "";
}

function extractTimelineArtifacts(entries: readonly { item: unknown }[]): {
  messages: ArchiveMessage[];
  toolObservations: ToolObservation[];
} {
  const messages: ArchiveMessage[] = [];
  const toolObservations: ToolObservation[] = [];

  for (const entry of entries) {
    const item = entry.item as Record<string, unknown> | null | undefined;
    if (!item || typeof item.type !== "string") continue;

    if (item.type === "user_message" && typeof item.text === "string") {
      const content = item.text.trim();
      if (content) {
        const last = messages[messages.length - 1];
        if (last && last.role === "user") {
          last.content = `${last.content}\n\n${content}`;
        } else {
          messages.push({ role: "user", content });
        }
      }
      continue;
    }

    if (item.type === "assistant_message" && typeof item.text === "string") {
      const content = item.text.trim();
      if (content) {
        const last = messages[messages.length - 1];
        if (last && last.role === "assistant") {
          last.content = `${last.content}\n\n${content}`;
        } else {
          messages.push({ role: "assistant", content });
        }
      }
      continue;
    }

    if (item.type === "tool_call" && typeof item.name === "string") {
      const status = typeof item.status === "string" ? item.status : "completed";
      if (status === "running" || status === "canceled") continue;
      const detail = (item.detail ?? {}) as Record<string, unknown>;
      const detailType = typeof detail.type === "string" ? detail.type : "";
      let commandSummary = "";
      let targetFiles: string[] = [];
      let exitCode: number | null = null;
      let errorExcerpt = "";

      if (detailType === "shell") {
        commandSummary = typeof detail.command === "string" ? detail.command.slice(0, 300) : "";
        exitCode = typeof detail.exitCode === "number" ? detail.exitCode : null;
        if (status === "failed") {
          errorExcerpt = String(detail.output ?? item.error ?? "").slice(0, 400);
        }
      } else if (detailType === "edit" || detailType === "write" || detailType === "read") {
        if (typeof detail.filePath === "string" && detail.filePath.trim()) {
          targetFiles = [detail.filePath.trim()];
        }
      } else if (detailType === "search") {
        commandSummary = typeof detail.query === "string" ? detail.query.slice(0, 200) : "";
        if (Array.isArray(detail.filePaths)) {
          targetFiles = detail.filePaths
            .filter((p): p is string => typeof p === "string" && p.trim().length > 0)
            .slice(0, 8);
        }
      }

      if (status === "failed" && !errorExcerpt && item.error) {
        errorExcerpt = String(item.error).slice(0, 400);
      }

      if (detailType !== "read" || status === "failed") {
        toolObservations.push({
          tool_name: item.name,
          command_summary: commandSummary,
          target_files: targetFiles,
          exit_code: exitCode,
          error_excerpt: errorExcerpt,
          succeeded: status !== "failed",
        });
      }
    }
  }

  return { messages, toolObservations };
}

async function fetchFullTimeline(paseo: PaseoApi, agentId: string): Promise<{
  messages: ArchiveMessage[];
  toolObservations: ToolObservation[];
}> {
  const handle = paseo.agents.ref(agentId);
  const allEntries: { item: unknown }[] = [];

  try {
    type TimelinePage = Awaited<ReturnType<typeof handle.timeline.refetch>>;
    let cursor: TimelinePage["endCursor"] = null;
    for (let pageIdx = 0; pageIdx < MAX_TIMELINE_PAGES; pageIdx += 1) {
      const page: TimelinePage = await handle.timeline.refetch({
        direction: "after",
        limit: TIMELINE_PAGE_LIMIT,
        projection: "projected",
        ...(cursor ? { cursor } : {}),
      });
      if (page.error) break;
      if (page.entries.length > 0) {
        allEntries.push(...page.entries);
      }
      if (!page.hasNewer || !page.endCursor) break;
      if (cursor && page.endCursor.epoch === cursor.epoch && page.endCursor.seq <= cursor.seq) {
        break;
      }
      cursor = page.endCursor;
    }
  } catch {
    // Fall back to tail refetch below if projected forward paging is unavailable.
  }

  if (allEntries.length === 0) {
    try {
      const tailPage = await handle.timeline.refetch({
        direction: "tail",
        limit: TIMELINE_PAGE_LIMIT,
      });
      if (!tailPage.error && tailPage.entries.length > 0) {
        allEntries.push(...tailPage.entries);
      }
    } catch {
      // Caller will fall back to warm snapshot if available.
    }
  }

  return extractTimelineArtifacts(allEntries);
}

export class TeamMemoryArchiveCoordinator {
  private readonly warmSnapshots = new Map<string, WarmAgentSnapshot>();
  private readonly workspaceAgents = new Map<string, Set<string>>();
  private readonly dispatchedSignatures = new Map<string, string>();
  private readonly inFlight = new Set<string>();

  private trackWorkspaceAgent(workspaceId: string | null | undefined, agentId: string): void {
    if (!workspaceId) return;
    let set = this.workspaceAgents.get(workspaceId);
    if (!set) {
      set = new Set<string>();
      this.workspaceAgents.set(workspaceId, set);
    }
    set.add(agentId);
  }

  private setWarmSnapshot(snap: WarmAgentSnapshot): void {
    this.warmSnapshots.delete(snap.agentId);
    this.warmSnapshots.set(snap.agentId, snap);
    while (this.warmSnapshots.size > MAX_WARM_SNAPSHOTS) {
      const oldestKey = this.warmSnapshots.keys().next().value;
      if (!oldestKey) break;
      this.warmSnapshots.delete(oldestKey);
    }
  }

  private recordDispatched(agentId: string, signature: string): void {
    this.dispatchedSignatures.delete(agentId);
    this.dispatchedSignatures.set(agentId, signature);
    while (this.dispatchedSignatures.size > MAX_DISPATCHED) {
      const oldestKey = this.dispatchedSignatures.keys().next().value;
      if (!oldestKey) break;
      this.dispatchedSignatures.delete(oldestKey);
    }
  }

  async captureWarmSnapshot(paseo: PaseoApi, agent: PluginHookAgent): Promise<void> {
    if (shouldSkipAgent(agent)) return;
    this.trackWorkspaceAgent(agent.workspaceId, agent.id);

    try {
      const refreshed = await paseo.agents.ref(agent.id).refresh().catch(() => null);
      const liveAgent = refreshed?.agent;
      const labels = (liveAgent as { labels?: Record<string, string> } | undefined)?.labels;
      if (shouldSkipAgent(liveAgent ?? agent, labels)) {
        this.setWarmSnapshot({
          agentId: agent.id,
          workspaceId: liveAgent?.workspaceId ?? agent.workspaceId,
          title: liveAgent?.title ?? agent.title ?? "",
          cwd: liveAgent?.cwd ?? agent.cwd,
          repoRoot: "",
          provider: liveAgent?.provider ?? agent.provider,
          messages: [],
          toolObservations: [],
          skip: true,
          updatedAt: Date.now(),
        });
        return;
      }

      const { messages, toolObservations } = await fetchFullTimeline(paseo, agent.id);
      if (messages.length === 0) return;

      const repoRoot = extractRepoRoot(refreshed?.project);
      const workspaceId = liveAgent?.workspaceId ?? agent.workspaceId;
      this.trackWorkspaceAgent(workspaceId, agent.id);

      this.setWarmSnapshot({
        agentId: agent.id,
        workspaceId,
        title: (liveAgent?.title ?? agent.title ?? "").trim(),
        cwd: liveAgent?.cwd ?? agent.cwd,
        repoRoot,
        provider: liveAgent?.provider ?? agent.provider,
        messages,
        toolObservations,
        skip: false,
        updatedAt: Date.now(),
      });
    } catch (error) {
      console.error("[tm-archive] warm snapshot failed for agent", agent.id, error);
    }
  }

  async handleAgentArchived(
    paseo: PaseoApi,
    agent: PluginHookAgent,
    archivedAt: string,
    fallbackCwd?: string,
  ): Promise<void> {
    if (shouldSkipAgent(agent)) return;
    if (this.inFlight.has(agent.id)) return;

    const cached = this.warmSnapshots.get(agent.id);
    if (cached?.skip) return;

    this.inFlight.add(agent.id);
    try {
      const refreshed = await paseo.agents.ref(agent.id).refresh().catch(() => null);
      const liveAgent = refreshed?.agent;
      const labels = (liveAgent as { labels?: Record<string, string> } | undefined)?.labels;
      if (shouldSkipAgent(liveAgent ?? agent, labels)) return;

      const fresh = await fetchFullTimeline(paseo, agent.id);
      const useCached =
        cached !== undefined && cached.messages.length > fresh.messages.length;
      const messages = useCached ? cached.messages : fresh.messages;
      const toolObservations = useCached ? cached.toolObservations : fresh.toolObservations;

      const hasUser = messages.some((m) => m.role === "user");
      const hasAssistant = messages.some((m) => m.role === "assistant");
      if (!hasUser || !hasAssistant) return;

      const lastMsg = messages[messages.length - 1];
      const signature = `${messages.length}:${lastMsg?.content.length ?? 0}:${toolObservations.length}`;
      if (this.dispatchedSignatures.get(agent.id) === signature) {
        return;
      }

      const title = (liveAgent?.title ?? agent.title ?? cached?.title ?? "").trim();
      const cwd = liveAgent?.cwd || agent.cwd || cached?.cwd || fallbackCwd || "";
      const repoRoot = extractRepoRoot(refreshed?.project) || cached?.repoRoot || "";
      const provider = liveAgent?.provider || agent.provider || cached?.provider || "";

      const daemonUrl = await resolveDaemonUrl();
      const response = await fetch(`${daemonUrl}/hooks/archive`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_id: agent.id,
          title,
          cwd,
          repo_root: repoRoot,
          workspace_roots: [repoRoot, cwd].filter(Boolean),
          source: "paseo",
          provider,
          archived_at: archivedAt,
          messages,
          tool_observations: toolObservations,
          extract_experience: true,
          create_archive: true,
        }),
        signal: AbortSignal.timeout(HTTP_TIMEOUT_MS),
      });

      if (!response.ok) {
        const errText = await response.text().catch(() => "");
        console.error(
          `[tm-archive] TM daemon returned HTTP ${response.status} for agent ${agent.id}: ${errText.slice(0, 200)}`,
        );
        return;
      }

      this.recordDispatched(agent.id, signature);
      const result = (await response.json().catch(() => ({}))) as Record<string, unknown>;
      console.log(
        `[tm-archive] archived session ${agent.id.slice(0, 8)} → status=${String(result.status ?? "ok")} project=${String(result.project ?? "")} exp=${String(result.experience_queued ?? false)} archive=${String(result.archive_queued ?? false)}`,
      );
    } catch (error) {
      console.error("[tm-archive] failed to dispatch archived agent", agent.id, error);
    } finally {
      this.inFlight.delete(agent.id);
    }
  }

  async handleWorkspaceArchived(paseo: PaseoApi, workspace: PluginHookWorkspace): Promise<void> {
    if (workspace.untrusted) return;
    const archivedAt = workspace.archivedAt ?? new Date().toISOString();
    const candidateIds = new Set<string>(this.workspaceAgents.get(workspace.id) ?? []);

    try {
      const listing = await paseo.agents.list();
      for (const entry of listing.entries) {
        if (entry.agent.workspaceId === workspace.id && !shouldSkipAgent(entry.agent)) {
          candidateIds.add(entry.agent.id);
        }
      }
    } catch {
      // Warm cache IDs still cover sessions that ran before workspace teardown.
    }

    for (const agentId of candidateIds) {
      const cached = this.warmSnapshots.get(agentId);
      const stubAgent: PluginHookAgent = {
        id: agentId,
        workspaceId: workspace.id,
        parentAgentId: null,
        provider: cached?.provider ?? "unknown",
        cwd: cached?.cwd || workspace.cwd,
        title: cached?.title || workspace.name,
        background: false,
        metadata: {},
      };
      await this.handleAgentArchived(paseo, stubAgent, archivedAt, workspace.cwd);
    }
    this.workspaceAgents.delete(workspace.id);
  }

  dispose(): void {
    this.warmSnapshots.clear();
    this.workspaceAgents.clear();
    this.inFlight.clear();
  }
}
