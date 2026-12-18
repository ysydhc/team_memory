import type { PluginServerContext } from "@getpaseo/plugin/server";
import { TeamMemoryArchiveCoordinator } from "./server/archiver";

export default function contribute(server: PluginServerContext) {
  const coordinator = new TeamMemoryArchiveCoordinator();

  const stopTurnAfter = server.addHook("agent.turn.after", async ({ agent, outcome }, { paseo }) => {
    if (agent.background || agent.parentAgentId || outcome.kind !== "completed") return;
    await coordinator.captureWarmSnapshot(paseo, agent);
  });

  const stopCloseAfter = server.addHook("agent.close.after", async ({ agent }, { paseo }) => {
    if (agent.background || agent.parentAgentId) return;
    await coordinator.captureWarmSnapshot(paseo, agent);
  });

  const stopAgentArchive = server.addHook(
    "agent.archive.after",
    async ({ agent, archivedAt }, { paseo }) => {
      await coordinator.handleAgentArchived(paseo, agent, archivedAt);
    },
  );

  const stopWorkspaceArchive = server.addHook(
    "workspace.archive.after",
    async ({ workspace }, { paseo }) => {
      await coordinator.handleWorkspaceArchived(paseo, workspace);
    },
  );

  return () => {
    stopTurnAfter();
    stopCloseAfter();
    stopAgentArchive();
    stopWorkspaceArchive();
    coordinator.dispose();
  };
}
