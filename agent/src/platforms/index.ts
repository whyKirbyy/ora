import { PlatformAction, PlatformResult, PlatformActionSchema } from "./types";
import { executeShell } from "./shell";
import { executeHttp } from "./http";
import { executeWebSearch } from "./websearch";
import { executeWebFetch } from "./webfetch";
import { executeGenerated } from "./generated";
import { executeFilesystem } from "./filesystem";

export * from "./types";

/**
 * Execute a platform action
 */
export async function executePlatform(action: PlatformAction): Promise<PlatformResult> {
  switch (action.platform) {
    case "shell":
      return executeShell(action);
    case "http":
      return executeHttp(action);
    case "websearch":
      return executeWebSearch(action);
    case "webfetch":
      return executeWebFetch(action);
    case "generated":
      return executeGenerated(action);
    case "filesystem":
      return executeFilesystem(action);
    default:
      return {
        success: false,
        output: "",
        error: `Unknown platform: ${(action as PlatformAction).platform}`,
      };
  }
}

/**
 * Parse and validate a platform action from unknown input
 */
export function parsePlatformAction(input: unknown): PlatformAction | null {
  const result = PlatformActionSchema.safeParse(input);
  if (result.success) {
    return result.data;
  }
  return null;
}
