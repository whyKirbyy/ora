import { exec } from "child_process";
import { promisify } from "util";
import { ShellAction, PlatformResult } from "./types";

const execAsync = promisify(exec);

/**
 * Execute a shell command
 */
export async function executeShell(action: ShellAction): Promise<PlatformResult> {
  try {
    const { stdout, stderr } = await execAsync(action.command, {
      timeout: 30000, // 30 second timeout
      maxBuffer: 1024 * 1024, // 1MB buffer
    });

    const output = stdout + (stderr ? `\n[stderr]: ${stderr}` : "");

    return {
      success: true,
      output: output.trim(),
    };
  } catch (error) {
    const err = error as Error & { stdout?: string; stderr?: string };
    return {
      success: false,
      output: err.stdout || "",
      error: err.message || "Command failed",
    };
  }
}
