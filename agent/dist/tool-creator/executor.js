/**
 * TypeScript Executor - Runs generated TypeScript tools
 *
 * Uses tsx to execute TypeScript directly without compilation
 */
import { spawn } from "child_process";
import * as path from "path";
const EXECUTION_TIMEOUT = 30_000; // 30 seconds
const MAX_OUTPUT_LENGTH = 10_000; // 10KB output limit
/**
 * Execute a TypeScript file with given arguments
 */
export async function executeTypeScript(filePath, args = [], options = {}) {
    const timeout = options.timeout ?? EXECUTION_TIMEOUT;
    const cwd = options.cwd ?? path.dirname(filePath);
    return new Promise((resolve) => {
        let output = "";
        let errorOutput = "";
        let timedOut = false;
        // Use npx tsx to run TypeScript directly
        const proc = spawn("npx", ["tsx", filePath, ...args], {
            cwd,
            shell: true,
            stdio: ["ignore", "pipe", "pipe"],
            env: {
                ...process.env,
                NODE_ENV: "production",
            },
        });
        const timeoutTimer = setTimeout(() => {
            timedOut = true;
            proc.kill("SIGTERM");
            setTimeout(() => {
                if (!proc.killed) {
                    proc.kill("SIGKILL");
                }
            }, 1000);
        }, timeout);
        proc.stdout?.on("data", (chunk) => {
            output += chunk.toString();
            if (output.length > MAX_OUTPUT_LENGTH) {
                output = output.slice(0, MAX_OUTPUT_LENGTH) + "\n...(truncated)";
                proc.kill("SIGTERM");
            }
        });
        proc.stderr?.on("data", (chunk) => {
            errorOutput += chunk.toString();
            if (errorOutput.length > MAX_OUTPUT_LENGTH) {
                errorOutput = errorOutput.slice(0, MAX_OUTPUT_LENGTH) + "\n...(truncated)";
            }
        });
        proc.on("error", (error) => {
            clearTimeout(timeoutTimer);
            resolve({
                success: false,
                error: `Failed to execute: ${error.message}`,
                output: output || undefined,
            });
        });
        proc.on("exit", (code) => {
            clearTimeout(timeoutTimer);
            if (timedOut) {
                resolve({
                    success: false,
                    error: `Execution timed out after ${timeout}ms`,
                    output: output || undefined,
                    exitCode: code ?? -1,
                });
                return;
            }
            if (code === 0) {
                resolve({
                    success: true,
                    output: output.trim(),
                    exitCode: 0,
                });
            }
            else {
                resolve({
                    success: false,
                    error: errorOutput || `Process exited with code ${code}`,
                    output: output || undefined,
                    exitCode: code ?? -1,
                });
            }
        });
    });
}
/**
 * Test if a TypeScript file is syntactically valid
 */
export async function validateTypeScript(filePath) {
    return new Promise((resolve) => {
        // Use tsc to check the file without emitting
        const proc = spawn("npx", ["tsc", "--noEmit", "--skipLibCheck", filePath], {
            shell: true,
            stdio: ["ignore", "pipe", "pipe"],
        });
        let output = "";
        proc.stdout?.on("data", (chunk) => {
            output += chunk.toString();
        });
        proc.stderr?.on("data", (chunk) => {
            output += chunk.toString();
        });
        proc.on("exit", (code) => {
            if (code === 0) {
                resolve({ valid: true });
            }
            else {
                resolve({
                    valid: false,
                    errors: output.trim() || "Unknown TypeScript error",
                });
            }
        });
        proc.on("error", (error) => {
            resolve({
                valid: false,
                errors: `Failed to run TypeScript check: ${error.message}`,
            });
        });
    });
}
