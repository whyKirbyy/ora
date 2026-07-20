import * as p from "@clack/prompts";
import path from "path";
import { fileURLToPath } from "url";
import { Auth } from "../auth";
import { loadTools } from "../tools/loader";
import { runAgent } from "../agent";
const __dirname = path.dirname(fileURLToPath(import.meta.url));
// ANSI color codes for terminal output
const colors = {
    reset: "\x1b[0m",
    dim: "\x1b[2m",
    green: "\x1b[32m",
    yellow: "\x1b[33m",
    blue: "\x1b[34m",
    magenta: "\x1b[35m",
    cyan: "\x1b[36m",
    red: "\x1b[31m",
    bold: "\x1b[1m",
};
function colorize(text, color) {
    return `${colors[color]}${text}${colors.reset}`;
}
export async function chat() {
    // Check authentication
    if (!Auth.isAuthenticated()) {
        p.log.error("ANTHROPIC_API_KEY not set. Run 'agent auth status' for help.");
        process.exit(1);
    }
    p.intro(colorize("AI Agent Chat (ToolFlow + CascadeFlow)", "bold"));
    p.log.info("Pipeline: ToolFlow (tool selection) -> CascadeFlow (model selection) -> Execute");
    p.log.info("Type 'exit' or 'quit' to end the conversation.\n");
    // Load tools from the tools directory
    const toolsDir = path.resolve(__dirname, "../../tools");
    console.log(colorize("\n[Loading tools...]", "dim"));
    let tools = await loadTools(toolsDir);
    if (tools.tools.length === 0) {
        p.log.warn("No tools loaded. Check that tools/*.json files exist.");
    }
    else {
        p.log.success(`Loaded ${tools.tools.length} tools: ${tools.tools.map((t) => t.name).join(", ")}`);
    }
    // REPL loop
    while (true) {
        const userInput = await p.text({
            message: colorize("You:", "cyan"),
            placeholder: "Type your message...",
        });
        if (p.isCancel(userInput)) {
            p.cancel("Chat ended");
            break;
        }
        const input = userInput.trim();
        if (input.toLowerCase() === "exit" || input.toLowerCase() === "quit") {
            p.outro("Goodbye!");
            break;
        }
        if (!input) {
            continue;
        }
        const startTime = Date.now();
        try {
            // Run agent with ToolFlow + CascadeFlow and status callbacks
            const result = await runAgent(input, tools, {
                debug: true,
                onStatus: (status) => {
                    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
                    // Determine status type and color
                    let statusColor = "blue";
                    let statusIcon = "●";
                    if (status.includes("ToolFlow")) {
                        if (status.includes("Selecting")) {
                            statusColor = "magenta";
                            statusIcon = "◇";
                        }
                        else if (status.includes("Selected")) {
                            statusColor = "green";
                            statusIcon = "✓";
                        }
                        else if (status.includes("No tools")) {
                            statusColor = "dim";
                            statusIcon = "○";
                        }
                    }
                    else if (status.includes("CascadeFlow")) {
                        if (status.includes("Trying")) {
                            statusColor = "cyan";
                            statusIcon = "◈";
                        }
                        else if (status.includes("Draft accepted")) {
                            statusColor = "green";
                            statusIcon = "✓";
                        }
                        else if (status.includes("Escalated")) {
                            statusColor = "yellow";
                            statusIcon = "↑";
                        }
                    }
                    else if (status.includes("Executing")) {
                        statusColor = "magenta";
                        statusIcon = "▶";
                    }
                    else if (status.includes("completed")) {
                        statusColor = "green";
                        statusIcon = "✓";
                    }
                    else if (status.includes("failed") || status.includes("Error")) {
                        statusColor = "red";
                        statusIcon = "✗";
                    }
                    console.log(colorize(`  ${statusIcon} [${elapsed}s] ${status}`, statusColor));
                },
            });
            const totalTime = ((Date.now() - startTime) / 1000).toFixed(1);
            // Display final response
            console.log(colorize("\n════════════════════════════════════════", "dim"));
            console.log(colorize("FINAL RESPONSE", "bold"));
            console.log(colorize("════════════════════════════════════════", "dim"));
            console.log(result.response);
            console.log(colorize("════════════════════════════════════════\n", "dim"));
            // Display ToolFlow info
            if (result.toolFlow) {
                console.log(colorize("ToolFlow Summary:", "magenta"));
                console.log(colorize(`  Router model: ${result.toolFlow.routerModel}`, "magenta"));
                console.log(colorize(`  Router time: ${result.toolFlow.routerTimeMs}ms`, "dim"));
                if (result.toolFlow.needsTools) {
                    console.log(colorize(`  Selected tools: ${result.toolFlow.selectedTools.map(t => t.name).join(", ")}`, "green"));
                }
                else {
                    console.log(colorize(`  No tools needed (conversation only)`, "dim"));
                }
            }
            // Display CascadeFlow info
            if (result.cascade) {
                console.log(colorize("\nCascadeFlow Summary:", "cyan"));
                console.log(colorize(`  Model used: ${result.cascade.modelUsed}`, "cyan"));
                console.log(colorize(`  Draft accepted: ${result.cascade.draftAccepted ? "Yes (cost saved!)" : "No (escalated)"}`, result.cascade.draftAccepted ? "green" : "yellow"));
                console.log(colorize(`  Total cost: $${result.cascade.totalCost.toFixed(6)}`, "dim"));
                if (result.cascade.savingsPercentage) {
                    console.log(colorize(`  Savings: ${result.cascade.savingsPercentage.toFixed(1)}%`, "green"));
                }
            }
            // Display step summary
            console.log(colorize(`\nCompleted in ${result.steps.length} steps (${totalTime}s total)`, "dim"));
            // Calculate total cost across all steps
            let totalCost = 0;
            for (let i = 0; i < result.steps.length; i++) {
                const step = result.steps[i];
                if (step.type === "tool_selection") {
                    const toolCount = step.selectedTools?.length ?? 0;
                    console.log(colorize(`  Step ${i + 1}: Tool selection (${toolCount} tools selected)`, "magenta"));
                }
                else if (step.type === "llm_call") {
                    const costStr = step.cost ? ` - $${step.cost.toFixed(6)}` : "";
                    console.log(colorize(`  Step ${i + 1}: LLM call (${step.model})${costStr}`, "blue"));
                    if (step.cost)
                        totalCost += step.cost;
                }
                else if (step.type === "tool_execution") {
                    const success = !step.output?.startsWith("Error:");
                    const icon = success ? "✓" : "✗";
                    const color = success ? "green" : "red";
                    console.log(colorize(`  Step ${i + 1}: ${icon} ${step.action?.platform} execution`, color));
                }
            }
            if (totalCost > 0) {
                console.log(colorize(`\nTotal API cost: $${totalCost.toFixed(6)}`, "dim"));
            }
            console.log("");
            // Reload tools if a new tool was created
            if (result.toolCreated) {
                console.log(colorize("[Reloading tools to include newly created tool...]", "dim"));
                tools = await loadTools(toolsDir);
                console.log(colorize(`Loaded ${tools.tools.length} tools: ${tools.tools.map((t) => t.name).join(", ")}`, "dim"));
            }
        }
        catch (error) {
            const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
            const errorMessage = error instanceof Error ? error.message : "Unknown error";
            console.log(colorize("\n════════════════════════════════════════", "red"));
            console.log(colorize("ERROR", "red"));
            console.log(colorize("════════════════════════════════════════", "red"));
            console.log(colorize(`After ${elapsed}s: ${errorMessage}`, "red"));
            console.log(colorize("════════════════════════════════════════\n", "red"));
            // Provide helpful hints for common errors
            if (errorMessage.includes("401") || errorMessage.includes("unauthorized") || errorMessage.includes("authentication")) {
                p.log.warn("Authentication error - check your ANTHROPIC_API_KEY environment variable.");
            }
            else if (errorMessage.includes("rate") || errorMessage.includes("limit")) {
                p.log.warn("Rate limit hit - wait a moment before trying again.");
            }
            else if (errorMessage.includes("timeout") || errorMessage.includes("ETIMEDOUT")) {
                p.log.warn("Request timed out - the API may be slow, try again.");
            }
            else if (errorMessage.includes("network") || errorMessage.includes("ENOTFOUND")) {
                p.log.warn("Network error - check your internet connection.");
            }
        }
    }
}
