import { CascadeAgent } from "@cascadeflow/core";
import Anthropic from "@anthropic-ai/sdk";
import { executePlatform, parsePlatformAction } from "../platforms";
import { Debug } from "../util/debug";
import { routeTools, createFilteredRegistry } from "@toolflow/core";
import { SessionStore } from "../session";
import { createTool } from "../tool-creator";
// Compressed system prompt - tool-specific instructions are in tool JSON files
const SYSTEM_PROMPT = `You are an AI assistant that helps users with tasks using available tools.

TOOL OUTPUT FORMAT:
Output JSON objects for tools. Do NOT wrap in markdown code blocks.
You can output MULTIPLE tool calls in one response - they will ALL be executed in parallel.

Shell: {"platform": "shell", "command": "..."}
HTTP: {"platform": "http", "method": "GET", "url": "..."}
Web Search: {"platform": "websearch", "query": "..."}
Web Fetch: {"platform": "webfetch", "url": "https://example.com", "format": "markdown"}
Generated Tool: {"platform": "generated", "tool": "tool_name", "param1": "value1", "param2": "value2"}

MULTIPLE CALLS EXAMPLE:
To count letters in multiple words, output multiple JSON objects:
{"platform": "generated", "tool": "count_character", "text": "strawberry", "char": "r"}
{"platform": "generated", "tool": "count_character", "text": "banana", "char": "a"}

CRITICAL RULES:
- You CAN call the same tool multiple times with different parameters
- Always quote paths with spaces: cd "/path/with spaces"
- AFTER receiving tool results: Do NOT output any JSON tool calls. Simply analyze the results and respond to the user in plain text.
- Only output tool JSON when you need NEW information. Never repeat a tool call with the same parameters.
- If no tool needed, respond directly in plain text.
- For generated tools, use the exact parameter names shown in the tool description.`;
/**
 * Build the system prompt with available tools
 */
function buildSystemPrompt(tools) {
    if (tools.tools.length === 0) {
        return SYSTEM_PROMPT + "\n\nNo tools available.";
    }
    return `${SYSTEM_PROMPT}

${tools.toPrompt()}`;
}
/**
 * Extract ALL JSON actions from the LLM response (batch execution)
 * This allows executing multiple tool calls from a single response
 */
function extractAllActions(text) {
    const actions = [];
    // Find all JSON objects by tracking brace depth
    // This handles nested arrays like {"args": ["a", "b"]}
    let i = 0;
    while (i < text.length) {
        if (text[i] === '{') {
            let depth = 1;
            let start = i;
            i++;
            while (i < text.length && depth > 0) {
                if (text[i] === '{')
                    depth++;
                else if (text[i] === '}')
                    depth--;
                else if (text[i] === '"') {
                    // Skip string content (handle escaped quotes)
                    i++;
                    while (i < text.length && text[i] !== '"') {
                        if (text[i] === '\\')
                            i++; // Skip escaped char
                        i++;
                    }
                }
                i++;
            }
            const jsonStr = text.slice(start, i);
            // Only try to parse if it contains "platform"
            if (jsonStr.includes('"platform"')) {
                try {
                    const parsed = JSON.parse(jsonStr);
                    const action = parsePlatformAction(parsed);
                    if (action) {
                        actions.push(action);
                    }
                }
                catch {
                    // Skip invalid JSON
                }
            }
        }
        else {
            i++;
        }
    }
    return actions;
}
/**
 * Create CascadeAgent with Anthropic models
 * Uses Haiku (cheap) → Sonnet (expensive) cascade
 *
 * Quality settings optimized for CASCADE mode:
 * - Lower thresholds to accept more Haiku drafts
 * - Adaptive thresholds by query complexity
 * - Alignment scoring disabled for tool-based flows
 */
function createCascadeAgent() {
    const models = [
        // Cheap model first (draft)
        {
            name: "claude-3-5-haiku-20241022",
            provider: "anthropic",
            cost: 0.0008, // $0.80 per 1M tokens
        },
        // Expensive model (verifier)
        {
            name: "claude-sonnet-4-20250514",
            provider: "anthropic",
            cost: 0.003, // $3 per 1M tokens
        },
    ];
    return new CascadeAgent({
        models,
        quality: {
            // CASCADE-OPTIMIZED thresholds (from QualityConfigFactory.forCascade)
            threshold: 0.35, // Very permissive base threshold
            confidenceThresholds: {
                trivial: 0.25, // High acceptance for simple queries
                simple: 0.30,
                moderate: 0.35,
                hard: 0.45,
                expert: 0.55,
            },
            requireMinimumTokens: 3,
            enableAdaptive: true,
            // Disable strict alignment scoring for tool-based responses
            minAlignmentScore: 0.05,
            useAlignmentScoring: false, // Tool responses don't need alignment checks
        },
    });
}
/**
 * Direct Haiku call for tool iterations
 * Bypasses CascadeFlow quality validation which doesn't make sense for tool calls
 */
async function callHaikuDirect(systemPrompt, userPrompt) {
    const client = new Anthropic();
    const response = await client.messages.create({
        model: "claude-3-5-haiku-20241022",
        max_tokens: 4096,
        system: systemPrompt,
        messages: [{ role: "user", content: userPrompt }],
    });
    // Extract text content
    const content = response.content
        .filter((block) => block.type === "text")
        .map((block) => block.text)
        .join("");
    // Estimate cost (Haiku: $0.25/1M input, $1.25/1M output)
    const inputCost = (response.usage.input_tokens / 1_000_000) * 0.25;
    const outputCost = (response.usage.output_tokens / 1_000_000) * 1.25;
    return {
        content,
        model: "claude-3-5-haiku-20241022",
        cost: inputCost + outputCost,
    };
}
/**
 * Convert session messages to a prompt string for the LLM
 */
function buildConversationPrompt(messages, currentPrompt) {
    if (messages.length === 0) {
        return currentPrompt;
    }
    // Build conversation history from stored messages
    const history = messages.map(msg => {
        const role = msg.role === "user" ? "User" : "Assistant";
        return `${role}: ${msg.content}`;
    }).join("\n\n");
    return `${history}\n\nUser: ${currentPrompt}`;
}
/**
 * Run the agent with a user prompt
 *
 * Flow:
 * 1. ToolFlow (Haiku) → Decides WHICH TOOLS are needed
 * 2. CascadeFlow → Decides WHICH MODEL to use (cost optimization)
 * 3. Execute → Call the model with selected tools (batch execution)
 *
 * Conversation memory is maintained across calls via SessionStore.
 */
export async function runAgent(userPrompt, tools, options = {}) {
    const apiKey = process.env.ANTHROPIC_API_KEY;
    if (!apiKey) {
        throw new Error("ANTHROPIC_API_KEY environment variable is required");
    }
    const useToolFlow = options.useToolFlow !== false; // default true
    const useCascade = options.useCascade !== false; // default true
    const steps = [];
    let toolFlowResult;
    let lastCascadeResult;
    // Get or create session for conversation memory
    const session = SessionStore.getOrCreate();
    // Store user message in session
    SessionStore.addMessage("user", userPrompt);
    if (options.debug) {
        Debug.section("AGENT PIPELINE", "ToolFlow → CascadeFlow → Execute");
        if (session.messages.length > 1) {
            Debug.info("Conversation history", `${session.messages.length - 1} previous messages`);
        }
    }
    // =========================================================================
    // STEP 1: ToolFlow - Select which tools are needed
    // =========================================================================
    let activeTools;
    if (useToolFlow && tools.tools.length > 0) {
        if (options.debug) {
            Debug.section("STEP 1: TOOLFLOW", "Selecting relevant tools with Haiku");
        }
        toolFlowResult = await routeTools(userPrompt, tools, {
            debug: options.debug,
            onStatus: options.onStatus,
        });
        // Create a filtered registry with only selected tools
        // Cast to agent's ToolRegistry type (toolflow uses a more generic Tool type)
        activeTools = createFilteredRegistry(toolFlowResult.selectedTools);
        steps.push({
            type: "tool_selection",
            input: userPrompt,
            output: toolFlowResult.needsTools
                ? `Selected: ${toolFlowResult.selectedTools.map(t => t.name).join(", ")}`
                : "No tools needed",
            model: toolFlowResult.routerModel,
            selectedTools: toolFlowResult.selectedTools.map(t => t.name),
        });
        if (options.debug) {
            Debug.info("Tools selected", toolFlowResult.needsTools
                ? toolFlowResult.selectedTools.map(t => t.name).join(", ")
                : "(none)");
            Debug.info("Router time", `${toolFlowResult.routerTimeMs}ms`);
        }
    }
    else {
        // Skip ToolFlow - use all tools
        activeTools = tools;
        if (options.debug && tools.tools.length > 0) {
            Debug.info("ToolFlow", "Skipped (using all tools)");
        }
    }
    // =========================================================================
    // STEP 1.5: Tool Creator - Create a new tool if requested
    // =========================================================================
    if (toolFlowResult?.createTool && toolFlowResult.taskDescription) {
        if (options.debug) {
            Debug.section("STEP 1.5: TOOL CREATOR", "Creating new TypeScript tool");
            Debug.info("Task", toolFlowResult.taskDescription);
        }
        options.onStatus?.(`Tool Creator: Creating tool for "${toolFlowResult.taskDescription}"...`);
        const creationResult = await createTool(toolFlowResult.taskDescription, {
            debug: options.debug,
            onStatus: options.onStatus,
            userPrompt,
        });
        if (creationResult.success && creationResult.tool && creationResult.executionResult) {
            // Tool was created and tested successfully - return the result directly
            const response = `I created a tool called "${creationResult.tool.name}" to solve this task.\n\n**Result:** ${creationResult.executionResult.output}\n\n**Tool saved to:** ${creationResult.implementationPath}`;
            SessionStore.addMessage("assistant", response);
            steps.push({
                type: "tool_execution",
                action: { platform: "tool_creator" },
                output: response,
            });
            if (options.debug) {
                Debug.info("Tool created", creationResult.tool.name);
                Debug.info("Result", creationResult.executionResult.output ?? "");
                Debug.info("Iterations", `${creationResult.iterations}`);
            }
            return {
                response,
                steps,
                toolFlow: toolFlowResult,
                toolCreated: true, // Signal to caller to reload tools
            };
        }
        else {
            // Tool creation failed - fall back to normal flow
            options.onStatus?.(`Tool Creator failed: ${creationResult.error}. Falling back to normal flow.`);
            if (options.debug) {
                Debug.info("Tool creation failed", creationResult.error ?? "Unknown error");
                Debug.info("Falling back", "Normal agent flow");
            }
        }
    }
    // =========================================================================
    // STEP 2 & 3: CascadeFlow + Execute (with batch tool execution)
    // =========================================================================
    const systemPrompt = buildSystemPrompt(activeTools);
    // Create CascadeAgent for intelligent model routing
    const cascadeAgent = useCascade ? createCascadeAgent() : null;
    // Track tool results within this turn
    const turnHistory = [];
    const maxIterations = 10;
    let iteration = 0;
    if (options.debug) {
        Debug.section("STEP 2: EXECUTE", "Haiku (tools) → CascadeFlow (final response)");
        Debug.prompt("SYSTEM PROMPT", "agent", systemPrompt);
    }
    while (iteration < maxIterations) {
        iteration++;
        // Build prompt with full conversation history + current turn's tool results
        const conversationPrompt = buildConversationPrompt(session.messages.slice(0, -1), // All messages except the current user message
        userPrompt);
        // Add current turn's tool results if any
        // IMPORTANT: When tool results are present, explicitly tell model not to call tools again
        const fullPrompt = turnHistory.length > 0
            ? `${conversationPrompt}\n\n${turnHistory.join("\n\n")}\n\n[INSTRUCTION: Tool results received above. Now respond to the user in plain text. Do NOT output any JSON tool calls.]`
            : conversationPrompt;
        // Determine if this is a tool-calling iteration or final response iteration
        // Use Haiku directly for tool calls (no quality validation needed)
        // Use CascadeFlow for final responses (quality validation matters)
        //
        // Cases:
        // 1. ToolFlow said NO tools needed → go straight to CascadeFlow
        // 2. First iteration AND tools are available → use Haiku for tool selection
        // 3. After tool results → use CascadeFlow for final response
        const toolsNeeded = toolFlowResult?.needsTools ?? true; // default true if ToolFlow skipped
        const isToolIteration = turnHistory.length === 0 && toolsNeeded && activeTools.tools.length > 0;
        let assistantMessage;
        let modelUsed;
        let stepCost;
        if (isToolIteration) {
            // TOOL ITERATION: Use Haiku directly (skip CascadeFlow quality validation)
            // Tool calls don't need quality validation - they're just JSON
            if (options.debug) {
                Debug.step(iteration, "Haiku Direct (Tool Selection)");
                Debug.prompt("USER MESSAGE", "haiku", userPrompt);
            }
            options.onStatus?.(`Haiku: Selecting tools (iteration ${iteration})...`);
            try {
                const haikuResult = await callHaikuDirect(systemPrompt, fullPrompt);
                assistantMessage = haikuResult.content;
                modelUsed = haikuResult.model;
                stepCost = haikuResult.cost;
                options.onStatus?.(`Haiku: Response received`);
                if (options.debug) {
                    Debug.response("HAIKU RESPONSE", assistantMessage);
                    Debug.info("Model used", modelUsed);
                    Debug.info("Cost", `$${stepCost.toFixed(6)}`);
                }
            }
            catch (error) {
                const errorMsg = error instanceof Error ? error.message : String(error);
                options.onStatus?.(`Haiku Error: ${errorMsg}`);
                throw error;
            }
        }
        else {
            // FINAL RESPONSE ITERATION: Use CascadeFlow for quality-validated response
            // This happens when:
            // - ToolFlow said no tools needed (direct answer)
            // - OR we have tool results and need to generate final answer
            const reason = turnHistory.length > 0 ? "after tool results" : "no tools needed";
            if (options.debug) {
                Debug.step(iteration, `CascadeFlow (${reason})`);
                Debug.prompt("USER MESSAGE", "cascade", turnHistory.length > 0 ? "Tool results provided" : userPrompt);
            }
            options.onStatus?.(`CascadeFlow: Generating response (${reason})...`);
            try {
                if (cascadeAgent) {
                    const cascadeResult = await cascadeAgent.run(fullPrompt, {
                        systemPrompt,
                        maxTokens: 4096,
                    });
                    lastCascadeResult = cascadeResult;
                    assistantMessage = cascadeResult.content;
                    modelUsed = cascadeResult.modelUsed;
                    stepCost = cascadeResult.totalCost;
                    if (cascadeResult.draftAccepted) {
                        options.onStatus?.(`CascadeFlow: Draft accepted (${modelUsed}) - saved ${cascadeResult.savingsPercentage?.toFixed(1) ?? 0}%`);
                    }
                    else {
                        options.onStatus?.(`CascadeFlow: Escalated to ${modelUsed}`);
                    }
                    if (options.debug) {
                        Debug.response("CASCADEFLOW RESPONSE", assistantMessage);
                        Debug.info("Model used", modelUsed);
                        Debug.info("Draft accepted", cascadeResult.draftAccepted ? "Yes (cost saved!)" : "No (escalated)");
                        Debug.info("Total cost", `$${stepCost.toFixed(6)}`);
                        if (cascadeResult.savingsPercentage) {
                            Debug.info("Savings", `${cascadeResult.savingsPercentage.toFixed(1)}%`);
                        }
                    }
                }
                else {
                    throw new Error("CascadeFlow is required but was disabled");
                }
            }
            catch (error) {
                const errorMsg = error instanceof Error ? error.message : String(error);
                options.onStatus?.(`CascadeFlow Error: ${errorMsg}`);
                throw error;
            }
        }
        steps.push({
            type: "llm_call",
            input: iteration === 1 ? userPrompt : "Tool results",
            output: assistantMessage,
            model: modelUsed,
            cost: stepCost,
        });
        // Extract ALL actions from the response (batch execution)
        const actions = extractAllActions(assistantMessage);
        if (actions.length === 0) {
            // No actions found, this is the final response
            // Store assistant response in session
            SessionStore.addMessage("assistant", assistantMessage);
            return {
                response: assistantMessage,
                steps,
                toolFlow: toolFlowResult,
                cascade: lastCascadeResult
            };
        }
        if (options.debug) {
            Debug.info("Actions found", `${actions.length} tool calls to execute`);
        }
        // Execute ALL actions in batch
        const toolResults = [];
        for (const action of actions) {
            if (options.debug) {
                Debug.action(action.platform, action);
            }
            // Notify executing action
            options.onStatus?.(`Executing ${action.platform} action...`);
            // Execute the action
            const result = await executePlatform(action);
            if (result.success) {
                options.onStatus?.(`${action.platform} action completed successfully`);
            }
            else {
                options.onStatus?.(`${action.platform} action failed: ${result.error}`);
            }
            steps.push({
                type: "tool_execution",
                action,
                output: result.success ? result.output : `Error: ${result.error}`,
            });
            if (options.debug) {
                Debug.result(result.success, result.output || "", result.error);
            }
            // Collect result for batch response
            const actionDesc = action.platform === "shell"
                ? `Command: ${action.command}`
                : action.platform === "websearch"
                    ? `Query: ${action.query}`
                    : `${action.platform} request`;
            toolResults.push(`[${actionDesc}]\n${result.success ? result.output : `Error: ${result.error}`}`);
        }
        // Add all tool results to turn history as a single block
        turnHistory.push(`Assistant: ${assistantMessage}`);
        turnHistory.push(`Tool results (${actions.length} executed):\n${toolResults.join("\n\n---\n\n")}`);
    }
    // Store timeout message in session
    const timeoutMsg = "Max iterations reached. Please try a simpler request.";
    SessionStore.addMessage("assistant", timeoutMsg);
    return {
        response: timeoutMsg,
        steps,
        toolFlow: toolFlowResult,
        cascade: lastCascadeResult,
    };
}
