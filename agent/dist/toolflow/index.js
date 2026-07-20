import Anthropic from "@anthropic-ai/sdk";
import { Debug } from "../util/debug";
/**
 * ToolFlow Router - Uses a cheap model to select relevant tools
 *
 * This is SEPARATE from CascadeFlow:
 * - ToolFlow: Decides WHICH TOOLS are needed for a request
 * - CascadeFlow: Decides WHICH MODEL to use (cost optimization)
 *
 * Flow:
 * 1. User prompt -> ToolFlow (Haiku) -> Selected tools
 * 2. User prompt + selected tools -> CascadeFlow -> Selected model
 * 3. Execute with selected tools on selected model
 */
// Router model - cheap and fast for tool selection
const ROUTER_MODEL = "claude-3-5-haiku-20241022";
const ROUTER_PROMPT = `You are a tool selection router. Given a user's request and a list of available tools, determine which tools are needed to fulfill the request.

IMPORTANT: Respond ONLY with a JSON object containing the tool names needed. No explanation, no markdown, just JSON.

Format:
{"tools": ["tool_name_1", "tool_name_2"]}

If no tools are needed (just a conversation), respond:
{"tools": []}

Available tools:
{{TOOLS}}

Rules:
- Select the MINIMUM set of tools needed
- If unsure, include the tool (better to have it than not)
- For file operations, include read_file and/or write_file
- For running commands, include run_command
- For listing directories, include list_files
- For HTTP requests, include http_get
- For shell commands, include shell`;
/**
 * Build a compact tool list for the router
 */
function buildToolList(tools) {
    return tools
        .map((t) => `- ${t.name}: ${t.description}`)
        .join("\n");
}
/**
 * Parse the router's response to extract tool names
 */
function parseRouterResponse(response) {
    try {
        // Try to find JSON in the response
        const jsonMatch = response.match(/\{[\s\S]*?"tools"[\s\S]*?\}/);
        if (!jsonMatch)
            return [];
        const parsed = JSON.parse(jsonMatch[0]);
        if (Array.isArray(parsed.tools)) {
            return parsed.tools.filter((t) => typeof t === "string");
        }
        return [];
    }
    catch {
        return [];
    }
}
/**
 * Route a user prompt to select relevant tools
 *
 * Uses Haiku (cheap model) to analyze the user's request and determine
 * which tools from the available set are needed.
 */
export async function routeTools(userPrompt, tools, options = {}) {
    const apiKey = process.env.ANTHROPIC_API_KEY;
    if (!apiKey) {
        throw new Error("ANTHROPIC_API_KEY environment variable is required");
    }
    const client = new Anthropic({ apiKey });
    const startTime = Date.now();
    // Build the router prompt with tool list
    const toolList = buildToolList(tools.tools);
    const systemPrompt = ROUTER_PROMPT.replace("{{TOOLS}}", toolList);
    options.onStatus?.(`ToolFlow: Selecting tools with ${ROUTER_MODEL}...`);
    if (options.debug) {
        Debug.section("TOOLFLOW ROUTER", `Selecting tools with ${ROUTER_MODEL}`);
        Debug.info("Available tools", tools.tools.map((t) => t.name).join(", "));
        Debug.prompt("SYSTEM PROMPT", ROUTER_MODEL, systemPrompt);
        Debug.prompt("USER PROMPT", ROUTER_MODEL, userPrompt);
    }
    try {
        const response = await client.messages.create({
            model: ROUTER_MODEL,
            max_tokens: 256, // Small response - just tool names
            system: systemPrompt,
            messages: [{ role: "user", content: userPrompt }],
        });
        const routerTimeMs = Date.now() - startTime;
        const responseText = response.content
            .filter((block) => block.type === "text")
            .map((block) => block.text)
            .join("\n");
        if (options.debug) {
            Debug.response("ROUTER RESPONSE", responseText, routerTimeMs);
        }
        // Parse the selected tool names
        const selectedToolNames = parseRouterResponse(responseText);
        // Map names back to tool objects
        const selectedTools = selectedToolNames
            .map((name) => tools.getByName(name))
            .filter((t) => t !== undefined);
        const needsTools = selectedTools.length > 0;
        options.onStatus?.(needsTools
            ? `ToolFlow: Selected ${selectedTools.length} tools: ${selectedTools.map((t) => t.name).join(", ")}`
            : "ToolFlow: No tools needed for this request");
        if (options.debug) {
            Debug.info("Selected tools", needsTools
                ? selectedTools.map((t) => t.name).join(", ")
                : "(none - conversation only)");
        }
        return {
            selectedTools,
            allTools: tools.tools,
            routerModel: ROUTER_MODEL,
            routerTimeMs,
            needsTools,
        };
    }
    catch (error) {
        const errorMsg = error instanceof Error ? error.message : String(error);
        options.onStatus?.(`ToolFlow error: ${errorMsg}`);
        // On error, fall back to all tools (safe default)
        return {
            selectedTools: tools.tools,
            allTools: tools.tools,
            routerModel: ROUTER_MODEL,
            routerTimeMs: Date.now() - startTime,
            needsTools: true,
            reasoning: `Router failed, using all tools: ${errorMsg}`,
        };
    }
}
/**
 * Create a filtered ToolRegistry with only the selected tools
 */
export function createFilteredRegistry(selectedTools) {
    return {
        tools: selectedTools,
        getByName(name) {
            return selectedTools.find((t) => t.name === name);
        },
        toPrompt() {
            if (selectedTools.length === 0) {
                return "No tools available.";
            }
            const toolDescriptions = selectedTools.map((tool) => {
                let desc = `- ${tool.name}: ${tool.description}\n`;
                desc += `  Platform: ${tool.platform}\n`;
                desc += `  Usage: ${tool.usage}`;
                if (tool.examples && tool.examples.length > 0) {
                    desc += `\n  Examples:\n`;
                    desc += tool.examples.map((ex) => `    - ${ex}`).join("\n");
                }
                return desc;
            });
            return `Available tools:\n\n${toolDescriptions.join("\n\n")}`;
        },
    };
}
export { ROUTER_MODEL };
