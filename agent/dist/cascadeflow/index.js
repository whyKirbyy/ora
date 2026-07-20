import Anthropic from "@anthropic-ai/sdk";
import { Debug } from "../util/debug";
/**
 * CascadeFlow - Uses a cheap model to analyze task complexity
 * and select the appropriate execution model.
 *
 * Flow:
 * 1. User prompt + selected tools -> Haiku analyzes complexity
 * 2. Returns recommended model based on task requirements
 *
 * Model tiers:
 * - haiku: Simple tasks, quick responses, low cost
 * - sonnet: Complex reasoning, code generation, multi-step tasks
 * - opus: Most complex tasks requiring deep reasoning (future)
 */
// Available models with their characteristics
export const MODELS = {
    router: "claude-3-5-haiku-20241022", // Always use Haiku for routing decisions
    // Execution models (ordered by capability/cost)
    haiku: {
        id: "claude-3-5-haiku-20241022",
        name: "Haiku",
        description: "Fast, efficient for simple tasks",
        costPer1kInput: 0.00025,
        costPer1kOutput: 0.00125,
    },
    sonnet: {
        id: "claude-sonnet-4-20250514",
        name: "Sonnet",
        description: "Balanced performance for complex tasks",
        costPer1kInput: 0.003,
        costPer1kOutput: 0.015,
    },
};
const CASCADE_PROMPT = `You are a task complexity analyzer. Given a user's request and the tools that will be used, determine which AI model tier should handle this task.

IMPORTANT: Respond ONLY with a JSON object. No explanation, no markdown, just JSON.

Format:
{"model": "haiku" | "sonnet", "reason": "brief reason"}

Model selection criteria:

Use "haiku" for:
- Simple file reads or listings
- Basic questions or conversations
- Single straightforward commands
- Quick lookups or status checks
- Tasks with clear, simple outputs

Use "sonnet" for:
- Code generation or modification
- Multi-step reasoning tasks
- Complex file transformations
- Tasks requiring analysis or decision-making
- Error debugging or troubleshooting
- Tasks involving multiple tools in sequence
- Creative or nuanced responses needed

Selected tools for this task:
{{TOOLS}}

Analyze the request and select the appropriate model.`;
/**
 * Build tool context for the cascade analyzer
 */
function buildToolContext(tools) {
    if (tools.length === 0) {
        return "No tools selected (conversation only)";
    }
    return tools.map((t) => `- ${t.name}: ${t.description}`).join("\n");
}
/**
 * Parse the cascade response to extract model selection
 */
function parseCascadeResponse(response) {
    try {
        const jsonMatch = response.match(/\{[\s\S]*?"model"[\s\S]*?\}/);
        if (!jsonMatch) {
            return { model: "sonnet", reason: "Failed to parse response, defaulting to sonnet" };
        }
        const parsed = JSON.parse(jsonMatch[0]);
        const model = parsed.model === "haiku" ? "haiku" : "sonnet";
        const reason = typeof parsed.reason === "string" ? parsed.reason : "No reason provided";
        return { model, reason };
    }
    catch {
        return { model: "sonnet", reason: "Parse error, defaulting to sonnet" };
    }
}
/**
 * Analyze task complexity and select appropriate model
 */
export async function cascadeSelect(userPrompt, selectedTools, options = {}) {
    const apiKey = process.env.ANTHROPIC_API_KEY;
    if (!apiKey) {
        throw new Error("ANTHROPIC_API_KEY environment variable is required");
    }
    const client = new Anthropic({ apiKey });
    const startTime = Date.now();
    // Build the cascade prompt with tool context
    const toolContext = buildToolContext(selectedTools);
    const systemPrompt = CASCADE_PROMPT.replace("{{TOOLS}}", toolContext);
    options.onStatus?.(`Analyzing complexity with ${MODELS.router}...`);
    if (options.debug) {
        Debug.section("CASCADEFLOW", `Selecting model with ${MODELS.router}`);
        Debug.info("Tools context", selectedTools.length > 0
            ? selectedTools.map((t) => t.name).join(", ")
            : "(none)");
        Debug.prompt("SYSTEM PROMPT", MODELS.router, systemPrompt);
        Debug.prompt("USER PROMPT", MODELS.router, userPrompt);
    }
    try {
        const response = await client.messages.create({
            model: MODELS.router,
            max_tokens: 256,
            system: systemPrompt,
            messages: [{ role: "user", content: userPrompt }],
        });
        const routerTimeMs = Date.now() - startTime;
        const responseText = response.content
            .filter((block) => block.type === "text")
            .map((block) => block.text)
            .join("\n");
        if (options.debug) {
            Debug.response("CASCADE RESPONSE", responseText, routerTimeMs);
        }
        const { model, reason } = parseCascadeResponse(responseText);
        const selectedModelInfo = MODELS[model];
        options.onStatus?.(`Selected ${selectedModelInfo.name} (${model}): ${reason}`);
        if (options.debug) {
            Debug.info("Selected model", `${selectedModelInfo.name} (${selectedModelInfo.id})`);
            Debug.info("Reason", reason);
        }
        return {
            selectedModel: model,
            modelId: selectedModelInfo.id,
            modelName: selectedModelInfo.name,
            reason,
            routerModel: MODELS.router,
            routerTimeMs,
        };
    }
    catch (error) {
        const errorMsg = error instanceof Error ? error.message : String(error);
        options.onStatus?.(`Cascade error: ${errorMsg}, defaulting to Sonnet`);
        // On error, default to Sonnet (safer choice)
        return {
            selectedModel: "sonnet",
            modelId: MODELS.sonnet.id,
            modelName: MODELS.sonnet.name,
            reason: `Cascade failed: ${errorMsg}`,
            routerModel: MODELS.router,
            routerTimeMs: Date.now() - startTime,
        };
    }
}
