/**
 * Generated Tool Platform - Executes dynamically created TypeScript tools
 *
 * Supports named parameters:
 * {"platform": "generated", "tool": "count_character", "text": "hello", "char": "l"}
 */
import { runGeneratedTool, listGeneratedTools } from "../tool-creator";
/**
 * Execute a generated tool with named parameters
 */
export async function executeGenerated(action) {
    try {
        const toolName = action.tool;
        // Get the tool definition to know parameter order
        const tools = await listGeneratedTools();
        const toolDef = tools.find(t => t.name === toolName);
        if (!toolDef) {
            return {
                success: false,
                output: "",
                error: `Generated tool "${toolName}" not found`,
            };
        }
        // Extract arguments in the correct order based on tool's parameter definitions
        const paramNames = Object.keys(toolDef.parameters);
        const args = [];
        for (const paramName of paramNames) {
            const value = action[paramName];
            if (value === undefined) {
                return {
                    success: false,
                    output: "",
                    error: `Missing required parameter "${paramName}" for tool "${toolName}"`,
                };
            }
            // Handle arrays by joining with space, or convert to string
            if (Array.isArray(value)) {
                args.push(...value.map(String));
            }
            else {
                args.push(String(value));
            }
        }
        const result = await runGeneratedTool(toolName, args);
        if (result.success) {
            return {
                success: true,
                output: result.output || "",
            };
        }
        else {
            return {
                success: false,
                output: result.output || "",
                error: result.error || "Unknown error",
            };
        }
    }
    catch (error) {
        return {
            success: false,
            output: "",
            error: error instanceof Error ? error.message : String(error),
        };
    }
}
