/**
 * Tool Creator - Creates TypeScript tools dynamically
 * 
 * This module spawns a sub-agent that:
 * 1. Generates TypeScript code for a deterministic task
 * 2. Tests the code
 * 3. If errors, feeds them back and retries
 * 4. Saves working tools to the generated/ directory
 */

import Anthropic from "@anthropic-ai/sdk";
import * as fs from "fs/promises";
import * as path from "path";
import { fileURLToPath } from "url";
import { GeneratedToolDefinition, ToolCreationResult, ToolCreatorOptions } from "./types";
import { executeTypeScript } from "./executor";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const GENERATED_TOOLS_DIR = path.join(__dirname, "../../tools/generated");
const MAX_ITERATIONS = 5;

const TOOL_CREATOR_PROMPT = `You are a tool creation agent. Your job is to create GENERAL, REUSABLE TypeScript tools.

## CRITICAL: Create GENERAL tools, not task-specific ones!

BAD: "count_r_in_strawberry" - too specific, only works for one case
GOOD: "count_character" - general, works for ANY character in ANY string

BAD: "add_5_to_number" - hardcoded value
GOOD: "add_numbers" - works with any two numbers

BAD: Tools that read from files when text is provided directly
GOOD: Tools that accept text as a command-line argument

The tool should be parameterized so it can be reused for similar tasks in the future.

## Requirements

1. Create a TypeScript implementation that solves the GENERAL case of the task
2. The code must be self-contained and executable with \`npx tsx\`
3. The code must accept TEXT DIRECTLY as command-line arguments (NOT file paths!)
4. The code must output the result to stdout
5. Do NOT create tools that read files - accept text input directly

## Output Format

Respond with ONLY a JSON object (no markdown, no explanation):
{
  "name": "snake_case_general_name",
  "description": "General description of what the tool does",
  "parameters": {
    "param1": { "type": "string", "description": "..." },
    "param2": { "type": "string", "description": "..." }
  },
  "code": "const [arg1, arg2] = process.argv.slice(2);\\n...",
  "testArgs": ["value1", "value2"]
}

## Example

Task: "count how many times 'r' appears in 'strawberry'"

WRONG response (too specific):
{
  "name": "count_r_in_strawberry",
  "code": "console.log(3);"
}

CORRECT response (general & reusable):
{
  "name": "count_character",
  "description": "Count occurrences of a character in a string",
  "parameters": {
    "text": { "type": "string", "description": "The text to search in" },
    "char": { "type": "string", "description": "The character to count" }
  },
  "code": "const [text, char] = process.argv.slice(2);\\nif (!text || !char) { console.error('Usage: count_character <text> <char>'); process.exit(1); }\\nconst count = text.toLowerCase().split(char.toLowerCase()).length - 1;\\nconsole.log(count);",
  "testArgs": ["strawberry", "r"]
}

## Rules

1. Valid TypeScript, no external dependencies
2. Use process.argv.slice(2) for arguments
3. Output ONLY the result with console.log()
4. Include error handling for missing arguments
5. Make the tool GENERAL and REUSABLE`;

/**
 * Parse the LLM response to extract tool definition
 */
function parseToolResponse(response: string): {
  name: string;
  description: string;
  parameters: Record<string, { type: string; description: string }>;
  code: string;
  testArgs: string[];
} | null {
  try {
    // Try to find JSON in the response
    const jsonMatch = response.match(/\{[\s\S]*"name"[\s\S]*"code"[\s\S]*\}/);
    if (!jsonMatch) return null;

    const parsed = JSON.parse(jsonMatch[0]);
    if (!parsed.name || !parsed.code) return null;

    return {
      name: parsed.name,
      description: parsed.description || "",
      parameters: parsed.parameters || {},
      code: parsed.code,
      testArgs: parsed.testArgs || [],
    };
  } catch {
    return null;
  }
}

/**
 * Save a generated tool to disk
 */
async function saveTool(
  name: string,
  definition: GeneratedToolDefinition,
  code: string
): Promise<{ definitionPath: string; implementationPath: string }> {
  // Ensure directory exists
  await fs.mkdir(GENERATED_TOOLS_DIR, { recursive: true });

  const definitionPath = path.join(GENERATED_TOOLS_DIR, `${name}.json`);
  const implementationPath = path.join(GENERATED_TOOLS_DIR, `${name}.ts`);

  // Save definition
  await fs.writeFile(definitionPath, JSON.stringify(definition, null, 2));

  // Save implementation
  await fs.writeFile(implementationPath, code);

  return { definitionPath, implementationPath };
}

/**
 * Check if a tool already exists
 */
async function toolExists(name: string): Promise<{ exists: boolean; version?: number }> {
  const definitionPath = path.join(GENERATED_TOOLS_DIR, `${name}.json`);
  try {
    const content = await fs.readFile(definitionPath, "utf-8");
    const definition = JSON.parse(content) as GeneratedToolDefinition;
    return { exists: true, version: definition.version };
  } catch {
    return { exists: false };
  }
}

/**
 * Create a new tool using the Tool Creator sub-agent
 */
export async function createTool(
  taskDescription: string,
  options: ToolCreatorOptions = {}
): Promise<ToolCreationResult> {
  const apiKey = process.env.ANTHROPIC_API_KEY;
  if (!apiKey) {
    return { success: false, error: "ANTHROPIC_API_KEY is required" };
  }

  const client = new Anthropic({ apiKey });
  const maxIterations = options.maxIterations ?? MAX_ITERATIONS;

  options.onStatus?.(`Tool Creator: Starting tool creation for "${taskDescription}"`);

  let lastError: string | undefined;
  let iteration = 0;

  while (iteration < maxIterations) {
    iteration++;
    options.onStatus?.(`Tool Creator: Iteration ${iteration}/${maxIterations}`);

    // Build the prompt
    let userPrompt = `Create a tool for this task: ${taskDescription}`;
    if (options.userPrompt) {
      userPrompt += `\n\nOriginal user request: ${options.userPrompt}`;
    }
    if (lastError) {
      userPrompt += `\n\nPrevious attempt failed with error:\n${lastError}\n\nPlease fix the issue and try again.`;
    }

    if (options.debug) {
      console.log(`[TOOL-CREATOR] Iteration ${iteration}, prompt: ${userPrompt.slice(0, 200)}...`);
    }

    try {
      // Call the LLM
      const response = await client.messages.create({
        model: "claude-3-5-haiku-20241022", // Use Haiku for speed
        max_tokens: 2048,
        system: TOOL_CREATOR_PROMPT,
        messages: [{ role: "user", content: userPrompt }],
      });

      const responseText = response.content
        .filter((block): block is Anthropic.TextBlock => block.type === "text")
        .map((block) => block.text)
        .join("\n");

      if (options.debug) {
        console.log(`[TOOL-CREATOR] Response: ${responseText.slice(0, 500)}...`);
      }

      // Parse the response
      const toolDef = parseToolResponse(responseText);
      if (!toolDef) {
        lastError = "Failed to parse tool definition from response";
        continue;
      }

      options.onStatus?.(`Tool Creator: Generated tool "${toolDef.name}", testing...`);

      // Write the code to a temp file for testing
      const tempDir = path.join(GENERATED_TOOLS_DIR, ".temp");
      await fs.mkdir(tempDir, { recursive: true });
      const tempFile = path.join(tempDir, `${toolDef.name}_test.ts`);
      await fs.writeFile(tempFile, toolDef.code);

      // Test the code
      const testResult = await executeTypeScript(tempFile, toolDef.testArgs);

      // Clean up temp file
      await fs.unlink(tempFile).catch(() => {});

      if (!testResult.success) {
        lastError = `Execution failed: ${testResult.error}\nOutput: ${testResult.output || "(none)"}`;
        options.onStatus?.(`Tool Creator: Test failed - ${testResult.error}`);
        continue;
      }

      options.onStatus?.(`Tool Creator: Test passed! Output: ${testResult.output}`);

      // Check if tool already exists (for versioning)
      const existing = await toolExists(toolDef.name);
      const version = existing.exists ? (existing.version ?? 0) + 1 : 1;

      // Create the full definition
      const now = new Date().toISOString();
      const fullDefinition: GeneratedToolDefinition = {
        name: toolDef.name,
        description: toolDef.description,
        version,
        parameters: Object.fromEntries(
          Object.entries(toolDef.parameters).map(([key, val]) => [
            key,
            {
              type: (val.type as "string" | "number" | "boolean") || "string",
              description: val.description || key,
            },
          ])
        ),
        examples: [`${toolDef.name} ${toolDef.testArgs.join(" ")} -> ${testResult.output}`],
        createdAt: existing.exists ? now : now,
        updatedAt: now,
      };

      // Save the tool
      const { definitionPath, implementationPath } = await saveTool(
        toolDef.name,
        fullDefinition,
        toolDef.code
      );

      options.onStatus?.(`Tool Creator: Saved tool "${toolDef.name}" v${version}`);

      return {
        success: true,
        tool: fullDefinition,
        definitionPath,
        implementationPath,
        executionResult: testResult,
        iterations: iteration,
      };
    } catch (error) {
      lastError = error instanceof Error ? error.message : String(error);
      options.onStatus?.(`Tool Creator: Error - ${lastError}`);
    }
  }

  return {
    success: false,
    error: `Failed after ${maxIterations} iterations. Last error: ${lastError}`,
    iterations: iteration,
  };
}

/**
 * Execute a generated tool
 */
export async function runGeneratedTool(
  name: string,
  args: string[]
): Promise<{ success: boolean; output?: string; error?: string }> {
  const implementationPath = path.join(GENERATED_TOOLS_DIR, `${name}.ts`);

  try {
    await fs.access(implementationPath);
  } catch {
    return { success: false, error: `Tool "${name}" not found` };
  }

  return executeTypeScript(implementationPath, args);
}

/**
 * List all generated tools
 */
export async function listGeneratedTools(): Promise<GeneratedToolDefinition[]> {
  try {
    const files = await fs.readdir(GENERATED_TOOLS_DIR);
    const tools: GeneratedToolDefinition[] = [];

    for (const file of files) {
      if (file.endsWith(".json") && !file.startsWith(".")) {
        const content = await fs.readFile(path.join(GENERATED_TOOLS_DIR, file), "utf-8");
        tools.push(JSON.parse(content));
      }
    }

    return tools;
  } catch {
    return [];
  }
}

export type { GeneratedToolDefinition, ToolCreationResult, ToolCreatorOptions } from "./types";
