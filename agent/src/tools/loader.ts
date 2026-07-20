import fs from "fs/promises";
import path from "path";
import { Tool, ToolSchema, ToolRegistry } from "./types";

/**
 * Schema for generated tool JSON files (different from static tools)
 */
interface GeneratedToolJson {
  name: string;
  description: string;
  parameters: Record<string, { type: string; description: string }>;
  examples?: string[];
}

/**
 * Convert a generated tool JSON to the standard Tool format
 */
function convertGeneratedTool(json: GeneratedToolJson): Tool {
  // Build usage string from parameters
  const paramList = Object.entries(json.parameters)
    .map(([name, def]) => `<${name}>`)
    .join(" ");
  
  const paramDesc = Object.entries(json.parameters)
    .map(([name, def]) => `  - ${name}: ${def.description}`)
    .join("\n");

  return {
    name: json.name,
    description: json.description,
    platform: "generated",
    usage: `${json.name} ${paramList}\nParameters:\n${paramDesc}`,
    examples: json.examples,
    parameters: json.parameters as Tool["parameters"],
  };
}

/**
 * Load all tool definitions from JSON files in a directory
 * Also loads generated tools from the generated/ subdirectory
 */
export async function loadTools(toolsDir: string): Promise<ToolRegistry> {
  const tools: Tool[] = [];

  // Load static tools from main directory
  try {
    const files = await fs.readdir(toolsDir);
    const jsonFiles = files.filter((f) => f.endsWith(".json"));

    for (const file of jsonFiles) {
      const filePath = path.join(toolsDir, file);
      const content = await fs.readFile(filePath, "utf-8");

      try {
        const parsed = JSON.parse(content);
        const tool = ToolSchema.parse(parsed);
        tools.push(tool);
      } catch (err) {
        console.error(`Failed to parse tool ${file}:`, err);
      }
    }
  } catch (err) {
    console.error(`Failed to load tools from ${toolsDir}:`, err);
  }

  // Load generated tools from generated/ subdirectory
  const generatedDir = path.join(toolsDir, "generated");
  try {
    const files = await fs.readdir(generatedDir);
    const jsonFiles = files.filter((f) => f.endsWith(".json") && !f.startsWith("."));

    for (const file of jsonFiles) {
      const filePath = path.join(generatedDir, file);
      const content = await fs.readFile(filePath, "utf-8");

      try {
        const parsed = JSON.parse(content) as GeneratedToolJson;
        const tool = convertGeneratedTool(parsed);
        tools.push(tool);
      } catch (err) {
        console.error(`Failed to parse generated tool ${file}:`, err);
      }
    }
  } catch {
    // Generated directory may not exist yet, that's OK
  }

  return createRegistry(tools);
}

/**
 * Create a tool registry from a list of tools
 */
function createRegistry(tools: Tool[]): ToolRegistry {
  return {
    tools,

    getByName(name: string): Tool | undefined {
      return tools.find((t) => t.name === name);
    },

    toPrompt(): string {
      if (tools.length === 0) {
        return "No tools available.";
      }

      const toolDescriptions = tools.map((tool) => {
        let desc = `- ${tool.name}: ${tool.description}\n`;
        desc += `  Platform: ${tool.platform}\n`;
        desc += `  Usage: ${tool.usage}`;
        
        // For generated tools, show the exact JSON call format with named parameters
        if (tool.platform === "generated" && tool.parameters) {
          const namedParams = Object.keys(tool.parameters)
            .map(name => `"${name}": "<value>"`)
            .join(", ");
          desc += `\n  Call: {"platform": "generated", "tool": "${tool.name}", ${namedParams}}`;
        }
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
