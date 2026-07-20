import { z } from "zod";

/**
 * Schema for a tool definition loaded from JSON
 */
export const ToolSchema = z.object({
  /** Unique name for the tool */
  name: z.string(),

  /** Description of what the tool does - shown to LLM */
  description: z.string(),

  /** Which platform to use: shell, http, websearch, or generated (for dynamic tools) */
  platform: z.enum(["shell", "http", "websearch", "generated"]),

  /** Usage pattern showing how to use the tool */
  usage: z.string(),

  /** Example commands/requests */
  examples: z.array(z.string()).optional(),

  /** For generated tools: parameter definitions */
  parameters: z.record(z.object({
    type: z.enum(["string", "number", "boolean"]),
    description: z.string(),
  })).optional(),
});

export type Tool = z.infer<typeof ToolSchema>;

/**
 * Collection of loaded tools
 */
export interface ToolRegistry {
  tools: Tool[];
  getByName(name: string): Tool | undefined;
  toPrompt(): string;
}
