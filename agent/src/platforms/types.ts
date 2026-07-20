import { z } from "zod";

/**
 * Shell platform action - run a shell command
 */
export const ShellActionSchema = z.object({
  platform: z.literal("shell"),
  command: z.string().describe("The shell command to execute"),
});

export type ShellAction = z.infer<typeof ShellActionSchema>;

/**
 * HTTP platform action - make an HTTP request
 */
export const HttpActionSchema = z.object({
  platform: z.literal("http"),
  method: z.enum(["GET", "POST", "PUT", "DELETE"]).describe("HTTP method"),
  url: z.string().describe("The URL to request"),
  headers: z.record(z.string()).optional().describe("Optional headers"),
  body: z.string().optional().describe("Optional request body"),
});

export type HttpAction = z.infer<typeof HttpActionSchema>;

/**
 * Web Search platform action - search the web using Anthropic's API
 */
export const WebSearchActionSchema = z.object({
  platform: z.literal("websearch"),
  query: z.string().describe("The search query"),
});

export type WebSearchAction = z.infer<typeof WebSearchActionSchema>;

/**
 * Web Fetch platform action - fetch content from a URL
 */
export const WebFetchActionSchema = z.object({
  platform: z.literal("webfetch"),
  url: z.string().describe("The URL to fetch content from"),
  format: z.enum(["text", "markdown", "html"]).default("markdown").describe("Output format: text, markdown, or html"),
});

export type WebFetchAction = z.infer<typeof WebFetchActionSchema>;

/**
 * Generated tool platform action - run a dynamically created tool
 * Uses named parameters that match the tool's parameter definitions
 * Example: {"platform": "generated", "tool": "count_character", "text": "hello", "char": "l"}
 */
export const GeneratedActionSchema = z.object({
  platform: z.literal("generated"),
  tool: z.string().describe("The name of the generated tool to run"),
}).catchall(z.union([z.string(), z.number(), z.boolean(), z.array(z.string())])); // Allow various parameter types

export type GeneratedAction = z.infer<typeof GeneratedActionSchema>;

/**
 * Filesystem platform action - file operations (read, write, edit, glob, grep, list)
 */
export const FilesystemActionSchema = z.object({
  platform: z.literal("filesystem"),
  operation: z.enum(["read", "write", "edit", "glob", "grep", "list"]).describe("The operation to perform"),
  path: z.string().optional().describe("File or directory path"),
  content: z.string().optional().describe("Content to write (for write operation)"),
  oldString: z.string().optional().describe("String to find (for edit operation)"),
  newString: z.string().optional().describe("Replacement string (for edit operation)"),
  replaceAll: z.boolean().optional().describe("Replace all occurrences (for edit operation)"),
  pattern: z.string().optional().describe("Glob pattern or regex pattern (for glob/grep operations)"),
  include: z.string().optional().describe("File pattern filter (for grep operation)"),
  offset: z.number().optional().describe("Line offset for reading (0-based)"),
  limit: z.number().optional().describe("Number of lines to read"),
  lineNumbers: z.boolean().optional().describe("Show line numbers (default true for read)"),
});

export type FilesystemAction = z.infer<typeof FilesystemActionSchema>;

/**
 * Union of all platform actions
 */
export const PlatformActionSchema = z.discriminatedUnion("platform", [
  ShellActionSchema,
  HttpActionSchema,
  WebSearchActionSchema,
  WebFetchActionSchema,
  GeneratedActionSchema,
  FilesystemActionSchema,
]);

export type PlatformAction = z.infer<typeof PlatformActionSchema>;

/**
 * Result from executing a platform action
 */
export interface PlatformResult {
  success: boolean;
  output: string;
  error?: string;
}

/**
 * Platform executor interface
 */
export interface PlatformExecutor {
  execute(action: PlatformAction): Promise<PlatformResult>;
}
