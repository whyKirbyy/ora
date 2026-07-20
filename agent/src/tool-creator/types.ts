/**
 * Types for the Tool Creator module
 */

/**
 * Tool definition stored as JSON
 */
export interface GeneratedToolDefinition {
  /** Unique name for the tool (snake_case) */
  name: string;
  /** Human-readable description */
  description: string;
  /** Version number (incremented on upgrades) */
  version: number;
  /** Parameters the tool accepts */
  parameters: Record<string, {
    type: "string" | "number" | "boolean";
    description: string;
    required?: boolean;
  }>;
  /** Example usages */
  examples: string[];
  /** When the tool was created */
  createdAt: string;
  /** When the tool was last updated */
  updatedAt: string;
}

/**
 * Result from executing a generated tool
 */
export interface ToolExecutionResult {
  success: boolean;
  output?: string;
  error?: string;
  exitCode?: number;
}

/**
 * Result from the tool creation process
 */
export interface ToolCreationResult {
  success: boolean;
  /** The created tool definition */
  tool?: GeneratedToolDefinition;
  /** Path to the TypeScript implementation */
  implementationPath?: string;
  /** Path to the JSON definition */
  definitionPath?: string;
  /** Result of running the tool with the original input */
  executionResult?: ToolExecutionResult;
  /** Error message if creation failed */
  error?: string;
  /** Number of iterations it took to create the tool */
  iterations?: number;
}

/**
 * Options for the tool creator
 */
export interface ToolCreatorOptions {
  /** Enable debug logging */
  debug?: boolean;
  /** Status callback */
  onStatus?: (status: string) => void;
  /** Maximum iterations for the feedback loop */
  maxIterations?: number;
  /** The original user prompt (for context) */
  userPrompt?: string;
}
