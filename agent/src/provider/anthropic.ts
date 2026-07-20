import { CascadeAgent, ModelConfig } from "@cascadeflow/core";

// Anthropic model pricing (per 1M tokens, averaged input/output)
// https://www.anthropic.com/pricing
const ANTHROPIC_MODELS: ModelConfig[] = [
  // Tier 1: Cheapest - Haiku (fast, cheap)
  {
    name: "claude-3-5-haiku-20241022",
    provider: "anthropic",
    cost: 0.001, // $1/1M input, $5/1M output -> avg ~$1/1M
  },
  // Tier 2: Mid-tier - Sonnet (balanced)
  {
    name: "claude-sonnet-4-20250514",
    provider: "anthropic",
    cost: 0.003, // $3/1M input, $15/1M output -> avg ~$3/1M
  },
];

export interface CascadeAgentOptions {
  /** Quality threshold (0-1). Higher = more likely to escalate. Default: 0.7 */
  qualityThreshold?: number;
  /** Enable verbose logging */
  verbose?: boolean;
}

/**
 * Create a CascadeFlow agent with Anthropic models
 * Automatically routes queries to the cheapest model that can handle them
 */
export function createCascadeAgent(options: CascadeAgentOptions = {}) {
  const apiKey = process.env.ANTHROPIC_API_KEY;

  if (!apiKey) {
    throw new Error(
      "ANTHROPIC_API_KEY environment variable is required.\n" +
        "Get your API key from: https://console.anthropic.com/settings/keys"
    );
  }

  const agent = new CascadeAgent({
    models: ANTHROPIC_MODELS,
    quality: {
      threshold: options.qualityThreshold ?? 0.7,
      requireMinimumTokens: 5,
    },
    cascade: {
      maxRetries: 2,
      verbose: options.verbose ?? false,
    },
  });

  return agent;
}

/**
 * Get the list of available Anthropic models
 */
export function getAvailableModels(): ModelConfig[] {
  return [...ANTHROPIC_MODELS];
}
