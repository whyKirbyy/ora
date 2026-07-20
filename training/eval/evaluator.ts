/**
 * Claude-as-Judge Evaluator for Ora Fine-Tuning
 *
 * Uses @anthropic-ai/claude-agent-sdk (Claude Code OAuth — no API key needed)
 * to semantically evaluate fine-tuned model outputs against expected outputs.
 *
 * Usage:
 *   npx tsx evaluator.ts [--input inference_outputs.jsonl] [--output results/] [--concurrency 1] [--resume]
 */

import { query } from "@anthropic-ai/claude-agent-sdk";
import * as fs from "node:fs";
import * as path from "node:path";

// tsx provides __dirname via CJS compat
const SCRIPT_DIR = typeof __dirname !== "undefined"
  ? __dirname
  : path.dirname(new URL(import.meta.url).pathname);

// ── Types ───────────────────────────────────────────────────────────────────

interface InferenceOutput {
  index: number;
  category: "tool_calls" | "device_commands" | "conversation";
  user_input: string;
  system_prompt: string;
  expected: Record<string, unknown>;
  actual: Record<string, unknown>;
  actual_raw: string;
  json_valid: boolean;
  exact_match: boolean;
}

interface JudgeScore {
  pass: boolean;
  score: number; // 0-10
  reasoning: string;
}

interface EvalResult {
  index: number;
  category: string;
  user_input: string;
  expected: Record<string, unknown>;
  actual: Record<string, unknown>;
  exact_match: boolean;
  judge: JudgeScore;
  duration_ms: number;
  cost_usd: number;
}

interface EvalSummary {
  total: number;
  passed: number;
  failed: number;
  pass_rate: number;
  avg_score: number;
  by_category: Record<
    string,
    {
      total: number;
      passed: number;
      pass_rate: number;
      avg_score: number;
    }
  >;
  exact_match_agreement: {
    exact_match_and_pass: number;
    exact_match_and_fail: number;
    no_exact_match_and_pass: number;
    no_exact_match_and_fail: number;
  };
  timestamp: string;
  duration_total_ms: number;
  cost_total_usd: number;
}

// ── Rubrics ─────────────────────────────────────────────────────────────────

const TOOL_CALLS_RUBRIC = `You are evaluating a voice assistant's tool-calling output. The model receives a user's spoken request and must produce a JSON object selecting the right tool with correct parameters.

## Scoring Criteria (0-10 scale)

### Critical (score 0 if wrong):
- **Correct tool selected**: The "tool" field must match (e.g., "calculator" vs "unit_converter")
- **Valid JSON structure**: Must have status, tool, params, missing, question, speak, options

### Major (each error: -3 points):
- **status field**: "complete" vs "needs_info" vs "cancelled" — must be functionally correct
- **Missing required params**: params.expression, params.value, etc. must be present when status="complete"
- **Wrong param values**: e.g., expression "100+37" when user said "100 minus 37"

### Minor (each error: -1 point):
- **Null vs missing keys**: Both null and omitted are acceptable for optional fields
- **Equivalent expressions**: "100 - 37" and "100-37" are equivalent
- **Unit abbreviations**: "kg" vs "kilograms", "F" vs "fahrenheit" are equivalent
- **cancel_all: true vs label: null**: Both valid ways to express "cancel all"

### Pass threshold: score >= 6

## Important:
- The EXPECTED output is the ground truth but may have minor stylistic differences
- Focus on FUNCTIONAL CORRECTNESS: would the tool execute correctly with these params?
- Equivalent mathematical expressions are acceptable (order of operations preserved)`;

const DEVICE_COMMANDS_RUBRIC = `You are evaluating a voice assistant's smart home command parsing output. The model receives a user's spoken request and must produce a JSON object with device actions.

## Scoring Criteria (0-10 scale)

### Critical (score 0 if wrong):
- **Correct device(s) identified**: Must target the right device (e.g., "thermostat" not "fan")
- **Valid JSON structure**: Must have status, actions[], missing, question

### Major (each error: -3 points):
- **Missing actions**: If user said "turn on lights AND set temperature", both actions must be present
- **Wrong property**: "power" vs "mode" vs "brightness" — must match the user's intent
- **Wrong value**: "on" vs "off", "heat" vs "cool", specific temperatures
- **status field**: "complete" vs "needs_info" vs "cancelled" must reflect whether enough info was given

### Minor (each error: -1 point):
- **Extra clarifying question when not needed**: Asking for temperature when user just said "turn on heater"
- **Equivalent device references**: Both "living_room_light" and "living room light" acceptable
- **status=needs_info with partial actions**: Acceptable if genuinely ambiguous

### Special cases:
- "Switch on the heater because I am cold" → setting thermostat mode to "heat" IS correct (even if different property path than expected)
- Turning on a device can be expressed as power=on OR mode=heat depending on context

### Pass threshold: score >= 6

## Important:
- Focus on whether the ACTIONS would produce the correct smart home behavior
- A reasonable interpretation that differs from expected is acceptable if it achieves the same outcome`;

const CONVERSATION_RUBRIC = `You are evaluating a voice assistant's conversational response output. The model produces JSON with a spoken response and conversation flow flags.

## Scoring Criteria (0-10 scale)

### "say" field (0-5 points):
- **Semantic equivalence** (not exact wording): Does the response convey the same information?
- **Factual accuracy**: If answering a factual question, is the answer correct?
- **Conciseness**: Voice assistants should be brief. Overly verbose is -1, but not a failure
- **Tone**: Should be friendly and helpful, not robotic

### Structural fields (0-5 points):
- **"question" field** (-2 if wrong): Should be null when no follow-up needed, or a relevant follow-up
- **"continue_conversation" field** (-2 if wrong): true when conversation should continue, false otherwise
- **"cancelled" field** (-1 if wrong): true only when user explicitly cancels

### Pass threshold: score >= 5

## Important:
- NEVER penalize for different wording that conveys the same meaning
- "The war ended on August 13, 1898" and "The Spanish-American War ended on August 13, 1898, when..." are EQUIVALENT
- A more detailed answer is acceptable as long as it's factually correct
- "continue_conversation" is the trickiest flag — both true and false can be reasonable for ambiguous cases`;

function getRubric(category: string): string {
  switch (category) {
    case "tool_calls":
      return TOOL_CALLS_RUBRIC;
    case "device_commands":
      return DEVICE_COMMANDS_RUBRIC;
    case "conversation":
      return CONVERSATION_RUBRIC;
    default:
      return CONVERSATION_RUBRIC; // fallback for edge_cases, general
  }
}

// ── Claude Judge ────────────────────────────────────────────────────────────

async function judgeExample(example: InferenceOutput): Promise<{
  judge: JudgeScore;
  duration_ms: number;
  cost_usd: number;
}> {
  const rubric = getRubric(example.category);

  const prompt = `## Evaluation Task

**Category**: ${example.category}
**User Input**: "${example.user_input}"

**Expected Output** (ground truth):
\`\`\`json
${JSON.stringify(example.expected, null, 2)}
\`\`\`

**Actual Output** (model produced):
\`\`\`json
${JSON.stringify(example.actual, null, 2)}
\`\`\`

**Exact Match**: ${example.exact_match}

---

Score the actual output against the expected output using the rubric. Respond with ONLY a JSON object in this exact format:
{"pass": true/false, "score": <0-10>, "reasoning": "<1-2 sentences>"}`;

  const systemPrompt = `${rubric}

You are a strict but fair evaluator. Output ONLY valid JSON. No markdown, no explanation outside the JSON.`;

  const start = Date.now();
  let resultText = "";
  let costUsd = 0;

  try {
    const conversation = query({
      prompt,
      options: {
        systemPrompt,
        tools: [],
        maxTurns: 1,
        persistSession: false,
      },
    });

    for await (const msg of conversation) {
      if (msg.type === "result") {
        if (msg.subtype === "success") {
          resultText = msg.result;
          costUsd = msg.total_cost_usd;
        } else {
          throw new Error(
            `Claude query failed: ${msg.subtype} — ${"errors" in msg ? (msg as any).errors?.join(", ") : "unknown"}`
          );
        }
      }
    }
  } catch (err) {
    const duration_ms = Date.now() - start;
    console.error(
      `  ✗ Judge error for index ${example.index}: ${(err as Error).message}`
    );
    return {
      judge: {
        pass: false,
        score: 0,
        reasoning: `Judge error: ${(err as Error).message}`,
      },
      duration_ms,
      cost_usd: 0,
    };
  }

  const duration_ms = Date.now() - start;

  // Parse the judge's response
  let judge: JudgeScore;
  try {
    // Extract JSON from possible markdown wrapping
    let jsonStr = resultText.trim();
    const jsonMatch = jsonStr.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      jsonStr = jsonMatch[0];
    }
    const parsed = JSON.parse(jsonStr);
    judge = {
      pass: Boolean(parsed.pass),
      score: Number(parsed.score),
      reasoning: String(parsed.reasoning || ""),
    };
    // Validate score range
    if (judge.score < 0 || judge.score > 10 || isNaN(judge.score)) {
      judge.score = 0;
      judge.reasoning = `Invalid score in judge response. Raw: ${resultText}`;
    }
  } catch {
    judge = {
      pass: false,
      score: 0,
      reasoning: `Failed to parse judge response: ${resultText.slice(0, 200)}`,
    };
  }

  return { judge, duration_ms, cost_usd: costUsd };
}

// ── Main Pipeline ───────────────────────────────────────────────────────────

function parseArgs(): {
  inputPath: string;
  outputDir: string;
  resume: boolean;
} {
  const args = process.argv.slice(2);
  let inputPath = path.join(SCRIPT_DIR, "inference_outputs.jsonl");
  let outputDir = path.join(SCRIPT_DIR, "results");
  let resume = false;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--input" && args[i + 1]) {
      inputPath = path.resolve(args[++i]);
    } else if (args[i] === "--output" && args[i + 1]) {
      outputDir = path.resolve(args[++i]);
    } else if (args[i] === "--resume") {
      resume = true;
    }
  }

  return { inputPath, outputDir, resume };
}

function loadExamples(inputPath: string): InferenceOutput[] {
  const lines = fs.readFileSync(inputPath, "utf-8").trim().split("\n");
  return lines.map((line) => JSON.parse(line) as InferenceOutput);
}

function loadExistingResults(outputDir: string): Map<number, EvalResult> {
  const resultsFile = path.join(outputDir, "eval_details.jsonl");
  const map = new Map<number, EvalResult>();
  if (!fs.existsSync(resultsFile)) return map;

  const lines = fs.readFileSync(resultsFile, "utf-8").trim().split("\n");
  for (const line of lines) {
    if (!line.trim()) continue;
    try {
      const result = JSON.parse(line) as EvalResult;
      map.set(result.index, result);
    } catch {
      // skip malformed lines
    }
  }
  return map;
}

function computeSummary(
  results: EvalResult[],
  totalDurationMs: number,
  totalCostUsd: number
): EvalSummary {
  const byCategory: Record<
    string,
    { total: number; passed: number; scores: number[] }
  > = {};
  let passed = 0;
  let exactMatchAndPass = 0;
  let exactMatchAndFail = 0;
  let noExactMatchAndPass = 0;
  let noExactMatchAndFail = 0;

  for (const r of results) {
    if (!byCategory[r.category]) {
      byCategory[r.category] = { total: 0, passed: 0, scores: [] };
    }
    byCategory[r.category].total++;
    byCategory[r.category].scores.push(r.judge.score);

    if (r.judge.pass) {
      passed++;
      byCategory[r.category].passed++;
      if (r.exact_match) exactMatchAndPass++;
      else noExactMatchAndPass++;
    } else {
      if (r.exact_match) exactMatchAndFail++;
      else noExactMatchAndFail++;
    }
  }

  const allScores = results.map((r) => r.judge.score);
  const avgScore =
    allScores.length > 0
      ? allScores.reduce((a, b) => a + b, 0) / allScores.length
      : 0;

  const byCategorySummary: EvalSummary["by_category"] = {};
  for (const [cat, data] of Object.entries(byCategory)) {
    const catAvg =
      data.scores.length > 0
        ? data.scores.reduce((a, b) => a + b, 0) / data.scores.length
        : 0;
    byCategorySummary[cat] = {
      total: data.total,
      passed: data.passed,
      pass_rate: data.total > 0 ? data.passed / data.total : 0,
      avg_score: Math.round(catAvg * 100) / 100,
    };
  }

  return {
    total: results.length,
    passed,
    failed: results.length - passed,
    pass_rate: results.length > 0 ? passed / results.length : 0,
    avg_score: Math.round(avgScore * 100) / 100,
    by_category: byCategorySummary,
    exact_match_agreement: {
      exact_match_and_pass: exactMatchAndPass,
      exact_match_and_fail: exactMatchAndFail,
      no_exact_match_and_pass: noExactMatchAndPass,
      no_exact_match_and_fail: noExactMatchAndFail,
    },
    timestamp: new Date().toISOString(),
    duration_total_ms: totalDurationMs,
    cost_total_usd: Math.round(totalCostUsd * 10000) / 10000,
  };
}

async function main(): Promise<void> {
  const { inputPath, outputDir, resume } = parseArgs();

  // Validate input
  if (!fs.existsSync(inputPath)) {
    console.error(`Input file not found: ${inputPath}`);
    process.exit(1);
  }

  // Create output directory
  fs.mkdirSync(outputDir, { recursive: true });

  const examples = loadExamples(inputPath);
  console.log(`Loaded ${examples.length} examples from ${inputPath}`);

  // Load existing results if resuming
  const existingResults = resume
    ? loadExistingResults(outputDir)
    : new Map<number, EvalResult>();
  if (resume && existingResults.size > 0) {
    console.log(`Resuming: found ${existingResults.size} existing results`);
  }

  // Filter to only unevaluated examples
  const toEvaluate = examples.filter((e) => !existingResults.has(e.index));
  console.log(`Examples to evaluate: ${toEvaluate.length}`);

  if (toEvaluate.length === 0) {
    console.log("All examples already evaluated. Computing summary...");
    const allResults = Array.from(existingResults.values()).sort(
      (a, b) => a.index - b.index
    );
    const summary = computeSummary(allResults, 0, 0);
    fs.writeFileSync(
      path.join(outputDir, "summary.json"),
      JSON.stringify(summary, null, 2)
    );
    printSummary(summary);
    return;
  }

  // Open append stream for incremental results
  const detailsPath = path.join(outputDir, "eval_details.jsonl");
  const detailsStream = fs.createWriteStream(detailsPath, { flags: "a" });

  const allResults: EvalResult[] = Array.from(existingResults.values());
  let totalCost = 0;
  const pipelineStart = Date.now();

  // Process sequentially (each call spawns a Claude Code process)
  for (let i = 0; i < toEvaluate.length; i++) {
    const example = toEvaluate[i];
    const progress = `[${i + 1}/${toEvaluate.length}]`;

    // Skip exact matches — they're trivially pass/10
    if (example.exact_match) {
      const result: EvalResult = {
        index: example.index,
        category: example.category,
        user_input: example.user_input,
        expected: example.expected,
        actual: example.actual,
        exact_match: true,
        judge: {
          pass: true,
          score: 10,
          reasoning: "Exact match — skipped judge evaluation.",
        },
        duration_ms: 0,
        cost_usd: 0,
      };
      allResults.push(result);
      detailsStream.write(JSON.stringify(result) + "\n");
      console.log(
        `${progress} #${example.index} [${example.category}] EXACT MATCH → 10/10`
      );
      continue;
    }

    console.log(
      `${progress} #${example.index} [${example.category}] "${example.user_input.slice(0, 60)}..."`
    );

    const { judge, duration_ms, cost_usd } = await judgeExample(example);
    totalCost += cost_usd;

    const result: EvalResult = {
      index: example.index,
      category: example.category,
      user_input: example.user_input,
      expected: example.expected,
      actual: example.actual,
      exact_match: false,
      judge,
      duration_ms,
      cost_usd,
    };

    allResults.push(result);
    detailsStream.write(JSON.stringify(result) + "\n");

    const passIcon = judge.pass ? "✓" : "✗";
    console.log(
      `  ${passIcon} Score: ${judge.score}/10 | ${judge.reasoning.slice(0, 80)} | ${(duration_ms / 1000).toFixed(1)}s | $${cost_usd.toFixed(4)}`
    );

    // Periodic summary every 50 examples
    if ((i + 1) % 50 === 0) {
      const interim = computeSummary(allResults, Date.now() - pipelineStart, totalCost);
      console.log(
        `\n── Interim (${allResults.length} done) ── Pass: ${(interim.pass_rate * 100).toFixed(1)}% | Avg: ${interim.avg_score}/10 | Cost: $${interim.cost_total_usd}\n`
      );
    }
  }

  detailsStream.end();

  // Sort all results by index for final output
  allResults.sort((a, b) => a.index - b.index);

  // Compute and save final summary
  const totalDuration = Date.now() - pipelineStart;
  const summary = computeSummary(allResults, totalDuration, totalCost);

  fs.writeFileSync(
    path.join(outputDir, "summary.json"),
    JSON.stringify(summary, null, 2)
  );
  fs.writeFileSync(
    path.join(outputDir, "all_results.json"),
    JSON.stringify(allResults, null, 2)
  );

  // Save failures for easy analysis
  const failures = allResults.filter((r) => !r.judge.pass);
  fs.writeFileSync(
    path.join(outputDir, "failures.json"),
    JSON.stringify(failures, null, 2)
  );

  printSummary(summary);
  console.log(`\nResults saved to: ${outputDir}/`);
  console.log(`  summary.json     — aggregate metrics`);
  console.log(`  all_results.json — full scored results`);
  console.log(`  failures.json    — failed examples only`);
  console.log(`  eval_details.jsonl — incremental log`);
}

function printSummary(summary: EvalSummary): void {
  console.log("\n╔══════════════════════════════════════════════╗");
  console.log("║        Claude-as-Judge Evaluation Results    ║");
  console.log("╠══════════════════════════════════════════════╣");
  console.log(
    `║  Total examples:    ${String(summary.total).padStart(5)}                   ║`
  );
  console.log(
    `║  Passed:            ${String(summary.passed).padStart(5)}  (${(summary.pass_rate * 100).toFixed(1).padStart(5)}%)           ║`
  );
  console.log(
    `║  Failed:            ${String(summary.failed).padStart(5)}                   ║`
  );
  console.log(
    `║  Avg Score:         ${summary.avg_score.toFixed(2).padStart(5)}/10              ║`
  );
  console.log("╠══════════════════════════════════════════════╣");
  console.log("║  By Category:                                ║");
  for (const [cat, data] of Object.entries(summary.by_category)) {
    const catLine = `    ${cat.padEnd(18)} ${(data.pass_rate * 100).toFixed(1).padStart(5)}%  avg=${data.avg_score.toFixed(1)}`;
    console.log(`║  ${catLine.padEnd(42)}  ║`);
  }
  console.log("╠══════════════════════════════════════════════╣");
  console.log("║  Exact Match Agreement:                      ║");
  const ea = summary.exact_match_agreement;
  console.log(
    `║    exact + pass:    ${String(ea.exact_match_and_pass).padStart(5)}                   ║`
  );
  console.log(
    `║    exact + fail:    ${String(ea.exact_match_and_fail).padStart(5)}                   ║`
  );
  console.log(
    `║    diff  + pass:    ${String(ea.no_exact_match_and_pass).padStart(5)}                   ║`
  );
  console.log(
    `║    diff  + fail:    ${String(ea.no_exact_match_and_fail).padStart(5)}                   ║`
  );
  console.log("╠══════════════════════════════════════════════╣");
  console.log(
    `║  Total cost:        $${summary.cost_total_usd.toFixed(4).padStart(8)}              ║`
  );
  console.log(
    `║  Total time:        ${(summary.duration_total_ms / 1000 / 60).toFixed(1).padStart(5)} min               ║`
  );
  console.log("╚══════════════════════════════════════════════╝");
}

main().catch((err) => {
  console.error("Fatal error:", err);
  process.exit(1);
});
