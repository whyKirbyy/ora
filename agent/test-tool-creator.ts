/**
 * Simple test script for the Tool Creator
 */

import { createTool, runGeneratedTool, listGeneratedTools } from "./src/tool-creator";
import * as fs from "fs";
import { homedir } from "os";
import path from "path";

// Try to load the API key from stored auth token
function loadApiKey(): string | undefined {
  const tokenPath = path.join(homedir(), ".todohub", "auth", "token.json");
  try {
    const data = JSON.parse(fs.readFileSync(tokenPath, "utf-8"));
    return data.access_token;
  } catch {
    return process.env.ANTHROPIC_API_KEY;
  }
}

async function main() {
  // Set API key if not already set
  if (!process.env.ANTHROPIC_API_KEY) {
    const apiKey = loadApiKey();
    if (apiKey) {
      process.env.ANTHROPIC_API_KEY = apiKey;
      console.log("Loaded API key from ~/.todohub/auth/token.json\n");
    }
  }

  console.log("Testing Tool Creator...\n");

  // Test 1: Count r's in strawberry
  console.log("=== Test 1: Count r's in strawberry ===");
  const result1 = await createTool("count the number of times the letter 'r' appears in a given word", {
    debug: true,
    userPrompt: "How many r's are in strawberry?",
    onStatus: (status) => console.log(`  [STATUS] ${status}`),
  });

  if (result1.success) {
    console.log("\n✓ Tool created successfully!");
    console.log(`  Name: ${result1.tool?.name}`);
    console.log(`  Result: ${result1.executionResult?.output}`);
    console.log(`  Iterations: ${result1.iterations}`);
    console.log(`  Implementation: ${result1.implementationPath}`);
  } else {
    console.log("\n✗ Tool creation failed:");
    console.log(`  Error: ${result1.error}`);
  }

  // Test 2: Run the generated tool manually
  if (result1.success && result1.tool) {
    console.log("\n=== Test 2: Run tool manually ===");
    const runResult = await runGeneratedTool(result1.tool.name, ["strawberry", "r"]);
    console.log(`  Output: ${runResult.output}`);
    console.log(`  Success: ${runResult.success}`);
  }

  // Test 3: List generated tools
  console.log("\n=== Test 3: List generated tools ===");
  const tools = await listGeneratedTools();
  console.log(`  Found ${tools.length} generated tool(s):`);
  for (const tool of tools) {
    console.log(`    - ${tool.name}: ${tool.description}`);
  }

  console.log("\nDone!");
}

main().catch(console.error);
