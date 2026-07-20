import Anthropic from "@anthropic-ai/sdk";
/**
 * Execute a web search using Anthropic's built-in web search tool
 *
 * This uses Claude's native web_search tool capability which provides
 * real-time web search results directly integrated with the model.
 *
 * NOTE: Web search must be enabled in your Anthropic Console settings.
 * Go to: https://console.anthropic.com/settings/privacy
 */
export async function executeWebSearch(action) {
    const apiKey = process.env.ANTHROPIC_API_KEY;
    if (!apiKey) {
        return {
            success: false,
            output: "",
            error: "ANTHROPIC_API_KEY environment variable is required for web search",
        };
    }
    const client = new Anthropic({ apiKey });
    try {
        // Use Claude with the web_search tool enabled
        // The tool type is "web_search_20250305" as per Anthropic docs
        const response = await client.messages.create({
            model: "claude-sonnet-4-20250514",
            max_tokens: 4096,
            tools: [
                {
                    type: "web_search_20250305",
                    name: "web_search",
                    max_uses: 5,
                },
            ],
            messages: [
                {
                    role: "user",
                    content: `Search the web for: ${action.query}\n\nProvide a comprehensive summary of the search results.`,
                },
            ],
        });
        // Debug: Log full response structure
        console.log("[WEBSEARCH] Response stop_reason:", response.stop_reason);
        console.log("[WEBSEARCH] Content blocks:", response.content.map(b => b.type));
        // Check for web_search_tool_result - could contain results or errors
        const searchResultBlocks = response.content.filter((block) => block.type === "web_search_tool_result");
        // Debug: Log search result structure
        for (const block of searchResultBlocks) {
            console.log("[WEBSEARCH] Search result block:", JSON.stringify(block, null, 2).slice(0, 500));
        }
        // Check for errors in search results
        // Error format: { type: "web_search_tool_result", content: { type: "web_search_tool_result_error", error_code: "..." } }
        const errorBlocks = searchResultBlocks.filter((block) => {
            // Check if content is an error object (not an array of results)
            const content = block.content;
            if (content && !Array.isArray(content) && content.type === "web_search_tool_result_error") {
                return true;
            }
            return false;
        });
        if (errorBlocks.length > 0) {
            const errorBlock = errorBlocks[0];
            const errorCode = errorBlock.content?.error_code || "unknown";
            // Provide helpful error messages based on error code
            let errorMessage = `Web search error: ${errorCode}.`;
            if (errorCode === "unavailable") {
                errorMessage += " The web search service is temporarily unavailable. This is an Anthropic-side issue - please try again in a few moments.";
            }
            else if (errorCode === "too_many_requests") {
                errorMessage += " Rate limit exceeded. Please wait before trying again.";
            }
            else if (errorCode === "max_uses_exceeded") {
                errorMessage += " Maximum search uses exceeded for this request.";
            }
            return {
                success: false,
                output: "",
                error: errorMessage,
            };
        }
        // Extract text blocks (Claude's response with citations)
        const textBlocks = response.content.filter((block) => block.type === "text");
        // Check for server_tool_use (indicates search was performed)
        const serverToolUse = response.content.filter((block) => block.type === "server_tool_use");
        // Check for web_search_tool_result (contains actual results)
        const searchResults = response.content.filter((block) => block.type === "web_search_tool_result");
        console.log("[WEBSEARCH] Text blocks:", textBlocks.length);
        console.log("[WEBSEARCH] Server tool use:", serverToolUse.length);
        console.log("[WEBSEARCH] Search results:", searchResults.length);
        if (textBlocks.length === 0) {
            // No text response - check if search was attempted
            if (serverToolUse.length > 0 || searchResults.length > 0) {
                return {
                    success: true,
                    output: `Web search was performed but no summary was generated. Raw results: ${JSON.stringify(searchResults, null, 2)}`,
                };
            }
            return {
                success: false,
                output: "",
                error: "No response from web search. Make sure web search is enabled in your Anthropic Console: https://console.anthropic.com/settings/privacy",
            };
        }
        // Combine all text blocks into the result
        // Use empty string join since blocks are already sentence fragments
        const result = textBlocks.map((block) => block.text).join("");
        console.log("[WEBSEARCH] Final result length:", result.length);
        console.log("[WEBSEARCH] Final result preview:", result.slice(0, 200));
        return {
            success: true,
            output: result,
        };
    }
    catch (error) {
        const errorMsg = error instanceof Error ? error.message : String(error);
        // Check for common errors
        if (errorMsg.includes("web_search") && errorMsg.includes("not available")) {
            return {
                success: false,
                output: "",
                error: `Web search is not enabled. Please enable it in your Anthropic Console: https://console.anthropic.com/settings/privacy`,
            };
        }
        return {
            success: false,
            output: "",
            error: `Web search failed: ${errorMsg}`,
        };
    }
}
