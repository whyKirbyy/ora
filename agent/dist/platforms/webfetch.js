/**
 * Web Fetch Platform - Fetch content from URLs and convert to readable formats
 *
 * Supports:
 * - Fetching HTML pages and converting to markdown
 * - Fetching plain text content
 * - Returning raw HTML
 *
 * Features:
 * - HTML to Markdown conversion using Turndown
 * - Configurable timeout (max 120s)
 * - Size limit (5MB)
 * - User-Agent spoofing for compatibility
 */
import TurndownService from "turndown";
const MAX_RESPONSE_SIZE = 5 * 1024 * 1024; // 5MB
const DEFAULT_TIMEOUT = 30 * 1000; // 30 seconds
// const MAX_TIMEOUT = 120 * 1000; // 2 minutes - reserved for future configurable timeout
// Cache for fetched URLs (15 minute TTL)
const cache = new Map();
const CACHE_TTL = 15 * 60 * 1000; // 15 minutes
/**
 * Execute a web fetch action
 */
export async function executeWebFetch(action) {
    try {
        // Validate URL
        let url = action.url;
        if (!url.startsWith("http://") && !url.startsWith("https://")) {
            // Try adding https://
            url = "https://" + url;
        }
        // Upgrade HTTP to HTTPS
        if (url.startsWith("http://")) {
            url = url.replace("http://", "https://");
        }
        // Check cache
        const cacheKey = `${url}:${action.format}`;
        const cached = cache.get(cacheKey);
        if (cached && Date.now() - cached.timestamp < CACHE_TTL) {
            return {
                success: true,
                output: formatContent(cached.content, cached.contentType, action.format),
            };
        }
        // Build Accept header based on requested format
        let acceptHeader = "*/*";
        switch (action.format) {
            case "markdown":
                acceptHeader = "text/markdown;q=1.0, text/x-markdown;q=0.9, text/plain;q=0.8, text/html;q=0.7, */*;q=0.1";
                break;
            case "text":
                acceptHeader = "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1";
                break;
            case "html":
                acceptHeader = "text/html;q=1.0, application/xhtml+xml;q=0.9, text/plain;q=0.8, */*;q=0.1";
                break;
        }
        // Fetch with timeout
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), DEFAULT_TIMEOUT);
        const response = await fetch(url, {
            signal: controller.signal,
            headers: {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": acceptHeader,
                "Accept-Language": "en-US,en;q=0.9",
            },
        });
        clearTimeout(timeoutId);
        if (!response.ok) {
            // Check for redirect to different host
            if (response.status >= 300 && response.status < 400) {
                const location = response.headers.get("location");
                if (location) {
                    return {
                        success: false,
                        output: "",
                        error: `Redirect to: ${location}. Please fetch this URL instead.`,
                    };
                }
            }
            return {
                success: false,
                output: "",
                error: `HTTP ${response.status}: ${response.statusText}`,
            };
        }
        // Check content length
        const contentLength = response.headers.get("content-length");
        if (contentLength && parseInt(contentLength) > MAX_RESPONSE_SIZE) {
            return {
                success: false,
                output: "",
                error: `Response too large: ${Math.round(parseInt(contentLength) / 1024 / 1024)}MB (max 5MB)`,
            };
        }
        // Read response
        const arrayBuffer = await response.arrayBuffer();
        if (arrayBuffer.byteLength > MAX_RESPONSE_SIZE) {
            return {
                success: false,
                output: "",
                error: `Response too large: ${Math.round(arrayBuffer.byteLength / 1024 / 1024)}MB (max 5MB)`,
            };
        }
        const content = new TextDecoder().decode(arrayBuffer);
        const contentType = response.headers.get("content-type") || "";
        // Cache the result
        cache.set(cacheKey, { content, contentType, timestamp: Date.now() });
        // Clean old cache entries
        cleanCache();
        const output = formatContent(content, contentType, action.format);
        return {
            success: true,
            output: `URL: ${url}\nContent-Type: ${contentType}\n\n${output}`,
        };
    }
    catch (error) {
        if (error instanceof Error) {
            if (error.name === "AbortError") {
                return {
                    success: false,
                    output: "",
                    error: `Request timed out after ${DEFAULT_TIMEOUT / 1000} seconds`,
                };
            }
            return {
                success: false,
                output: "",
                error: `Fetch failed: ${error.message}`,
            };
        }
        return {
            success: false,
            output: "",
            error: `Fetch failed: ${String(error)}`,
        };
    }
}
/**
 * Format content based on requested format and actual content type
 */
function formatContent(content, contentType, format) {
    const isHtml = contentType.includes("text/html") || contentType.includes("application/xhtml");
    switch (format) {
        case "markdown":
            if (isHtml) {
                return convertHtmlToMarkdown(content);
            }
            return content;
        case "text":
            if (isHtml) {
                return extractTextFromHtml(content);
            }
            return content;
        case "html":
            return content;
        default:
            return content;
    }
}
/**
 * Convert HTML to Markdown using Turndown
 */
function convertHtmlToMarkdown(html) {
    const turndownService = new TurndownService({
        headingStyle: "atx",
        hr: "---",
        bulletListMarker: "-",
        codeBlockStyle: "fenced",
        emDelimiter: "*",
    });
    // Remove script, style, and other non-content elements
    turndownService.remove(["script", "style", "meta", "link", "noscript", "iframe"]);
    try {
        return turndownService.turndown(html);
    }
    catch {
        // If turndown fails, fall back to text extraction
        return extractTextFromHtml(html);
    }
}
/**
 * Extract plain text from HTML by stripping tags
 */
function extractTextFromHtml(html) {
    // Remove script and style content
    let text = html
        .replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, "")
        .replace(/<style\b[^<]*(?:(?!<\/style>)<[^<]*)*<\/style>/gi, "")
        .replace(/<noscript\b[^<]*(?:(?!<\/noscript>)<[^<]*)*<\/noscript>/gi, "");
    // Replace block elements with newlines
    text = text
        .replace(/<\/?(p|div|br|h[1-6]|li|tr|td|th|blockquote|pre)[^>]*>/gi, "\n")
        .replace(/<[^>]+>/g, "") // Remove remaining tags
        .replace(/&nbsp;/g, " ")
        .replace(/&amp;/g, "&")
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'")
        .replace(/\n\s*\n/g, "\n\n") // Collapse multiple newlines
        .trim();
    return text;
}
/**
 * Clean expired cache entries
 */
function cleanCache() {
    const now = Date.now();
    for (const [key, value] of cache.entries()) {
        if (now - value.timestamp > CACHE_TTL) {
            cache.delete(key);
        }
    }
}
