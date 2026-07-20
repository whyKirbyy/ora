/**
 * Execute an HTTP request
 */
export async function executeHttp(action) {
    try {
        const options = {
            method: action.method,
            headers: action.headers,
        };
        if (action.body && (action.method === "POST" || action.method === "PUT")) {
            options.body = action.body;
        }
        const response = await fetch(action.url, options);
        const contentType = response.headers.get("content-type") || "";
        let output;
        if (contentType.includes("application/json")) {
            const json = await response.json();
            output = JSON.stringify(json, null, 2);
        }
        else {
            output = await response.text();
        }
        if (!response.ok) {
            return {
                success: false,
                output,
                error: `HTTP ${response.status}: ${response.statusText}`,
            };
        }
        return {
            success: true,
            output,
        };
    }
    catch (error) {
        const err = error;
        return {
            success: false,
            output: "",
            error: err.message || "HTTP request failed",
        };
    }
}
