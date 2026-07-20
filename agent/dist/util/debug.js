/**
 * Debug output formatting utilities
 * Provides clear, readable debug output for the agent flow
 */
// ANSI color codes
const c = {
    reset: "\x1b[0m",
    bold: "\x1b[1m",
    dim: "\x1b[2m",
    // Colors
    red: "\x1b[31m",
    green: "\x1b[32m",
    yellow: "\x1b[33m",
    blue: "\x1b[34m",
    magenta: "\x1b[35m",
    cyan: "\x1b[36m",
    white: "\x1b[37m",
    // Backgrounds
    bgBlue: "\x1b[44m",
    bgMagenta: "\x1b[45m",
    bgCyan: "\x1b[46m",
    bgGreen: "\x1b[42m",
    bgYellow: "\x1b[43m",
};
/**
 * Create a colored string
 */
function color(text, ...codes) {
    return codes.join("") + text + c.reset;
}
/**
 * Create a box around text
 */
function box(title, content, borderColor = c.dim) {
    const width = 80;
    const line = "─".repeat(width - 2);
    const titlePadded = ` ${title} `;
    const titleLine = "─".repeat(Math.floor((width - titlePadded.length - 2) / 2));
    const header = borderColor + "┌" + titleLine + c.reset +
        color(titlePadded, c.bold) +
        borderColor + titleLine + "─┐" + c.reset;
    const footer = borderColor + "└" + line + "┘" + c.reset;
    // Wrap content lines
    const contentLines = content.split("\n").map(line => {
        return borderColor + "│" + c.reset + " " + line;
    });
    return [header, ...contentLines, footer].join("\n");
}
/**
 * Debug formatter for agent operations
 */
export const Debug = {
    /**
     * Section header for a new phase
     */
    section(title, subtitle) {
        console.log("\n" + color("═".repeat(80), c.dim));
        console.log(color(`  ${title}`, c.bold, c.cyan));
        if (subtitle) {
            console.log(color(`  ${subtitle}`, c.dim));
        }
        console.log(color("═".repeat(80), c.dim));
    },
    /**
     * Show a prompt being sent to the model
     */
    prompt(label, model, content) {
        console.log("\n" + color(`┌─ ${label} `, c.yellow) + color(`[${model}]`, c.dim));
        console.log(color("│", c.yellow));
        // Indent and limit content
        const lines = content.split("\n");
        const maxLines = 50;
        const displayLines = lines.slice(0, maxLines);
        for (const line of displayLines) {
            console.log(color("│ ", c.yellow) + line);
        }
        if (lines.length > maxLines) {
            console.log(color("│ ", c.yellow) + color(`... (${lines.length - maxLines} more lines)`, c.dim));
        }
        console.log(color("│", c.yellow));
        console.log(color("└─────────────────────────────────────", c.yellow));
    },
    /**
     * Show a response from the model
     */
    response(label, content, timing) {
        const timeStr = timing ? color(` (${timing}ms)`, c.dim) : "";
        console.log("\n" + color(`┌─ ${label}`, c.green) + timeStr);
        console.log(color("│", c.green));
        const lines = content.split("\n");
        const maxLines = 30;
        const displayLines = lines.slice(0, maxLines);
        for (const line of displayLines) {
            console.log(color("│ ", c.green) + line);
        }
        if (lines.length > maxLines) {
            console.log(color("│ ", c.green) + color(`... (${lines.length - maxLines} more lines)`, c.dim));
        }
        console.log(color("│", c.green));
        console.log(color("└─────────────────────────────────────", c.green));
    },
    /**
     * Show tool/action execution
     */
    action(platform, details) {
        console.log("\n" + color(`▶ EXECUTING: ${platform}`, c.magenta, c.bold));
        for (const [key, value] of Object.entries(details)) {
            const valueStr = typeof value === "string" ? value : JSON.stringify(value);
            console.log(color(`  ${key}: `, c.dim) + valueStr);
        }
    },
    /**
     * Show tool result
     */
    result(success, output, error) {
        const icon = success ? "✓" : "✗";
        const clr = success ? c.green : c.red;
        const label = success ? "SUCCESS" : "FAILED";
        console.log("\n" + color(`${icon} ${label}`, clr, c.bold));
        if (error) {
            console.log(color(`  Error: ${error}`, c.red));
        }
        if (output) {
            const lines = output.split("\n").slice(0, 20);
            for (const line of lines) {
                console.log(color("  │ ", c.dim) + line);
            }
            if (output.split("\n").length > 20) {
                console.log(color("  │ ", c.dim) + color("... (truncated)", c.dim));
            }
        }
    },
    /**
     * Show a key-value info line
     */
    info(label, value) {
        console.log(color(`  ${label}: `, c.dim) + value);
    },
    /**
     * Show iteration/step marker
     */
    step(iteration, description) {
        console.log("\n" + color(`━━━ Step ${iteration}: ${description} ━━━`, c.blue, c.bold));
    },
    /**
     * Simple message
     */
    log(message) {
        console.log(color("  " + message, c.dim));
    },
};
