/**
 * Filesystem Platform - Read, write, edit files with proper error handling
 *
 * Operations:
 * - read: Read file contents with optional line numbers and offset/limit
 * - write: Write/create files
 * - edit: Precise string replacement edits (not full rewrites)
 * - glob: Find files matching patterns
 * - grep: Search file contents with regex
 * - list: List directory contents
 */
import * as fs from "fs/promises";
import * as path from "path";
/**
 * Execute a filesystem action
 */
export async function executeFilesystem(action) {
    try {
        switch (action.operation) {
            case "read":
                return await readFile(action.path ?? ".", action.offset, action.limit, action.lineNumbers);
            case "write":
                return await writeFile(action.path ?? "", action.content ?? "");
            case "edit":
                return await editFile(action.path ?? "", action.oldString ?? "", action.newString ?? "", action.replaceAll);
            case "glob":
                return await globFiles(action.path ?? ".", action.pattern ?? "*");
            case "grep":
                return await grepFiles(action.path ?? ".", action.pattern ?? "", action.include ?? "*");
            case "list":
                return await listDirectory(action.path ?? ".");
            default:
                return {
                    success: false,
                    output: "",
                    error: `Unknown operation: ${action.operation}`,
                };
        }
    }
    catch (error) {
        return {
            success: false,
            output: "",
            error: error instanceof Error ? error.message : String(error),
        };
    }
}
/**
 * Read file contents with optional line numbers and offset/limit
 */
async function readFile(filePath, offset, limit, lineNumbers) {
    const resolvedPath = resolvePath(filePath);
    // Check if file exists
    try {
        await fs.access(resolvedPath);
    }
    catch {
        return {
            success: false,
            output: "",
            error: `File not found: ${filePath}`,
        };
    }
    const content = await fs.readFile(resolvedPath, "utf-8");
    const lines = content.split("\n");
    // Apply offset and limit
    const startOffset = offset ?? 0;
    const lineLimit = limit ?? lines.length;
    const selectedLines = lines.slice(startOffset, startOffset + lineLimit);
    // Format with line numbers if requested (default true)
    const showLineNumbers = lineNumbers !== false;
    let output;
    if (showLineNumbers) {
        const maxLineNum = startOffset + selectedLines.length;
        const padWidth = String(maxLineNum).length;
        output = selectedLines
            .map((line, i) => {
            const lineNum = String(startOffset + i + 1).padStart(padWidth, " ");
            return `${lineNum}\t${line}`;
        })
            .join("\n");
    }
    else {
        output = selectedLines.join("\n");
    }
    // Add file info header
    const totalLines = lines.length;
    const showing = selectedLines.length;
    const header = `File: ${filePath} (${totalLines} lines total, showing ${startOffset + 1}-${startOffset + showing})`;
    return {
        success: true,
        output: `${header}\n${"─".repeat(Math.min(header.length, 80))}\n${output}`,
    };
}
/**
 * Write content to a file
 */
async function writeFile(filePath, content) {
    const resolvedPath = resolvePath(filePath);
    // Ensure directory exists
    const dir = path.dirname(resolvedPath);
    await fs.mkdir(dir, { recursive: true });
    await fs.writeFile(resolvedPath, content, "utf-8");
    const lines = content.split("\n").length;
    return {
        success: true,
        output: `Wrote ${lines} lines to ${filePath}`,
    };
}
/**
 * Edit a file using precise string replacement
 * This is the key feature - allows targeted edits without rewriting the whole file
 */
async function editFile(filePath, oldString, newString, replaceAll) {
    const resolvedPath = resolvePath(filePath);
    // Read existing content
    let content;
    try {
        content = await fs.readFile(resolvedPath, "utf-8");
    }
    catch {
        return {
            success: false,
            output: "",
            error: `File not found: ${filePath}`,
        };
    }
    // Check if oldString exists in the file
    if (!content.includes(oldString)) {
        // Find similar matches to help with debugging
        const lines = content.split("\n");
        const firstWord = oldString.split(/\s+/)[0];
        const similarLines = lines
            .map((line, i) => ({ line, num: i + 1 }))
            .filter(({ line }) => line.includes(firstWord))
            .slice(0, 3);
        let hint = "";
        if (similarLines.length > 0) {
            hint = "\n\nPossible similar lines:\n" +
                similarLines.map(({ line, num }) => `  Line ${num}: ${line.slice(0, 80)}${line.length > 80 ? "..." : ""}`).join("\n");
        }
        return {
            success: false,
            output: "",
            error: `oldString not found in file: ${filePath}${hint}`,
        };
    }
    // Check for multiple matches
    const matches = content.split(oldString).length - 1;
    if (matches > 1 && !replaceAll) {
        return {
            success: false,
            output: "",
            error: `oldString found ${matches} times in file. Use replaceAll: true to replace all, or provide more context to uniquely identify the match.`,
        };
    }
    // Perform replacement
    let newContent;
    if (replaceAll) {
        newContent = content.split(oldString).join(newString);
    }
    else {
        newContent = content.replace(oldString, newString);
    }
    // Write back
    await fs.writeFile(resolvedPath, newContent, "utf-8");
    const replacements = replaceAll ? matches : 1;
    return {
        success: true,
        output: `Edited ${filePath}: replaced ${replacements} occurrence(s)`,
    };
}
/**
 * Find files matching glob patterns
 */
async function globFiles(basePath, pattern) {
    const resolvedPath = resolvePath(basePath);
    // Simple glob implementation
    // For now, use a basic recursive search with pattern matching
    const files = await findFilesRecursive(resolvedPath, pattern);
    if (files.length === 0) {
        return {
            success: true,
            output: `No files matching pattern: ${pattern}`,
        };
    }
    // Sort by modification time (most recent first)
    const filesWithStats = await Promise.all(files.map(async (file) => {
        try {
            const stat = await fs.stat(file);
            return { file, mtime: stat.mtime };
        }
        catch {
            return { file, mtime: new Date(0) };
        }
    }));
    filesWithStats.sort((a, b) => b.mtime.getTime() - a.mtime.getTime());
    const output = filesWithStats
        .map(({ file }) => path.relative(resolvedPath, file) || file)
        .join("\n");
    return {
        success: true,
        output: `Found ${files.length} file(s) matching "${pattern}":\n${output}`,
    };
}
/**
 * Search file contents with regex
 */
async function grepFiles(basePath, pattern, include) {
    const resolvedPath = resolvePath(basePath);
    // Find files to search
    const files = await findFilesRecursive(resolvedPath, include);
    const results = [];
    const regex = new RegExp(pattern, "g");
    for (const file of files) {
        try {
            const content = await fs.readFile(file, "utf-8");
            const lines = content.split("\n");
            for (let i = 0; i < lines.length; i++) {
                if (regex.test(lines[i])) {
                    results.push({
                        file: path.relative(resolvedPath, file) || file,
                        line: i + 1,
                        content: lines[i].trim().slice(0, 200),
                    });
                    regex.lastIndex = 0; // Reset regex state
                }
            }
        }
        catch {
            // Skip unreadable files
        }
    }
    if (results.length === 0) {
        return {
            success: true,
            output: `No matches found for pattern: ${pattern}`,
        };
    }
    // Group by file
    const byFile = new Map();
    for (const result of results) {
        const existing = byFile.get(result.file) || [];
        existing.push(result);
        byFile.set(result.file, existing);
    }
    const output = Array.from(byFile.entries())
        .map(([file, matches]) => {
        const matchLines = matches
            .map((m) => `  ${m.line}: ${m.content}`)
            .join("\n");
        return `${file}:\n${matchLines}`;
    })
        .join("\n\n");
    return {
        success: true,
        output: `Found ${results.length} match(es) in ${byFile.size} file(s):\n\n${output}`,
    };
}
/**
 * List directory contents
 */
async function listDirectory(dirPathArg) {
    const dirPath = resolvePath(dirPathArg);
    try {
        const entries = await fs.readdir(dirPath, { withFileTypes: true });
        const items = await Promise.all(entries.map(async (entry) => {
            const fullPath = path.join(dirPath, entry.name);
            try {
                const stat = await fs.stat(fullPath);
                const isDir = entry.isDirectory();
                const size = isDir ? "-" : formatSize(stat.size);
                const mtime = stat.mtime.toISOString().split("T")[0];
                return {
                    name: entry.name + (isDir ? "/" : ""),
                    size,
                    mtime,
                    isDir,
                };
            }
            catch {
                return {
                    name: entry.name,
                    size: "?",
                    mtime: "?",
                    isDir: entry.isDirectory(),
                };
            }
        }));
        // Sort: directories first, then alphabetically
        items.sort((a, b) => {
            if (a.isDir && !b.isDir)
                return -1;
            if (!a.isDir && b.isDir)
                return 1;
            return a.name.localeCompare(b.name);
        });
        const output = items
            .map((item) => `${item.mtime}  ${item.size.padStart(10)}  ${item.name}`)
            .join("\n");
        return {
            success: true,
            output: `Directory: ${dirPathArg}\n${"─".repeat(60)}\n${output}`,
        };
    }
    catch (error) {
        return {
            success: false,
            output: "",
            error: error instanceof Error ? error.message : "Failed to list directory",
        };
    }
}
// ============================================================================
// Helper functions
// ============================================================================
/**
 * Resolve a path relative to current working directory
 */
function resolvePath(filePath) {
    if (path.isAbsolute(filePath)) {
        return filePath;
    }
    return path.resolve(process.cwd(), filePath);
}
/**
 * Format file size in human-readable format
 */
function formatSize(bytes) {
    if (bytes < 1024)
        return `${bytes}B`;
    if (bytes < 1024 * 1024)
        return `${(bytes / 1024).toFixed(1)}K`;
    if (bytes < 1024 * 1024 * 1024)
        return `${(bytes / 1024 / 1024).toFixed(1)}M`;
    return `${(bytes / 1024 / 1024 / 1024).toFixed(1)}G`;
}
/**
 * Simple glob pattern matching
 * Supports: * (any chars), ** (recursive), ? (single char)
 */
function matchGlob(pattern, filename) {
    // Convert glob to regex
    let regex = pattern
        .replace(/\*\*/g, "{{GLOBSTAR}}")
        .replace(/\*/g, "[^/]*")
        .replace(/\?/g, ".")
        .replace(/{{GLOBSTAR}}/g, ".*");
    // Anchor the pattern
    regex = `^${regex}$`;
    try {
        return new RegExp(regex).test(filename);
    }
    catch {
        return false;
    }
}
/**
 * Recursively find files matching a glob pattern
 */
async function findFilesRecursive(basePath, pattern) {
    const results = [];
    const isRecursive = pattern.includes("**");
    async function walk(dir, depth = 0) {
        // Limit depth for non-recursive patterns
        if (!isRecursive && depth > 0)
            return;
        try {
            const entries = await fs.readdir(dir, { withFileTypes: true });
            for (const entry of entries) {
                const fullPath = path.join(dir, entry.name);
                const relativePath = path.relative(basePath, fullPath);
                // Skip common non-code directories
                if (entry.isDirectory()) {
                    if (["node_modules", ".git", "dist", "build", ".next", "__pycache__"].includes(entry.name)) {
                        continue;
                    }
                    await walk(fullPath, depth + 1);
                }
                else {
                    // Check if file matches pattern
                    if (matchGlob(pattern, entry.name) || matchGlob(pattern, relativePath)) {
                        results.push(fullPath);
                    }
                }
            }
        }
        catch {
            // Skip unreadable directories
        }
    }
    await walk(basePath);
    return results;
}
