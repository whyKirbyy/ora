// Simple logging utility
const LEVEL_PRIORITY = {
    debug: 0,
    info: 1,
    warn: 2,
    error: 3,
};
let currentLevel = "info";
export const Log = {
    setLevel(level) {
        currentLevel = level;
    },
    debug(...args) {
        if (LEVEL_PRIORITY.debug >= LEVEL_PRIORITY[currentLevel]) {
            console.debug("[DEBUG]", ...args);
        }
    },
    info(...args) {
        if (LEVEL_PRIORITY.info >= LEVEL_PRIORITY[currentLevel]) {
            console.info("[INFO]", ...args);
        }
    },
    warn(...args) {
        if (LEVEL_PRIORITY.warn >= LEVEL_PRIORITY[currentLevel]) {
            console.warn("[WARN]", ...args);
        }
    },
    error(...args) {
        if (LEVEL_PRIORITY.error >= LEVEL_PRIORITY[currentLevel]) {
            console.error("[ERROR]", ...args);
        }
    },
};
