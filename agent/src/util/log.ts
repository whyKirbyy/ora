// Simple logging utility

type LogLevel = "debug" | "info" | "warn" | "error";

const LEVEL_PRIORITY: Record<LogLevel, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
};

let currentLevel: LogLevel = "info";

export const Log = {
  setLevel(level: LogLevel) {
    currentLevel = level;
  },

  debug(...args: unknown[]) {
    if (LEVEL_PRIORITY.debug >= LEVEL_PRIORITY[currentLevel]) {
      console.debug("[DEBUG]", ...args);
    }
  },

  info(...args: unknown[]) {
    if (LEVEL_PRIORITY.info >= LEVEL_PRIORITY[currentLevel]) {
      console.info("[INFO]", ...args);
    }
  },

  warn(...args: unknown[]) {
    if (LEVEL_PRIORITY.warn >= LEVEL_PRIORITY[currentLevel]) {
      console.warn("[WARN]", ...args);
    }
  },

  error(...args: unknown[]) {
    if (LEVEL_PRIORITY.error >= LEVEL_PRIORITY[currentLevel]) {
      console.error("[ERROR]", ...args);
    }
  },
};
