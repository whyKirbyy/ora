import { homedir } from "os";
import { join } from "path";
import { mkdirSync, existsSync } from "fs";
// Global paths for todohub
const HOME = homedir();
const TODOHUB_DIR = join(HOME, ".todohub");
const AUTH_DIR = join(TODOHUB_DIR, "auth");
const SESSIONS_DIR = join(TODOHUB_DIR, "sessions");
const LOGS_DIR = join(TODOHUB_DIR, "logs");
export const Global = {
    path: {
        root: TODOHUB_DIR,
        auth: AUTH_DIR,
        sessions: SESSIONS_DIR,
        logs: LOGS_DIR,
        authToken: join(AUTH_DIR, "token.json"),
    },
    init() {
        const dirs = [TODOHUB_DIR, AUTH_DIR, SESSIONS_DIR, LOGS_DIR];
        for (const dir of dirs) {
            if (!existsSync(dir)) {
                mkdirSync(dir, { recursive: true });
            }
        }
    },
};
