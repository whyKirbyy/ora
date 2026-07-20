import * as p from "@clack/prompts";
import { Auth } from "../auth";
export async function login() {
    p.intro("Anthropic API Key Setup");
    const apiKey = process.env.ANTHROPIC_API_KEY;
    if (apiKey) {
        p.log.success("ANTHROPIC_API_KEY is already set in your environment.");
        p.outro("You can now use 'agent chat' to start chatting with Claude.");
    }
    else {
        p.log.warn("ANTHROPIC_API_KEY environment variable is not set.");
        p.note("export ANTHROPIC_API_KEY=sk-ant-...", "Add this to your shell profile:");
        p.log.info("Get your API key from: https://console.anthropic.com/settings/keys");
        p.outro("Set the environment variable and try again.");
    }
}
export async function logout() {
    p.intro("Logout");
    p.log.info("To remove authentication, unset the ANTHROPIC_API_KEY environment variable:");
    p.note("unset ANTHROPIC_API_KEY", "Run:");
    p.outro("Done.");
}
export async function status() {
    const isAuth = Auth.isAuthenticated();
    if (isAuth) {
        const apiKey = Auth.getApiKey();
        const masked = apiKey.slice(0, 10) + "..." + apiKey.slice(-4);
        p.log.success(`Authenticated with API key: ${masked}`);
    }
    else {
        p.log.warn("Not authenticated. Set ANTHROPIC_API_KEY environment variable.");
        p.log.info("Get your API key from: https://console.anthropic.com/settings/keys");
    }
}
