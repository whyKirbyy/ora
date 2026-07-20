// Simple auth check for API key
export const Auth = {
    isAuthenticated() {
        return !!process.env.ANTHROPIC_API_KEY;
    },
    getApiKey() {
        return process.env.ANTHROPIC_API_KEY;
    },
};
