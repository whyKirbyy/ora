// Simple auth check for API key
export const Auth = {
  isAuthenticated(): boolean {
    return !!process.env.ANTHROPIC_API_KEY;
  },

  getApiKey(): string | undefined {
    return process.env.ANTHROPIC_API_KEY;
  },
};
