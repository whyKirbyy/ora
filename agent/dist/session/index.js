import { z } from "zod";
// Simple message schema
export const MessageSchema = z.object({
    id: z.string(),
    role: z.enum(["user", "assistant", "system"]),
    content: z.string(),
    createdAt: z.number(),
});
// Session schema
export const SessionSchema = z.object({
    id: z.string(),
    messages: z.array(MessageSchema),
    createdAt: z.number(),
    updatedAt: z.number(),
});
// In-memory session store
let currentSession = null;
export const SessionStore = {
    create() {
        currentSession = {
            id: crypto.randomUUID(),
            messages: [],
            createdAt: Date.now(),
            updatedAt: Date.now(),
        };
        return currentSession;
    },
    get() {
        return currentSession;
    },
    getOrCreate() {
        if (!currentSession) {
            return this.create();
        }
        return currentSession;
    },
    addMessage(role, content) {
        const session = this.getOrCreate();
        const message = {
            id: crypto.randomUUID(),
            role,
            content,
            createdAt: Date.now(),
        };
        session.messages.push(message);
        session.updatedAt = Date.now();
        return message;
    },
    getMessages() {
        const session = this.get();
        return session?.messages ?? [];
    },
    // Convert to AI SDK format
    toCoreMessages() {
        return this.getMessages().map((msg) => ({
            role: msg.role,
            content: msg.content,
        }));
    },
    clear() {
        currentSession = null;
    },
};
