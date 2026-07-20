import { z } from "zod";
import type { CoreMessage } from "ai";

// Message roles
export type MessageRole = "user" | "assistant" | "system";

// Simple message schema
export const MessageSchema = z.object({
  id: z.string(),
  role: z.enum(["user", "assistant", "system"]),
  content: z.string(),
  createdAt: z.number(),
});

export type Message = z.infer<typeof MessageSchema>;

// Session schema
export const SessionSchema = z.object({
  id: z.string(),
  messages: z.array(MessageSchema),
  createdAt: z.number(),
  updatedAt: z.number(),
});

export type Session = z.infer<typeof SessionSchema>;

// In-memory session store
let currentSession: Session | null = null;

export const SessionStore = {
  create(): Session {
    currentSession = {
      id: crypto.randomUUID(),
      messages: [],
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    return currentSession;
  },

  get(): Session | null {
    return currentSession;
  },

  getOrCreate(): Session {
    if (!currentSession) {
      return this.create();
    }
    return currentSession;
  },

  addMessage(role: MessageRole, content: string): Message {
    const session = this.getOrCreate();
    const message: Message = {
      id: crypto.randomUUID(),
      role,
      content,
      createdAt: Date.now(),
    };
    session.messages.push(message);
    session.updatedAt = Date.now();
    return message;
  },

  getMessages(): Message[] {
    const session = this.get();
    return session?.messages ?? [];
  },

  // Convert to AI SDK format
  toCoreMessages(): CoreMessage[] {
    return this.getMessages().map((msg) => ({
      role: msg.role,
      content: msg.content,
    }));
  },

  clear(): void {
    currentSession = null;
  },
};
