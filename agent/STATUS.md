# Agent Status Report

## Overview

This document tracks the current state of the todohub agent, comparing it to OpenCode (the reference implementation) and identifying what needs to be fixed.

---

## What We Have (Current Features)

| Feature | Status | Description |
|---------|--------|-------------|
| **ToolFlow** | Partial | Smart tool selection with Haiku |
| **CascadeFlow** | Partial | Cost-optimized model escalation (Haiku -> Sonnet) |
| **Tool Creator** | Partial | Dynamically creates TypeScript tools |
| **Generated Tools** | Partial | Reusable tools with named parameters |
| **Multiple Tool Calls** | Partial | Batch execution per prompt |
| **Basic Tools** | Partial | shell, http, websearch, read/write/list files |
| **Session History** | Basic | Simple conversation memory |

---

## Current Problems (Everything is Half-Baked)

| Feature | Issues |
|---------|--------|
| **ToolFlow** | Doesn't always pick the right tools, creates new tools when existing ones would work |
| **CascadeFlow** | Works but escalates too often (quality threshold unclear) |
| **Tool Creator** | Creates wrong tools (file-based instead of text-based), overwrites existing tools |
| **Generated Tools** | Don't get used properly - LLM doesn't call them correctly |
| **Multiple Tool Calls** | JSON extraction is fragile, CascadeFlow outputs JSON as "final response" instead of executing |
| **Session History** | No compaction, no context management, will overflow on long conversations |
| **Shell Tool** | Works but no permission system, no timeout handling |
| **Read/Write/List** | Basic - no line numbers, no partial reads, no edit (only full rewrite) |

### Specific Bugs Observed:

1. **Tool not reused** - `count_unique_words` existed but ToolFlow said "createTool" anyway
2. **Wrong tool created** - Made a file-based tool instead of text-based
3. **Tool call not executed** - CascadeFlow output JSON but it wasn't run
4. **LLM created temp files** - Workaround because tool was wrong
5. **No final answer** - Response ended with raw JSON, not a human answer

---

## What Needs Fixing (Priority Order)

### P0: Core Loop Fixes

1. **Agent loop** - Tool calls from CascadeFlow must be executed, not returned as text
2. **Tool registry** - Generated tools need to be visible to ToolFlow immediately (hot reload)
3. **ToolFlow prompt** - Must strongly prefer existing tools over creating new ones
4. **Tool creator prompt** - Must create text-based tools, not file-based

### P1: Basic Tools

5. **Edit tool** - Precise file edits (not full rewrites)
6. **Glob tool** - Find files by pattern
7. **Grep tool** - Search file contents with regex
8. **Better Read tool** - Line numbers, partial reads, offset/limit

### P2: Robustness

9. **JSON extraction** - More robust parsing of tool calls from LLM output
10. **Error handling** - Better error messages, retry logic
11. **Timeouts** - Shell command timeouts, API timeouts
12. **Permissions** - Ask before dangerous operations

---

## Comparison: OpenCode vs todohub

### What OpenCode Has That We're Missing

| Feature | Priority | Description |
|---------|----------|-------------|
| **Edit Tool** | HIGH | Precise file edits (not full rewrites) |
| **Glob/Grep** | HIGH | Find files by pattern, search contents |
| **Task/Subagent** | HIGH | Spawn child agents for subtasks |
| **Git Snapshots** | MEDIUM | Undo/redo changes at message level |
| **Session Compaction** | MEDIUM | Auto-summarize long conversations |
| **LSP Integration** | MEDIUM | Diagnostics, hover info for code |
| **MCP Support** | MEDIUM | Model Context Protocol servers |
| **Multi-Provider** | MEDIUM | OpenAI, Gemini, Bedrock, etc. |
| **Batch Tool** | LOW | Parallel execution (we have this partially) |
| **Hooks System** | LOW | file_edited triggers |
| **Session Sharing** | LOW | Cloud sync |

### OpenCode's Core Tools

| Tool | Description | We Have? |
|------|-------------|----------|
| **bash** | Execute shell commands with timeout | Partial |
| **read** | Read file contents with line numbers | Partial |
| **write** | Write/create files | Yes |
| **edit** | Make precise edits to existing files | NO |
| **multiedit** | Edit multiple files in one operation | NO |
| **glob** | Find files matching patterns | NO |
| **grep** | Search file contents with regex | NO |
| **ls** | List directory contents | Yes |
| **task** | Spawn sub-agents for complex tasks | NO |
| **todowrite/todoread** | Track and manage task lists | NO |
| **webfetch** | Fetch web content | Partial |
| **patch** | Apply git-style patches | NO |

### OpenCode's Advanced Features

| Feature | Description | We Have? |
|---------|-------------|----------|
| **Git Snapshots** | Full undo/redo system | NO |
| **Session Compaction** | Auto-summarize on overflow | NO |
| **Task/Subagent System** | Child sessions for subtasks | NO |
| **MCP Integration** | Full MCP client support | NO |
| **LSP Tools** | Diagnostics, hover info | NO |
| **Web/Code Search** | Exa API integration | NO |
| **Session Sharing** | Cloud sync & URLs | NO |
| **Multi-Provider** | 10+ providers | NO (Anthropic only) |
| **Hooks System** | file_edited, session_completed | NO |
| **Plan Agent** | Read-only planning mode | NO |
| **Permission Patterns** | Glob-based bash permissions | NO |
| **Auto Title Gen** | Small model for titles | NO |
| **Keybind System** | 30+ customizable keys | NO |

---

## Architecture Differences

### OpenCode Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Session                              │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────────────┐ │
│  │ Messages│  │Snapshots│  │Compactor│  │ Share/Sync      │ │
│  └─────────┘  └─────────┘  └─────────┘  └─────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                         Agent                                │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────────────┐ │
│  │  build  │  │  plan   │  │ general │  │ custom agents   │ │
│  └─────────┘  └─────────┘  └─────────┘  └─────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                        Provider                              │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────────────┐ │
│  │Anthropic│  │ OpenAI  │  │ Google  │  │ Bedrock/Azure   │ │
│  └─────────┘  └─────────┘  └─────────┘  └─────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                         Tools                                │
│  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌───────┐ │
│  │bash │ │edit │ │read │ │glob │ │grep │ │task │ │  MCP  │ │
│  └─────┘ └─────┘ └─────┘ └─────┘ └─────┘ └─────┘ └───────┘ │
└─────────────────────────────────────────────────────────────┘
```

### Our Architecture (todohub)

```
┌─────────────────────────────────────────────────────────────┐
│                      Session (Basic)                         │
│  ┌─────────────────────────────────────────────────────────┐│
│  │                    Messages Only                         ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    ToolFlow + CascadeFlow                    │
│  ┌─────────────────────┐  ┌─────────────────────────────── ┐│
│  │ToolFlow (Haiku)     │  │CascadeFlow (Haiku->Sonnet)     ││
│  │ - Select tools      │  │ - Quality validation           ││
│  │ - Create new tools  │  │ - Cost optimization            ││
│  └─────────────────────┘  └─────────────────────────────── ┘│
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                        Provider                              │
│  ┌─────────────────────────────────────────────────────────┐│
│  │                   Anthropic Only                         ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   Tools + Platforms                          │
│  ┌───────┐ ┌───────┐ ┌─────────┐ ┌───────────┐ ┌─────────┐ │
│  │ shell │ │ http  │ │websearch│ │read/write │ │generated│ │
│  └───────┘ └───────┘ └─────────┘ └───────────┘ └─────────┘ │
│                                                              │
│  ┌─────────────────────────────────────────────────────────┐│
│  │              Tool Creator (Dynamic)                      ││
│  │  Creates TypeScript tools on-the-fly for computations   ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

---

## Unique Features We Have (That OpenCode Doesn't)

| Feature | Description |
|---------|-------------|
| **ToolFlow** | Intelligent tool selection with small model before main call |
| **CascadeFlow** | Automatic quality-based model escalation |
| **Tool Creator** | Dynamically creates reusable TypeScript tools for computational tasks |

These are genuinely novel features, but they need to work properly first.

---

## Next Steps

### Phase 1: Fix Core Loop (1-2 days)
- [ ] Fix agent loop to execute tool calls from CascadeFlow
- [ ] Fix tool registry hot-reload after creating tools
- [ ] Improve ToolFlow prompt to prefer existing tools
- [ ] Fix Tool Creator to make text-based tools

### Phase 2: Add Essential Tools (2-3 days)
- [ ] Implement Edit tool (precise edits)
- [ ] Implement Glob tool (file pattern matching)
- [ ] Implement Grep tool (content search)
- [ ] Improve Read tool (line numbers, offsets)

### Phase 3: Robustness (1-2 days)
- [ ] Better JSON extraction from LLM output
- [ ] Add timeouts to shell commands
- [ ] Add permission system for dangerous operations
- [ ] Better error handling and retry logic

### Phase 4: Advanced Features (future)
- [ ] Task/Subagent system
- [ ] Git snapshots for undo/redo
- [ ] Session compaction
- [ ] Multi-provider support
- [ ] MCP integration

---

## File Structure

```
agent/
├── src/
│   ├── agent/           # Main agent loop (ToolFlow + CascadeFlow)
│   ├── cli/             # CLI commands (chat, auth)
│   ├── platforms/       # Execution platforms (shell, http, websearch, generated)
│   ├── tools/           # Tool loader and registry
│   ├── tool-creator/    # Dynamic tool creation
│   ├── session/         # Conversation history
│   ├── auth/            # API key management
│   ├── provider/        # Anthropic client
│   └── util/            # Debug utilities
├── tools/
│   ├── *.json           # Static tool definitions
│   └── generated/       # Dynamically created tools
└── STATUS.md            # This file
```

---

*Last updated: December 2024*
