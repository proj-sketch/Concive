# Concive by Ramanujan

A zero-dependency local AI workspace built with Python's standard library and vanilla HTML/CSS/JS that connects directly to your local **Ollama** server (default model: `lfm2.5-thinking:latest`).

## Implemented Features (End-to-End)

- **Zero external dependencies & offline UI** — runs locally against Ollama (`http://localhost:11434`) with no API keys or external CDNs.
- **Hardened Python API (`app.py`)** — validates JSON object bodies, `Content-Length` (1 MiB limit), `model`, `messages` roles/content, `mode`, and `effort`; safely handles streaming disconnects, mid-stream upstream NDJSON errors, and final un-terminated NDJSON lines.
- **Dual-mode left sidebar (`Ctrl+Shift+S`)** — contracted `54px` rail (New chat, Search, Recent 5 popover, Plugins & Skills) and expanded `268px` panel with collapsible **Pinned**, **Chats**, **Archived**, and **Server & Settings** sections.
- **Multi-chat persistence** — saves non-incognito conversations in browser `localStorage` (`concive_chats_v1`), including per-chat model restoration, response metadata, thinking traces, and flags.
- **Request isolation & error consistency** — conversation generation tokens prevent stale streaming/title callbacks from mutating a switched or reset chat. Failed or aborted turns preserve the user prompt consistently with inline error states and a working Retry action.
- **Real branching** — **Branch in new chat** creates a brand-new persisted chat ID with a copied prefix through the selected assistant response without modifying the original chat.
- **Adaptive composer & real controls** — transitions from a centered rectangle to a compact active-chat pill. **Effort** (`Low` / `Medium` / `High` / `Extra` / `Max`) maps to Ollama `options` (`temperature`, `num_predict`, `num_ctx`). **Deep work** opens a dedicated workspace view and sends structured-reasoning system instructions plus execution profile (`Turbo` / `Balanced` / `Careful`) to Ollama. **Show thinking traces** controls display visibility only and reflects model capabilities from `/api/show`.
- **Parallel AI chat titles (`POST /api/title`)** — uses the active chat's model with a small output-token limit (`num_predict: 64`) in parallel with response streaming; never overwrites manual renames.
- **Incognito mode** — empty-session toggle (*"Now session in silence"*); incognito chats are not saved to `localStorage`.
- **Live processing UI & editorial output** — pulsing terracotta dots, shimmering live step summary, elapsed timer, expandable thought card, boxless serif responses, markdown rendering with code copy buttons, non-locking auto-scroll, and square stop button.
- **Message action bars** — always visible on the latest assistant response and on hover for earlier turns/prompts: Copy, Read aloud (`speechSynthesis`), Good/Bad, Retry, `•••` (**Branch in new chat** & **Response details**), timestamp, and inline user **Edit** (**Save & Send**).
- **Split-pane Side chat & Fresh chat** — context-seeded (**Side chat**, `S1`) and context-free (**Fresh chat**, `F1`) tabs streaming live against Ollama with independent actions and serial tags (`M1`, `S1-1`, `F1-1`).

## UI-Only Placeholders

The following controls are currently frontend placeholders and do not yet invoke backend logic:

- Composer **`+` attachment menu** (*Upload file*, *Add image*, *Add context*)
- **Mic** voice input button (main chat, side chats, and Deep work)
- **Plugins & Skills** modal (*Local Files*, *Web Search*, *Custom Skills*)
- **Automations**, **Open IDE**, and environment/folder/checkout pills in **Deep work**
- **Delete uploaded media** checkbox inside the delete confirmation modal

## Quick Start

1. Make sure [Ollama](https://ollama.com/) is installed and running:
   ```bash
   ollama serve
   ```
2. Pull the default model (or any other Ollama model):
   ```bash
   ollama pull lfm2.5-thinking:latest
   ```
3. Run the Concive server:
   ```bash
   python app.py
   ```
4. Open [http://localhost:8000](http://localhost:8000) in your browser.

## Running Tests

```bash
python -m unittest discover -s tests -v
node --test tests/test_frontend.mjs
```
