# Concive

A zero-dependency local AI workspace built with Python's standard library and vanilla HTML/CSS/JS that connects directly to your local **Ollama** server (default model: `lfm2.5-thinking:latest`).

## Features

- **Zero external dependencies & offline UI** — runs locally against Ollama (`http://localhost:11434`) with no API keys or external CDNs.
- **Minimal white workspace** — collapsible left sidebar with live Ollama status, model switcher, system prompt, and session metrics (messages, latency, total tokens, tokens/sec).
- **Adaptive prompt composer** — centered rectangular box on new chats with **Chat / Deep work** mode toggle, **+**, **Think** toggle (off by default), **Mic** button (UI placeholder), and nested **Model + Effort** picker (`Low`, `Medium`, `High`, `Extra`, `Max`). Transitions to a compact single-row pill once a conversation starts, with the model picker docked below.
- **Incognito mode** — top-right toggle for empty sessions (*"Now session in silence"*).
- **Live thinking & processing UI** — 3 pulsing terracotta dots, shimmering live step summary, elapsed timer, and an expandable white reasoning card (`Thought for Xs ›`).
- **Clean editorial responses** — boxless serif assistant outputs, neutral gray prompt bubbles, markdown rendering with code copy buttons, non-locking auto-scroll while streaming, and a square stop button.
- **Mid-chat model switch indicator** — wavy divider showing `Switched to <model>` whenever you change models in an active conversation.
- **Message action bars** — always visible on the latest assistant response and on hover for earlier turns / user prompts:
  - **Assistant:** Copy, Read aloud (`speechSynthesis`), Good/Bad response, Retry, `•••` menu (**Branch in new chat** & **Response details**), and timestamp.
  - **User:** Copy and inline **Edit** (Save & Send to regenerate).
- **Chat header options (`⋮`)** — Rename (inline), Pin, Add to favorites, Archive, and Delete (with confirmation modal including an optional uploaded-media checkbox).
- **Side chat & Fresh chat split pane** — replaces Incognito once a chat starts:
  - **Side chat** (speech bubble with `+`) starts with the main chat's context so far.
  - **Fresh chat** (plain speech bubble) starts with no main chat context.
  - Supports multiple tabs, expand/collapse panel, live streaming against Ollama, full message action bars, and serial tracking (**`M1`**, **`S1-1`**, **`F1-1`**).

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

## Contributors

- [proj-sketch](https://github.com/proj-sketch) (dashflow)
- [atharv-tyagi1](https://github.com/atharv-tyagi1) (Atharv Tyagi)
