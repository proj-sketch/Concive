import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const indexPath = path.resolve(import.meta.dirname, "..", "index.html");
const html = fs.readFileSync(indexPath, "utf8");
const scriptMatch = html.match(/<script>([\s\S]*)<\/script>/);
assert.ok(scriptMatch, "index.html should contain an inline <script> block");
const scriptSource = scriptMatch[1];

function extractFunction(name) {
  const start = scriptSource.indexOf(`function ${name}(`);
  assert.ok(start !== -1, `Expected function ${name} in index.html`);
  let depth = 0;
  let inBrace = false;
  for (let i = start; i < scriptSource.length; i++) {
    const ch = scriptSource[i];
    if (ch === "{") {
      depth++;
      inBrace = true;
    } else if (ch === "}") {
      depth--;
      if (inBrace && depth === 0) {
        return scriptSource.slice(start, i + 1);
      }
    }
  }
  throw new Error(`Unclosed function ${name}`);
}

test("inline script in index.html parses cleanly with zero syntax errors", () => {
  assert.doesNotThrow(() => new vm.Script(scriptSource, { filename: "index.html" }));
});

test("createNdjsonStreamParser handles split chunks and flushes trailing record", () => {
  const ctx = {};
  vm.createContext(ctx);
  vm.runInContext(extractFunction("createNdjsonStreamParser"), ctx);

  const chunks = [];
  const parser = ctx.createNdjsonStreamParser((obj) => chunks.push(obj));
  parser.push('{"message":{"content":"Hel');
  parser.push('lo"}}\n{"message":{"content":" world"}}\n{"done":true');
  parser.push("}");
  parser.flush();

  assert.equal(chunks.length, 3);
  assert.equal(chunks[0].message.content, "Hello");
  assert.equal(chunks[1].message.content, " world");
  assert.equal(chunks[2].done, true);
});

test("createNdjsonStreamParser throws on malformed JSON", () => {
  const ctx = {};
  vm.createContext(ctx);
  vm.runInContext(extractFunction("createNdjsonStreamParser"), ctx);

  const parser = ctx.createNdjsonStreamParser(() => {});
  assert.throws(() => parser.push("{not-json}\n"), { name: "SyntaxError" });
});

test("createBranchChatRecord creates a new chat without mutating the original", () => {
  const ctx = { getActiveModel: () => "lfm2.5-thinking:latest" };
  vm.createContext(ctx);
  vm.runInContext(extractFunction("createBranchChatRecord"), ctx);

  const original = {
    id: "chat-orig",
    title: "Architecture Discussion",
    model: "qwen3.5:4b",
    messages: [
      { role: "user", content: "First prompt" },
      { role: "assistant", content: "First answer", meta: { evalCount: 10 }, thinking: "thought 1" },
      { role: "user", content: "Second prompt" },
      { role: "assistant", content: "Second answer", meta: { evalCount: 25 } },
    ],
  };

  const branch = ctx.createBranchChatRecord(original, 1, "chat-branch-1");
  assert.equal(branch.id, "chat-branch-1");
  assert.notEqual(branch.id, original.id);
  assert.equal(branch.title, "Architecture Discussion (branch)");
  assert.equal(branch.model, "qwen3.5:4b");
  assert.equal(branch.messages.length, 2);
  assert.equal(branch.totalTokens, 10);
  assert.equal(branch.branchedFrom.chatId, "chat-orig");
  assert.equal(branch.branchedFrom.msgIndex, 1);

  // Mutating the branch must leave the original intact.
  branch.messages[1].content = "Edited branch answer";
  branch.messages[1].meta.evalCount = 999;
  assert.equal(original.messages.length, 4);
  assert.equal(original.messages[1].content, "First answer");
  assert.equal(original.messages[1].meta.evalCount, 10);
});

test("isCurrentRequest blocks stale callbacks after chat switch or reset", () => {
  const ctx = { state: { chatGen: 2, activeChatId: "chat-A" } };
  vm.createContext(ctx);
  vm.runInContext(extractFunction("isCurrentRequest"), ctx);

  assert.equal(ctx.isCurrentRequest(2, "chat-A"), true);
  // Switching chat increments chatGen and changes activeChatId.
  ctx.state.chatGen = 3;
  ctx.state.activeChatId = "chat-B";
  assert.equal(ctx.isCurrentRequest(2, "chat-A"), false);
  assert.equal(ctx.isCurrentRequest(3, "chat-A"), false);
  assert.equal(ctx.isCurrentRequest(3, "chat-B"), true);
});

test("parseChatIdFromPath extracts valid unique chat IDs and rejects invalid paths", () => {
  const ctx = {};
  vm.createContext(ctx);
  vm.runInContext(extractFunction("parseChatIdFromPath"), ctx);

  assert.equal(ctx.parseChatIdFromPath("/chat/c-9f2k8a1b"), "c-9f2k8a1b");
  assert.equal(ctx.parseChatIdFromPath("/chat/chat-1700-ab12/"), "chat-1700-ab12");
  assert.equal(ctx.parseChatIdFromPath("/"), null);
  assert.equal(ctx.parseChatIdFromPath("/chat/"), null);
  assert.equal(ctx.parseChatIdFromPath("/chat/a/b"), null);
  assert.equal(ctx.parseChatIdFromPath("/chat/../app.py"), null);
});

test("extractBottomCitations moves unique domain pills to bottom row and preserves code spans", () => {
  const ctx = {};
  vm.createContext(ctx);
  vm.runInContext(extractFunction("escapeHtml"), ctx);
  vm.runInContext(extractFunction("extractBottomCitations"), ctx);

  const sources = [
    { domain: "livemint.com", url: "https://www.livemint.com/holi-2026", title: "Holika Dahan 2026", published: "Mar 01, 2026" },
    { domain: "economictimes.indiatimes.com", url: "https://economictimes.indiatimes.com/holi-2027", title: "Holi 2027", published: "Jan 01, 2027" },
    { domain: "livemint.com", url: "https://www.livemint.com/holi-2026-alt", title: "Holika Dahan Alt" },
  ];

  const { text, footer } = ctx.extractBottomCitations(
    "Holika Dahan 2026 was March 3 [1], [3]. Holika Dahan 2027 is March 21. [2] Example: <code>arr[1]</code>.",
    sources
  );
  assert.equal(text, "Holika Dahan 2026 was March 3. Holika Dahan 2027 is March 21. Example: <code>arr[1]</code>.");
  assert.equal(footer.startsWith('<div class="cite-refs-row">'), true);
  assert.equal((footer.match(/>livemint\.com<\/a>/g) || []).length, 1);
  assert.equal((footer.match(/>economictimes\.indiatimes\.com<\/a>/g) || []).length, 1);
});

test("getThinkControlState maps capability metadata honestly across effort, toggle, always, and none", () => {
  const ctx = {};
  vm.createContext(ctx);
  vm.runInContext(extractFunction("getThinkControlState"), ctx);

  // Effort-managed (e.g. Groq gpt-oss-120b)
  const eff = ctx.getThinkControlState({ thinking_mode: "effort", thinking_values: ["low", "medium", "high"] }, false);
  assert.equal(eff.disabled, false);
  assert.equal(eff.effortManaged, true);
  assert.equal(eff.sendThink, null);

  // Toggleable (e.g. Groq qwen/qwen3.8-27b or Ollama qwen3.5:2b)
  const togOff = ctx.getThinkControlState({ thinking_mode: "toggle" }, false);
  assert.equal(togOff.disabled, false);
  assert.equal(togOff.active, false);
  assert.equal(togOff.sendThink, false);
  const togOn = ctx.getThinkControlState({ thinking_mode: "toggle" }, true);
  assert.equal(togOn.active, true);
  assert.equal(togOn.sendThink, true);

  // Always-on (e.g. lfm2.5-thinking)
  const alw = ctx.getThinkControlState({ thinking_mode: "always" }, false);
  assert.equal(alw.effortManaged, true);
  assert.equal(alw.sendThink, null);

  // Unsupported (e.g. qwen2.5-coder:1.5b)
  const none = ctx.getThinkControlState({ thinking_mode: "none" }, true);
  assert.equal(none.disabled, true);
  assert.equal(none.active, false);
  assert.equal(none.sendThink, null);
});
