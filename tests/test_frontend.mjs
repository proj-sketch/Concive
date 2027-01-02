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
