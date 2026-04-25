/**
 * Smoke-test Kreia prompts against local Ollama (same shape as discord_kreia_bot).
 * Usage: node run_kreia_ollama_test.mjs ["user message"]
 */
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function loadDotEnv() {
  const p = path.join(__dirname, ".env");
  const out = {};
  if (!fs.existsSync(p)) return out;
  for (const line of fs.readFileSync(p, "utf8").split(/\r?\n/)) {
    const m = line.match(/^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/);
    if (!m) continue;
    let v = m[2].trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
      v = v.slice(1, -1);
    }
    out[m[1]] = v;
  }
  return out;
}

function unescapePythonString(s) {
  return s
    .replace(/\\\\/g, "\u0000BACKSLASH\u0000")
    .replace(/\\n/g, "\n")
    .replace(/\\"/g, '"')
    .replace(/\u0000BACKSLASH\u0000/g, "\\");
}

/** Concatenate Python "..." string literals in build_kreia_system_prompt body. */
function extractKreiaSystemPrompt(pySrc) {
  const funcStart = pySrc.indexOf("def build_kreia_system_prompt() -> str:");
  if (funcStart === -1) throw new Error("build_kreia_system_prompt not found");
  const funcEnd = pySrc.indexOf("\ndef build_retrieval_context", funcStart);
  if (funcEnd === -1) throw new Error("build_retrieval_context not found after system prompt");
  const retIdx = pySrc.indexOf("return (", funcStart);
  if (retIdx === -1 || retIdx > funcEnd) throw new Error("return ( not found");
  const innerStart = retIdx + "return (".length;
  const innerEnd = pySrc.lastIndexOf("\n    )", funcEnd);
  if (innerEnd === -1 || innerEnd < innerStart) throw new Error("closing ) not found");
  const inner = pySrc.slice(innerStart, innerEnd);
  const parts = [];
  const re = /"((?:[^"\\]|\\.)*)"/gs;
  let m;
  while ((m = re.exec(inner)) !== null) {
    parts.push(unescapePythonString(m[1]));
  }
  return parts.join("");
}

function isDirectFactualQuestion(userMessage) {
  const u = (userMessage || "").trim();
  if (!u) return false;
  const patterns = [
    /\bwho\s+(is|are|was|were)\b/i,
    /\bwhat\s+do\s+you\s+know\s+(of|about)\b/i,
    /\bwhat\s+happened\s+to\b/i,
    /\btell\s+me\s+about\b/i,
    /\bwhere\s+(is|was|are|were)\b/i,
    /\bwhen\s+did\b/i,
    /\bhow\s+many\b/i,
    /\bwhat\s+is\s+the\s+name\s+of\b/i,
    /\bhow\s+(could|can|would)\s+one\b/i,
    /\bwhy\s+do\s+you\s+think\b/i,
    /\bdo\s+you\s+think\b/i,
    /\bjedi\s+or\s+sith\b/i,
    /\bwhat\s+are\s+the\s+(seven\s+)?lightsaber\s+forms?\b/i,
  ];
  return patterns.some((p) => p.test(u));
}

function buildRetrievalContext(chunks) {
  if (!chunks || chunks.length === 0) return "No retrieved lore snippets.";
  const lines = [];
  chunks.forEach((chunk, i) => {
    const docId = chunk.doc_id ?? "unknown";
    const text = String(chunk.kreia_response ?? "").trim();
    const persona = chunk.persona_tag ?? "unknown";
    lines.push(`[${i + 1}] doc_id=${docId} persona=${persona} text=${text}`);
  });
  return lines.join("\n");
}

/** When Chroma is not used, load the curated seven-forms doc from documents.jsonl if the question matches. */
function retrievalChunksForTestHarness(userMsg) {
  const u = (userMsg || "").trim();
  if (!/\blightsaber\s+forms?\b/i.test(u) || !/\bseven\b/i.test(u)) {
    return [];
  }
  const jsonlPath = path.join(__dirname, "rag_dataset", "documents.jsonl");
  if (!fs.existsSync(jsonlPath)) return [];
  const text = fs.readFileSync(jsonlPath, "utf8");
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    try {
      const o = JSON.parse(line);
      if (o.doc_id === "doc_curated_seven_lightsaber_forms") {
        return [
          {
            doc_id: o.doc_id,
            kreia_response: o.kreia_response,
            persona_tag: o.persona_tag || "in_character",
          },
        ];
      }
    } catch {
      /* skip bad line */
    }
  }
  return [];
}

function isPhilosophicalQuestion(userMessage) {
  const u = (userMessage || "").trim();
  if (!u || isDirectFactualQuestion(u)) return false;
  const patterns = [
    /\bwhy\s+(is|are|was|were)\b/i,
    /\bwhy\s+do\s+(you|we)\b/i,
    /\bhow\s+(is|are)\b/i,
    /\bwhy\s+(must|should|would|could)\b/i,
    /\bhow\s+(can|could|should)\s+(it|we|one|they|there|the|this|that)\b/i,
  ];
  return patterns.some((p) => p.test(u));
}

function buildUserPrompt(userMessage, retrievedChunks) {
  const context = buildRetrievalContext(retrievedChunks);
  const user = userMessage.trim();
  let extraGuardrail = "";
  if (/\bfree\s*will\b/i.test(user) && /\bforce\b|\bwill\b/i.test(user)) {
    extraGuardrail =
      "\nDoctrine reminder for this question: in Kreia's philosophy, " +
      "the Force's will is coercive and undermines true autonomy; " +
      "do not present the Force as a benevolent guarantor of free will.\n";
  }
  let directNote = "";
  if (isDirectFactualQuestion(user)) {
    directNote =
      "\nThe user asks a direct factual or identity-oriented question (not a broad philosophical one). " +
      "Lead with substantive, concrete information grounded in the retrieved snippets when they apply. " +
      "You may close with a brief Kreia-colored line or question, or end on a plain statement—do not force " +
      'a "reflect" imperative every time. ' +
      "Do not reply with only riddles or counter-questions when the snippets support a straight answer.\n";
  }
  let philosophicalNote = "";
  if (isPhilosophicalQuestion(user)) {
    philosophicalNote =
      "\nThe user's question reads as philosophical (a broad why or how about meaning, nature, or justification). " +
      "Prefer to end with a more Socratic closing: a pointed question or a paradoxical Kreia line—vary the wording " +
      'each time, and avoid stock phrases like "Reflect upon…" unless it truly fits.\n';
  }
  return (
    "Use the retrieved snippets as the primary grounding source.\n" +
    "If snippets conflict, prefer the ones that best match the user question.\n\n" +
    `${extraGuardrail}${directNote}${philosophicalNote}` +
    `Retrieved snippets:\n${context}\n\n` +
    `User message:\n${user}\n\n` +
    "Now respond as Kreia."
  );
}

async function main() {
  // Shell env overrides .env so e.g. OLLAMA_MODEL=qwen2.5:14b-instruct works for smoke tests.
  const env = { ...loadDotEnv(), ...process.env };
  const base = (env.OLLAMA_BASE_URL || "http://127.0.0.1:11434").replace(/\/$/, "");
  const model = (env.OLLAMA_MODEL || "llama3.1:8b-instruct").trim();
  const timeoutMs = parseInt(env.REQUEST_TIMEOUT_S || "120", 10) * 1000;
  const responseMaxChars = parseInt(env.RESPONSE_MAX_CHARS || "300", 10);

  const userMsg =
    process.argv.slice(2).join(" ").trim() ||
    'Kreia what are you, a Jedi or a Sith?';

  const pySrc = fs.readFileSync(path.join(__dirname, "prompt_templates.py"), "utf8");
  const systemPrompt = extractKreiaSystemPrompt(pySrc);
  const chunks = retrievalChunksForTestHarness(userMsg);
  if (chunks.length) {
    console.log("retrieval: injected doc_curated_seven_lightsaber_forms (test harness, no Chroma)");
  }
  let userPrompt = buildUserPrompt(userMsg, chunks);
  userPrompt += `\n\nKeep your answer to at most ${responseMaxChars} characters. Write only complete sentences that fit within that limit.`;

  const numPredict = Math.min(300, Math.max(64, Math.floor(responseMaxChars * 0.75)));
  const payload = {
    model,
    prompt: `System: ${systemPrompt}\n\n${userPrompt}`,
    stream: false,
    options: { temperature: 0.7, top_p: 0.9, num_predict: numPredict },
  };

  console.log("OLLAMA_BASE_URL:", base);
  console.log("OLLAMA_MODEL:", model);
  console.log("User message:", userMsg);
  console.log("---");

  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(`${base}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ac.signal,
    });
  } finally {
    clearTimeout(t);
  }
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Ollama HTTP ${res.status}: ${errText}`);
  }
  const data = await res.json();
  const text = String(data.response || "").trim();
  console.log(text);
  console.log("---");
  console.log("length:", text.length);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
