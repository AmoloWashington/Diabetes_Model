// Conversations persisted in this browser (localStorage), plus a hand-off slot
// used by "Ask AI about this" buttons to open the assistant with page context.

export interface ToolEvent { name: string; input: unknown; status: "running" | "ok" | "error"; output?: string }
export interface ChatMsg {
  role: "user" | "assistant";
  content: string;
  thinking?: string;
  tools?: ToolEvent[];
  model?: string;
  tokens?: number;
  error?: string;
  context?: { page: string; summary: string };
}
export interface Conversation { id: string; title: string; updated: number; messages: ChatMsg[] }

const KEY = "glucolab-conversations-v1";
const MAX_CONVERSATIONS = 30;

export function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(KEY);
    const list = raw ? (JSON.parse(raw) as Conversation[]) : [];
    return Array.isArray(list) ? list.sort((a, b) => b.updated - a.updated) : [];
  } catch {
    return [];
  }
}

export function saveConversations(list: Conversation[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list.slice(0, MAX_CONVERSATIONS)));
  } catch {
    /* storage full or unavailable: conversations stay in memory only */
  }
}

export const newId = () => Math.random().toString(36).slice(2) + Date.now().toString(36);

let pending: { question: string; context: { page: string; summary: string } } | null = null;
export function setPendingQuestion(q: typeof pending) { pending = q; }
export function takePendingQuestion() { const p = pending; pending = null; return p; }

// Limits enforced by the server's ChatRequest schema (backend/app/schemas.py).
const MAX_HISTORY = 40;
const MAX_CONTENT = 8000;

/**
 * Turns the stored conversation plus the new question into a history the API accepts:
 * it starts and ends with a user turn, roles alternate, there are at most 40 turns and
 * no turn is longer than 8000 characters. Failed or empty replies are dropped, which
 * would otherwise leave two user turns in a row and get the request rejected with 422.
 */
export function buildHistory(prior: ChatMsg[], question: string): { role: "user" | "assistant"; content: string }[] {
  const turns: { role: "user" | "assistant"; content: string }[] = [];
  for (const m of [...prior.filter((x) => !x.error && x.content.trim()), { role: "user" as const, content: question }]) {
    const last = turns[turns.length - 1];
    if (last && last.role === m.role) last.content = `${last.content}\n\n${m.content}`;
    else turns.push({ role: m.role, content: m.content });
  }
  let out = turns.slice(-MAX_HISTORY);
  while (out.length && out[0].role !== "user") out = out.slice(1);
  // Keep the end of long replies and the start of long questions; both stay meaningful.
  return out.map((t) => ({
    role: t.role,
    content: t.content.length <= MAX_CONTENT ? t.content
      : t.role === "assistant" ? "…" + t.content.slice(-(MAX_CONTENT - 1)) : t.content.slice(0, MAX_CONTENT),
  }));
}

/** Pulls a readable message out of a FastAPI error body (string detail or 422 validation list). */
export function errorDetail(d: unknown, status: number): string {
  const detail = (d as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail) && detail.length) {
    const msg = (detail[0] as { msg?: unknown })?.msg;
    if (typeof msg === "string") return `The request was rejected: ${msg.replace(/^Value error, /, "")}`;
  }
  return `Request failed (${status})`;
}
