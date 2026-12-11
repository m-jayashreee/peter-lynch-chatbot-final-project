// Thin wrappers around the FastAPI backend (server.py). Vite proxies /api to localhost:8000.

async function request(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* response was not JSON */
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

const post = (path, body) => request(path, { method: "POST", body: JSON.stringify(body) });

export const health = () => request("/api/health");
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const isId = (value) => typeof value === "string" && uuid.test(value);
const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const hasKeys = (value, required, optional = []) =>
  object(value) && required.every((key) => Object.hasOwn(value, key)) &&
  Object.keys(value).every((key) => required.includes(key) || optional.includes(key));
const listOf = (values, check) => Array.isArray(values) && values.every(check);
const text = (value) => typeof value === "string";
const requireField = (ok, field) => { if (!ok) throw new Error("Invalid chat field: " + field); };

function validateMetadata(meta, reply = false) {
  requireField(hasKeys(meta, ["trace_id", "message_id", "in_reply_to"], reply ? ["origin"] : []), "metadata");
  requireField(isId(meta.trace_id) && isId(meta.message_id), "metadata IDs");
  requireField(meta.in_reply_to === null || isId(meta.in_reply_to), "metadata.in_reply_to");
  if ("origin" in meta) {
    requireField(hasKeys(meta.origin, ["trace_id", "message_id"]) &&
      isId(meta.origin.trace_id) && isId(meta.origin.message_id), "metadata.origin");
  }
}

export function validateChatRequest(body) {
  requireField(hasKeys(body, ["question"], ["metadata","history","tickers"]), "request");
  requireField(text(body.question) && body.question.trim(), "question");
  if ("metadata" in body) validateMetadata(body.metadata);
  if ("history" in body) requireField(listOf(body.history, (m) => hasKeys(m, ["role","content"]) &&
    ["assistant","user"].includes(m.role) && text(m.content)), "history");
  if ("tickers" in body) requireField(listOf(body.tickers, text), "tickers");
}

const actions = ["clarify","finish","reject","fallback_regex","report_unavailable"];
export function validateChatReply(reply, sent, status) {
  validateMetadata(reply.metadata, true);
  const meta = reply.metadata;
  if (sent) {
    requireField(meta.in_reply_to === sent.message_id, "metadata.in_reply_to");
    requireField(meta.trace_id === sent.trace_id || (sent.in_reply_to && meta.origin?.trace_id === sent.trace_id &&
      meta.origin.message_id === sent.in_reply_to), "metadata.origin");
  }
  if (status === 202) {
    requireField(hasKeys(reply, ["metadata","status"]) && reply.status === "processing", "status");
    return;
  }
  requireField(listOf(reply.validation_errors, (e) => hasKeys(e,["field","code","message","action"]) &&
    text(e.field) && text(e.code) && text(e.message) && actions.includes(e.action)), "validation_errors");
  if (status >= 400) {
    requireField(hasKeys(reply,["metadata","error","validation_errors"]) &&
      hasKeys(reply.error,["code","message"],["field"]) && text(reply.error.message) && text(reply.error.code), "error");
    return;
  }
  requireField(hasKeys(reply,["metadata","answer","sources","route","validation_errors"],["stock_data","citation_offset"]), "reply");
  requireField(text(reply.answer) && reply.answer.trim(), "answer");
  requireField(listOf(reply.sources, (s) => hasKeys(s,["content","source","page"]) && text(s.content) &&
    text(s.source) && (s.page === null || Number.isInteger(s.page))), "sources");
  requireField(hasKeys(reply.route,["kind","source","tickers"]) &&
    ["stock_data","stock_eval","general","clarify","not_found"].includes(reply.route.kind) &&
    ["llm","fallback","ticker"].includes(reply.route.source) && listOf(reply.route.tickers,text), "route");
  if ("stock_data" in reply) requireField(listOf(reply.stock_data, object), "stock_data");
  if ("citation_offset" in reply) requireField([0,1].includes(reply.citation_offset), "citation_offset");
}

export async function sendMessage(question, history = [], tickers = [], metadata) {
  const body = { question, history, tickers, ...(metadata && { metadata }) };
  validateChatRequest(body);
  for (;;) {
    const response = await fetch("/api/chat", { method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify(body) });
    const reply = await response.json();
    validateChatReply(reply, metadata, response.status);
    if (response.status !== 202) return reply;
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

export function makeTurn(question, messages, tickers) {
  const valid = messages.filter((m) => !m.error);
  const last = valid.at(-1);
  const parent = last?.route?.kind === "clarify" ? last.metadata : null;
  const metadata = {trace_id: parent?.trace_id || crypto.randomUUID(), message_id: crypto.randomUUID(),
    in_reply_to: parent?.message_id || null};
  const request = {question, history:valid.map(({role,content}) => ({role,content})), tickers:[...tickers], metadata};
  validateChatRequest(request);
  return {role:"user",content:question,metadata,request,pending:true};
}

// Reuse the persisted original envelope on refresh and concurrent component renders.
const inflight = new Map();
export function deliver(turn) {
  const {question,history,tickers,metadata} = turn.request;
  if (!inflight.has(metadata.message_id)) {
    inflight.set(metadata.message_id, sendMessage(question,history,tickers,metadata)
      .finally(() => inflight.delete(metadata.message_id)));
  }
  return inflight.get(metadata.message_id);
}

export function applyReply(messages, turn, reply, failure) {
  const index = messages.findIndex((m) => m.pending && m.request?.metadata.message_id === turn.request.metadata.message_id);
  if (index < 0) return messages;
  const user = {...messages[index], pending:false};
  if (failure) {
    user.retryable = true;
  } else {
    const changed = reply.metadata.trace_id !== user.request.metadata.trace_id;
    user.metadata = {...user.request.metadata, trace_id:reply.metadata.trace_id,
      in_reply_to:changed ? null : user.request.metadata.in_reply_to, ...(reply.metadata.origin && {origin:reply.metadata.origin})};
  }
  const msg = failure ? {role:"assistant", content:failure.message, error:true, retryFor:user.request.metadata.message_id} :
    {...reply, role:"assistant", content:reply.answer || reply.error.message, error:Boolean(reply.error)};
  return [...messages.slice(0,index),user,msg,...messages.slice(index+1)];
}

export function resumeMessages(messages) {
  return messages.filter((m) => !m.retryFor).map((m) =>
    m.retryable ? {...m, pending:true, retryable:false} : m);
}

export const fetchDefaultStocks = () => request("/api/stocks/default");
export const fetchGlossary = () => request("/api/stocks/glossary");
export const fetchDashboard = (tickers, refresh = false) => post("/api/stocks/dashboard", { tickers, refresh });
export const runClustering = (params) => post("/api/stocks/clusters", params);
export const fetchLynchAnalysis = (symbol) => post("/api/stock/lynch-analysis", { symbol });
