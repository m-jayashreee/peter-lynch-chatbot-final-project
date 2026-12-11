"""
rag_chain.py -- RAG retrieval and generation pipeline for the Peter Lynch chatbot.

Features:
- Hybrid search (BM25 + FAISS) with cross-encoder reranking
- Conversation memory for follow-up questions
- Stock analysis with live Yahoo data + deterministic Lynch rule checks
- Claude (Anthropic API) generation
"""

import os
import re

from dotenv import load_dotenv
import json
from types import SimpleNamespace

import pandas as pd
import chat_protocol as protocol
import router
import stock_analysis as sa

from config import CLAUDE_MODEL, MAX_TOKENS, TOP_K, ENABLE_CITATIONS
from retriever import retrieve


load_dotenv()

_client = None


def get_llm():
    """Create the Claude client once (cached after first call)."""
    global _client
    if _client is None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("The anthropic package is not installed.") from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is missing. Add it to your .env file.")
        _client = Anthropic()
        print(f"Using Claude {CLAUDE_MODEL} for generation")
    return _client


def complete(prompt, max_tokens=MAX_TOKENS, *, schema=None):
    options = {"output_config": {"format": {"type": "json_schema", "schema": schema}}} if schema else {}
    response = get_llm().messages.create(model=CLAUDE_MODEL, max_tokens=max_tokens,
                                         messages=[{"role":"user","content":prompt}], **options)
    protocol.provider_request_id.set(getattr(response, "_request_id", None))
    return "".join(b.text for b in response.content if b.type == "text").strip()


try:
    from llm_local import get_llm, complete
except ModuleNotFoundError as exc:
    if exc.name != "llm_local":
        raise


def build_context(docs):
    """Build structured context string from retrieved documents."""
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Context {i}] Source: {source}\n{doc.page_content}")
    return "\n\n".join(parts)


def validate_citations(answer, num_sources):
    """Remove citation markers that reference non-existent sources."""
    def replace_invalid(match):
        n = int(match.group(1))
        return match.group(0) if 1 <= n <= num_sources else ""
    return re.sub(r"\[(\d+)\]", replace_invalid, answer)


def strip_citations(answer):
    """Remove all citation markers from answer text."""
    return re.sub(r"\s*\[\d+\]", "", answer)


def format_chat_history(history):
    """Format the last 2 turns of conversation for the prompt."""
    if not history:
        return ""
    lines = []
    for msg in history[-4:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def build_prompt(question, context, chat_history=""):
    """Prompt for general questions about Peter Lynch."""
    history_block = f"\nPrevious conversation:\n{chat_history}\n\n" if chat_history else ""
    if ENABLE_CITATIONS:
        citation_rules = """- When you use information from the retrieved context, cite the source by placing the context number in square brackets, e.g. [1], [2].
- Only cite sources you actually used. Do not fabricate citation numbers.
- Place the citation at the end of the sentence or claim it supports.
- Do not say "according to the context"."""
    else:
        citation_rules = """- Do not mention "Context 1", "Context 2", or similar references.
- Do not say "according to the context"."""

    return f"""You are a Peter Lynch investor chatbot built from team-prepared study material.
Answer the user's question using ONLY the retrieved context below.
{history_block}Rules:
{citation_rules}
- Give a direct, natural answer.
- Prefer 2-4 sentences.
- Be specific when the dataset supports specifics.
- If this is a follow-up question, use the conversation history to understand what the user is referring to.
- If the answer is not clearly supported by the retrieved material, say:
  "I don't have enough grounded information in the dataset to answer that confidently."

Retrieved Context:
{context}

User Question:
{question}"""


def build_stock_prompt(question, context, stock_summary):
    """Prompt that combines live stock ratios, rule checks, and Lynch's principles."""
    citation_rule = ""
    if ENABLE_CITATIONS:
        citation_rule = "\n- Cite retrieved Lynch principles using [1], [2], etc. matching the context numbers. Do not cite the stock data section -- it is not numbered."

    return f"""You are a Peter Lynch-style investment analyst. The user is asking about a specific stock.
You have two sources of information:
1. Live financial ratios for the stock(s) plus RULE CHECK lines computed in code (below)
2. Peter Lynch's investment principles retrieved from a Q&A dataset

Analyze the stock using Lynch's principles. Be specific about the numbers.

Rules:
- Reference actual metrics (P/E, PEG, earnings growth, debt, margins) from the stock data.
- The RULE CHECK lines were computed in code: report their MEETS / BORDERLINE / FAILS status as given, do not recompute or contradict them.
- Apply Lynch's known criteria: PEG ratio below 1, sustainable earnings growth, low debt and strong cash, "invest in what you know", and a clear two-minute story.
- Say which of Lynch's six categories the company fits: slow grower, stalwart, fast grower, cyclical, turnaround, or asset play.
- Claims about the stock's own numbers (from Stock Data) do not need citations.
- Give a clear assessment: would Lynch likely be interested or not, and why.
- Be honest about limitations -- the data is one year of figures, and you cannot predict the future. This is not investment advice.
- Keep it to 5-8 sentences.{citation_rule}

Stock Data & Rule Checks:
{stock_summary}

Peter Lynch's Investment Principles (from dataset):
{context}

User Question:
{question}"""


def quote_answer(route, frame, errors):
    sentences, observations = [], []
    for company in route.companies:
        ticker = company["ticker"]
        if ticker not in frame.index:
            continue
        row = frame.loc[ticker]
        name = company["name"] or ticker
        seen = set()
        for item in route.metrics or ["currentPrice","trailingPE"]:
            if isinstance(item, dict) and item["ticker"] != ticker:
                continue
            key = item["metric"] if isinstance(item, dict) else item
            if key in seen:
                continue
            seen.add(key)
            fact = {"ticker":ticker, "company":name, "metric":key}
            if key not in router.METRICS:
                sentence = f"The metric {key} is not supported for {ticker}."
                fact["reason"] = "unsupported metric"
            else:
                label, unit = router.METRICS[key]
                formatted, value, missing = sa.format_metric(row, key)
                fact.update(raw=value, unit=unit, formatted=formatted)
                if missing:
                    currency = missing in ("quoteCurrency","financialCurrency")
                    sentence = (f"The currency for {ticker}'s {label.lower()} is unavailable."
                                if currency else f"{label} is unavailable for {ticker}.")
                    errors.append(router.issue("METRIC_UNAVAILABLE", f"quotes.{ticker}.{missing}", sentence, "report_unavailable"))
                    fact["reason"] = sentence
                else:
                    display = label[0].lower() + label[1:] if label[:2] != label[:2].upper() else label
                    sentence = f"{name}'s {display} is {formatted}."
            sentences.append(sentence)
            observations.append(fact)
    return " ".join(sentences), json.dumps(observations, ensure_ascii=False)


def ask(question, history=None, user_tickers=None, *, trace=None):
    history = history or []
    api_call = trace is not None
    if trace is None:
        req = protocol.QuestionRequest(question=question, history=history, tickers=user_tickers or [])
        trace = protocol.Trace.begin(req)
    try:
        if not trace.pending and not trace.decision:
            get_llm()
        return _answer(question, history, user_tickers or [], trace)
    except protocol.Returned:
        raise
    except Exception as exc:
        status = 503 if isinstance(exc, RuntimeError) else 500
        code = "SERVICE_UNAVAILABLE" if status == 503 else "CHAT_FAILED"
        message = str(exc) if status == 503 else "Unable to complete this chat request."
        field = "chat"
        if isinstance(exc, protocol.OutboundInvalid):
            code, field, message = "OUTBOUND_INVALID", exc.key, str(exc)
        body = protocol.failure(trace.reply_meta(), code, field, message)
        trace.finish(body, status=status)
        if api_call:
            raise protocol.Returned(status, body) from exc
        raise


def _answer(question, history, user_tickers, trace):
    if trace.decision:
        route = router.Route(**trace.decision)
    else:
        pending = trace.pending or {}
        pending_question = pending.get("question")
        if trace.legacy:
            pending_question = router.history_pending(history)
        def classify(prompt, limit):
            schema = router.route_schema()
            return trace.call("router", {"prompt": prompt, "max_tokens": limit, "schema": schema},
                              lambda: complete(prompt, limit, schema=schema))

        universe = [] if pending else sa.get_default_tickers() + sa.clean_tickers(user_tickers)
        route = router.route(question, history, classify, sa.extract_tickers, universe,
                             pending_question=pending_question, pending_intent=pending.get("intent"),
                             pending_metrics=json.loads(pending["metrics"]) if pending else None,
                             use_history_pending=False)
        route = trace.decide(route)
    errors = list(route.validation_errors)
    info = {"kind":route.kind,"tickers":route.tickers,"source":route.source}
    body = {"route":info,"sources":[],"validation_errors":errors}
    if route.kind in ("clarify","not_found"):
        body["answer"] = router.CLARIFY_TEXT if route.kind == "clarify" else router.NOT_FOUND_TEXT
        if route.reply_kind == "invalid_reply":
            body["answer"] = router.INVALID_COMPANY_REPLY
        elif route.kind == "not_found" and route.reply_kind == "supplement" and not route.companies:
            body["answer"] = router.UNIDENTIFIED_TEXT
        return trace.finish(body,route)

    tickers = route.tickers
    missing = []
    summary = None
    query = route.search_query
    if tickers:
        try:
            def fetch():
                frame = sa.fetch_financial_df(tickers)
                return json.loads(frame.to_json(orient="split",double_precision=15))
            data = trace.call("yahoo", {"tickers":tickers, "metrics":route.metrics}, fetch)
            frame = pd.DataFrame(**data)
            frame = frame.loc[[t for t in tickers if t in frame.index]]
        except (protocol.Returned, protocol.OutboundInvalid):
            raise
        except Exception:
            frame = pd.DataFrame()
        if frame.empty:
            if route.source == "llm" or route.reply_kind == "supplement":
                body["answer"] = router.NOT_FOUND_TEXT
                return trace.finish(body,route)
            info["kind"] = "general"
        else:
            missing = [c["ticker"] or c["name"] for c in route.companies if c["ticker"] not in frame.index]
            cards = sa.dashboard_records(frame)
            cats = {t:sa.estimate_category({k:sa.number(row,k) for k in ("marketCap","earningsGrowth","priceToBook")})
                    for t,row in frame.iterrows()}
            for card in cards:
                card["category"] = cats[card["ticker"]]
            body.update(stock_data=cards,citation_offset=1)
            if route.kind == "stock_data":
                body["answer"], summary = quote_answer(route,frame,errors)
            else:
                summary, cats = sa.stock_context(tickers, df=frame)
                keywords = sorted({k for c in cats.values() if (k := sa.category_keyword(c))})
                if route.reply_kind == "supplement":
                    query = route.question
                else:
                    query = "PEG ratio P/E earnings growth debt to equity stock categories " + " ".join(keywords) + " " + query
            body["sources"].append({"source":"yahoo_finance","content":summary,"page":None})
    if "answer" not in body:
        if info["kind"] == "general" and route.source == "fallback" and route.reply_kind != "supplement" and len(question.split()) < 8:
            last = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), None)
            if last:
                query = last[:200] + " " + question
        records = trace.call("retrieve", {"query":query}, lambda: [
            {"content":d.page_content,"source":d.metadata.get("source","unknown"),"page":d.metadata.get("page")}
            for d in retrieve(query,k_retrieve=10,k_final=TOP_K)])
        docs = [SimpleNamespace(page_content=d["content"],metadata=d) for d in records]
        context = build_context(docs)
        if summary:
            prompt = build_stock_prompt(route.question, context, summary)
            if route.reply_kind == "supplement":
                prompt += ("\nAnswer the original scenario for " + ", ".join(tickers)
                           + ". Explain the mechanism using the retrieved material. Treat the scenario as hypothetical "
                           "unless the supplied figures confirm it. Use only thresholds supported by the material.")
        elif route.reply_kind == "supplement":
            prompt = build_prompt(route.question, context)
            prompt += "\nAnswer the original scenario in general terms. The clarification has ended. Do not ask for a company again."
        else:
            prompt = build_prompt(route.question, context, format_chat_history(history))
        answer = trace.call("answer", {"prompt": prompt, "max_tokens": MAX_TOKENS}, lambda: complete(prompt))
        body["answer"] = validate_citations(answer,len(docs)) if ENABLE_CITATIONS else strip_citations(answer)
        body["sources"].extend(records)
        if ENABLE_CITATIONS:
            body.setdefault("citation_offset",0)
    if missing:
        body["answer"] += "\n\nNo data found for: " + ", ".join(missing) + "."
    return trace.finish(body,route)


if __name__ == "__main__":
    for q in [
        "When was Peter Lynch born?",
        "What is the PEG ratio and why did Lynch like it?",
        "What are Lynch's six stock categories?",
        "Why does Lynch dislike stop orders?",
    ]:
        print(f"\nQ: {q}")
        result = ask(q)
        print(f"A: {result['answer']}")
        print(f"Sources: {[s['source'] for s in result['sources']]}")
