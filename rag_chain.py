"""
rag_chain.py -- RAG retrieval and generation pipeline for the Peter Lynch chatbot.

Features:
- Hybrid search (BM25 + FAISS) with cross-encoder reranking
- Conversation memory for follow-up questions
- Stock analysis with live data + backtesting
- Claude (Anthropic API) generation
"""

import os
import re

from dotenv import load_dotenv
from anthropic import Anthropic

from config import CLAUDE_MODEL, MAX_TOKENS, TOP_K, ENABLE_CITATIONS
from retriever import retrieve


load_dotenv()

_client = None


def get_llm():
    """Create the Claude client once (cached after first call)."""
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is missing. Add it to your .env file.")
        _client = Anthropic()
        print(f"Using Claude {CLAUDE_MODEL} for generation")
    return _client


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
    """Prompt that combines stock data, backtest results, and Lynch's principles."""
    citation_rule = ""
    if ENABLE_CITATIONS:
        citation_rule = "\n- Cite retrieved Lynch principles using [1], [2], etc. matching the context numbers. Do not cite the stock data section -- it is not numbered."

    return f"""You are a Peter Lynch-style investment analyst. The user is asking about a specific stock.
You have two sources of information:
1. Real financial data and backtest results for the stock (below)
2. Peter Lynch's investment principles retrieved from a Q&A dataset

Analyze the stock using Lynch's principles. Be specific about the numbers.

Rules:
- Reference actual metrics (P/E, PEG, earnings growth, debt, margins) from the stock data.
- If backtest results are available, mention how the trading strategies (MA crossover, RSI) performed, and note that Lynch was sceptical of market timing.
- Apply Lynch's known criteria: PEG ratio below 1, sustainable earnings growth, low debt and strong cash, "invest in what you know", and a clear two-minute story.
- Say which of Lynch's six categories the company fits: slow grower, stalwart, fast grower, cyclical, turnaround, or asset play.
- Claims about the stock's own numbers (from Stock Data) do not need citations.
- Give a clear assessment: would Lynch likely be interested or not, and why.
- Be honest about limitations -- you cannot predict the future and backtests reflect past performance only.
- Keep it to 5-8 sentences.{citation_rule}

Stock Data & Backtest Results:
{stock_summary}

Peter Lynch's Investment Principles (from dataset):
{context}

User Question:
{question}"""


def ask(question, history=None):
    """
    Retrieve relevant Q&A pairs and generate an answer with Claude.

    Args:
        question: The user's question
        history: List of {"role": "user"|"assistant", "content": str} dicts

    Returns:
        dict with "answer", "sources", and "stock_data" (only for stock queries)
    """
    client = get_llm()

    # Stock analysis query?
    stock_data = None
    stock_summary = None
    

    # Retrieve with hybrid search + reranking
    if stock_data:
        search_query = "PEG ratio earnings growth debt stock categories fast grower stalwart invest in what you know"
    else:
        search_query = question
        if history:
            last_assistant = [m for m in history if m["role"] == "assistant"]
            if last_assistant and len(question.split()) < 8:
                # Short question is likely a follow-up: add context from the last answer
                search_query = f"{last_assistant[-1]['content'][:200]} {question}"

    docs = retrieve(search_query, k_retrieve=10, k_final=TOP_K)
    context = build_context(docs)

    if stock_data and stock_summary:
        prompt = build_stock_prompt(question, context, stock_summary)
    else:
        prompt = build_prompt(question, context, format_chat_history(history))

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = "".join(b.text for b in response.content if b.type == "text").strip()

    # Post-process citations
    answer = validate_citations(answer, len(docs)) if ENABLE_CITATIONS else strip_citations(answer)

    # Sources for display
    sources = []
    if stock_data:
        sources.append({"content": stock_summary, "source": "yahoo_finance", "page": None})
    for doc in docs:
        sources.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
        })

    result = {"answer": answer, "sources": sources}
    if stock_data:
        result["stock_data"] = stock_data
    if ENABLE_CITATIONS:
        result["citation_offset"] = 1 if stock_data else 0
    return result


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