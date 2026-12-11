"""Validate the model's routing decision and select one of the three chat paths."""
import json
import re
from dataclasses import dataclass, field

MAX_TICKER_INPUT = 12
CLARIFY_TEXT = f"请输入公司股票代码（最多 {MAX_TICKER_INPUT} 个字符，例如 AAPL 或 BRK-B）。"
PREVIOUS_CLARIFY_TEXT = "Which company do you mean? You can give me its name or ticker symbol."
NOT_FOUND_TEXT = "Sorry, I couldn't find any data for that company."
UNIDENTIFIED_TEXT = "I couldn't identify the company to look up the requested figures."
INVALID_COMPANY_REPLY = f"本次补答需要一个股票代码，最多 {MAX_TICKER_INPUT} 个字符。"
TICKER_INPUT_RE = re.compile(r"[A-Z]+(?:[.-][A-Z]+)?", re.ASCII)
INTENTS = ("stock_data", "stock_eval", "general")
ROUTER_MAX_TOKENS = 200
ROUTER_HISTORY_MESSAGES = 6
MAX_TICKERS = 5
TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
DOLLAR_RE = re.compile(r"\$([A-Za-z]{1,5}(?:[.-][A-Za-z]{1,2})?)(?![A-Za-z0-9]|[.-][A-Za-z])")

# Model field, public label and source units. Quote fields use the trading currency.
METRICS = {
    "currentPrice": ("Share price", "quote/share"), "marketCap": ("Market cap", "quote"),
    "trailingPE": ("Trailing P/E", "multiple"), "forwardPE": ("Forward P/E", "multiple"),
    "pegCalc": ("PEG (calc)", "ratio"), "pegDivAdj": ("PEG incl. dividend", "ratio"),
    "earningsGrowth": ("Earnings growth", "fraction"), "revenueGrowth": ("Revenue growth", "fraction"),
    "returnOnEquity": ("ROE", "fraction"), "profitMargins": ("Net margin", "fraction"),
    "operatingMargins": ("Operating margin", "fraction"), "debtToEquity": ("Debt/equity", "percent"),
    "currentRatio": ("Current ratio", "ratio"), "totalCashPerShare": ("Cash per share", "financial/share"),
    "fcfYield": ("FCF yield", "fraction"), "targetUpside": ("Analyst upside", "fraction"),
    "recommendationMean": ("Mean analyst rating", "rating"), "dividendYield": ("Dividend yield", "dividend"),
}
ROUTER_PROMPT = """You route messages for a Peter Lynch investing chatbot. Read the conversation and the latest user message. In decision choose one intent key (stock_data, stock_eval or general), then fill in the fields under it. A price or other numeric lookup is stock_data even if the company has not been identified.

Pending question: {pending_question}
When a pending question is supplied, only a reply identifying the missing company is valid. Use "supplement" and return the original pending task and metrics for a valid company reply. Use "invalid_reply" if the reply is unclear or asks a question of its own, even if it names a company. Omit reply_kind when there is no pending question.

intent must be one of:
- "stock_data": the user wants current figures for one or more specific companies (share price, market cap, P/E or another ratio value) and does not ask for an opinion.
- "stock_eval": the user wants an opinion, assessment, comparison or explanation about one or more specific companies (would Lynch buy it, is it cheap or expensive, why is it expensive, which Lynch category it fits).
- "general": anything else, including questions about stocks, markets, ratios or Lynch's ideas that are not about a specific company, even when they use the word "stock".

companies: if the conversation identifies a company, include its real name and US stock ticker together, for example [{"name":"Apple","ticker":"AAPL"}]. Names in any language, companies outside the portfolio and share classes are valid. If only its name is known, retain the name as written, for example [{"name":"Huawei","ticker":null}]. If no company is identified, choose the literal "unidentified". An unresolved pronoun or description is not a name. Never invent a name or ticker to complete a record. For "How much is their stock?" without identifying history, choose stock_data with metrics ["currentPrice"] and companies "unidentified".

metrics (stock_data only): use an array in the order requested. Supported field names: {metric_keys}. Use currentPrice for share price, marketCap for market capitalization, trailingPE for P/E unless forward P/E is specified, and forwardPE for forward P/E. A string applies to all named companies. When a figure is requested for just one of several companies, use {"ticker":"KO","metric":"marketCap"} for that item. For a specific unsupported figure, keep its English name. Use [] only for a general figures request with no named metric. When the user supplies a missing company, keep the metrics from the original question. Return field names, never numeric quotes.

When the user describes one company's financial situation and asks for an assessment of that business, choose stock_eval even if its name is missing. A request for a general definition or principle is general. Never invent a company.

standalone_question: the latest user message rewritten as one self-contained English question, using the conversation to resolve words such as "it" or "that company".

Conversation (oldest first):
{history}

Latest user message:
{question}"""

def issue(code, field, message, action):
    return dict(code=code, field=field, message=message, action=action)


def _object_schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def route_schema(pending=False):
    """Constrain the provider response, including fields unique to each intent."""
    text = {"type": "string"}
    ticker = {"type": "string", "pattern": "^[A-Z]{1,5}([.-][A-Z]{1,2})?$"}
    company = {"anyOf": [
        _object_schema(name={"type": "string", "pattern": r"\S"},
                       ticker={"anyOf": [ticker, {"type": "null"}]}),
        _object_schema(ticker=ticker, name={"type": "null"}),
    ]}
    common = {"companies": {"anyOf": [
                  {"type": "string", "enum": ["unidentified"]},
                  {"type": "array", "items": company}],
                  "description": "Select unidentified when there is no actual company name or ticker available."},
              "standalone_question": text}
    metrics = {"type": "array", "items": {"anyOf": [text, _object_schema(ticker=text, metric=text)]},
               "description": "Requested fields, including currentPrice for share price even if the company is unknown. Empty only for an overview."}
    decision = {"anyOf": [
        _object_schema(stock_data=_object_schema(metrics=metrics, **common)),
        _object_schema(stock_eval=_object_schema(**common)),
        _object_schema(general=_object_schema(**common)),
    ]}
    if pending:
        return _object_schema(reply_kind={"type": "string", "enum": ["supplement", "invalid_reply"]},
                              decision=decision)
    return _object_schema(decision=decision)


@dataclass
class Route:
    kind: str
    companies: list
    metrics: list
    question: str
    search_query: str
    source: str
    reply_kind: str | None = None
    validation_errors: list = field(default_factory=list)
    intent: str | None = None

    @property
    def tickers(self):
        return [c["ticker"] for c in self.companies if c["ticker"]]


def history_pending(history):
    if len(history) >= 2 and history[-1]["role"] == "assistant" and history[-1]["content"].strip() in (CLARIFY_TEXT, PREVIOUS_CLARIFY_TEXT) and history[-2]["role"] == "user":
        return history[-2]["content"].strip()
    return None


def build_router_prompt(question, history, *, pending_question=None):
    lines = [m["role"].capitalize() + ": " + m["content"].strip()[:300] for m in history[-ROUTER_HISTORY_MESSAGES:]]
    # Substitute only in the template; braces in user text are literal.
    pieces = re.split(r"(\{(?:pending_question|metric_keys|history|question)\})", ROUTER_PROMPT)
    fields = {"{pending_question}": pending_question or "(none)", "{metric_keys}": ", ".join(METRICS),
              "{history}": "\n".join(lines) or "(none)", "{question}": question.strip()}
    return "".join(fields.get(piece, piece) for piece in pieces)


class InvalidOutput(ValueError):
    def __init__(self, path, message):
        self.path = path
        super().__init__(message)


def validate_output(text, pending):
    if not isinstance(text, str):
        raise InvalidOutput("output", "Expected a JSON object.")
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError as exc:
        raise InvalidOutput("output", "Expected a complete JSON object.") from exc
    if isinstance(obj, dict) and "decision" in obj:
        if set(obj) != ({"decision", "reply_kind"} if pending else {"decision"}):
            raise InvalidOutput("reply_kind", "Unexpected fields for this conversation turn.")
        decision = obj["decision"]
        if not isinstance(decision, dict) or len(decision) != 1:
            raise InvalidOutput("decision", "Expected a single routing intent.")
        intent, fields = next(iter(decision.items()))
        if not isinstance(fields, dict) or "intent" in fields or "reply_kind" in fields:
            raise InvalidOutput("decision", "Invalid routing fields.")
        relation = {"reply_kind": obj["reply_kind"]} if pending else {}
        obj = {"intent": intent, **fields, **relation}
        if obj.get("companies") == "unidentified":
            obj["companies"] = []
    if not isinstance(obj, dict) or obj.get("intent") not in INTENTS:
        raise InvalidOutput("intent", "Unknown or missing intent.")
    keys = {"intent", "companies", "standalone_question"}
    if obj["intent"] == "stock_data":
        keys.add("metrics")
    if pending:
        keys.add("reply_kind")
    diff = keys.symmetric_difference(obj)
    if diff:
        raise InvalidOutput(sorted(diff)[0], "Missing or unexpected routing field.")
    if not isinstance(obj["standalone_question"], str):
        raise InvalidOutput("standalone_question", "Expected a string.")
    if pending and obj["reply_kind"] not in ("supplement", "invalid_reply"):
        raise InvalidOutput("reply_kind", "Unknown clarification reply type.")
    obj["companies"] = validate_companies(obj["companies"])
    records = {c["ticker"] for c in obj["companies"] if c["ticker"]}
    if "metrics" in obj:
        obj["metrics"] = validate_metrics(obj["metrics"], records)
    return obj


def validate_companies(companies):
    if not isinstance(companies, list):
        raise InvalidOutput("companies", "Expected an array of companies.")
    records = {}
    for i, c in enumerate(companies):
        path = f"companies[{i}]"
        if not isinstance(c, dict) or set(c) != {"name","ticker"}:
            raise InvalidOutput(path, "Expected a name and ticker record.")
        for k, v in c.items():
            if v is not None and (not isinstance(v, str) or not v.strip()):
                raise InvalidOutput(path + "." + k, "Expected a nonempty string or null.")
        name = c["name"].strip() if c["name"] else None
        ticker = c["ticker"].strip().upper() if c["ticker"] else None
        if not ticker and name and name.casefold() == "unidentified":
            continue
        if ticker and not TICKER_RE.fullmatch(ticker):
            raise InvalidOutput(path + ".ticker", "Invalid stock ticker.")
        if not (name or ticker):
            raise InvalidOutput(path, "Company name or ticker is required.")
        key = (ticker, None if ticker else name.casefold())
        record = records.setdefault(key, {"ticker": ticker, "name": name})
        record["name"] = record["name"] or name
    return list(records.values())


def validate_metrics(metrics, tickers):
    if not isinstance(metrics, list):
        raise InvalidOutput("metrics", "Expected an array of metrics.")
    items = []
    for i, entry in enumerate(metrics):
        ticker = None
        path = f"metrics[{i}]"
        if isinstance(entry, dict):
            if set(entry) != {"ticker","metric"} or not isinstance(entry["ticker"], str):
                raise InvalidOutput(path, "Expected ticker and metric.")
            ticker = entry["ticker"].strip().upper()
            if ticker not in tickers:
                raise InvalidOutput(path + ".ticker", "Ticker must reference a listed company.")
            entry = entry["metric"]
        if not isinstance(entry, str) or not entry.strip():
            raise InvalidOutput(path, "Expected a nonempty metric name.")
        metric = entry.strip()
        metric = next((k for k,(label,_) in METRICS.items() if metric.casefold() in (k.casefold(),label.casefold())),metric)
        value = {"ticker":ticker,"metric":metric} if ticker else metric
        if value not in items:
            items.append(value)
    return items


def parse_router_output(text, *, is_clarification_reply=False):
    try:
        return validate_output(text, is_clarification_reply)
    except InvalidOutput:
        return None


def dollar_tickers(text):
    return list(dict.fromkeys(t.upper() for t in DOLLAR_RE.findall(text)))


def valid_quote_ticker(symbol):
    return isinstance(symbol, str) and len(symbol) <= MAX_TICKER_INPUT and bool(TICKER_INPUT_RE.fullmatch(symbol))


def ticker_reply(text, original, intent, metrics):
    symbol = text.removeprefix("$").upper()
    if not (text.isascii() and len(text) <= MAX_TICKER_INPUT and valid_quote_ticker(symbol)):
        error = issue("INVALID_CLARIFICATION_REPLY", "companies", INVALID_COMPANY_REPLY, "finish")
        return Route("not_found", [], [], original, original, "ticker", "invalid_reply", [error], intent)
    return Route(intent, [{"ticker": symbol, "name": None}], metrics or [], original, original,
                 "ticker", "supplement", intent=intent)


def route(question, history, complete, extract_tickers, universe, *, pending_question=None,
          pending_intent=None, pending_metrics=None, use_history_pending=True):
    question = question.strip()
    if pending_question is None and use_history_pending:
        pending_question = history_pending(history)
    if pending_question is not None:
        result = ticker_reply(question, pending_question, pending_intent, pending_metrics)
        if pending_intent is not None or result.reply_kind == "invalid_reply":
            return result
        # History-only clients have no saved decision. Recover the task from the original turn.
        original = route(pending_question, history[:-2], complete, extract_tickers, universe, use_history_pending=False)
        if original.intent in ("stock_data", "stock_eval"):
            result.intent = result.kind = original.intent
            result.metrics = original.metrics
        else:
            result.kind = "not_found"
            result.validation_errors = original.validation_errors
        return result
    prompt = build_router_prompt(question, history)
    try:
        obj = validate_output(complete(prompt, ROUTER_MAX_TOKENS), False)
    except Exception as exc:
        invalid = isinstance(exc, InvalidOutput)
        detail = issue("ROUTER_OUTPUT_INVALID" if invalid else "ROUTER_CALL_FAILED",
                       exc.path if invalid else "router", str(exc) if invalid else "Routing service unavailable.", "fallback_regex")
        tickers = extract_tickers(question, universe)[:MAX_TICKERS]
        return Route("stock_eval" if tickers else "general", [{"ticker":t,"name":None} for t in tickers],
                     [], question, question, "fallback", validation_errors=[detail])
    intent = obj["intent"]
    kind = intent
    explicit = dollar_tickers(question)
    by_code = {c["ticker"]:c for c in obj["companies"] if c["ticker"]}
    companies = [by_code.get(t, {"name":None, "ticker":t}) for t in explicit]
    companies += [c for c in obj["companies"] if c["ticker"] not in explicit]
    if intent == "general":
        kind = "stock_eval" if explicit else "general"
        if not explicit:
            companies = []
    kept = []
    count = 0
    for c in companies:
        if c["ticker"]:
            count += 1
            if count > MAX_TICKERS:
                continue
        kept.append(c)
    errors = []
    result = Route(kind, kept, obj.get("metrics", []), question, obj["standalone_question"].strip() or question,
                   "llm", obj.get("reply_kind"), errors, intent)
    if kind != "general" and not any(c["ticker"] for c in kept):
        result.kind = "not_found" if kept else "clarify"
        if not kept:
            errors.append(issue("COMPANY_REQUIRED", "companies", "A company name or ticker is required for this question.",
                                "clarify"))
    return result
