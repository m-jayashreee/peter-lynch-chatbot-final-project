"""
server.py -- FastAPI wrapper around the Peter Lynch RAG pipeline.

Run with:  uvicorn server:app --reload --port 8000
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse
from uuid import UUID
import chat_protocol as protocol
from chat_protocol import QuestionRequest
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from pydantic import BaseModel


@asynccontextmanager
async def lifespan(app: FastAPI):
    from retriever import get_vectorstore, get_bm25, get_reranker
    from rag_chain import get_llm
    get_vectorstore()
    get_bm25()
    get_reranker()
    try:
        get_llm()
    except RuntimeError as e:          # still serve the dashboard / clustering without a key
        print(f"WARNING: {e} Chat endpoints will return 503 until it is set.")
    yield


app = FastAPI(title="Peter Lynch RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    if request.url.path != "/api/chat":
        return await request_validation_exception_handler(request,exc)
    raw = exc.body if isinstance(exc.body, dict) else {}
    meta = raw.get("metadata")
    meta = meta if isinstance(meta,dict) else {}
    def valid(key):
        try:
            return str(UUID(str(meta.get(key))))
        except ValueError:
            return None
    errors = [protocol.issue("REQUEST_INVALID", ".".join(str(p) for p in e["loc"][1:]) or "body",
                             e["msg"], "reject") for e in exc.errors()]
    first = errors[0]
    reply = protocol.diagnostic(protocol.envelope(valid("trace_id") or protocol.uid(),valid("message_id")),
                                first["code"], first["field"], first["message"], 422, errors)
    return JSONResponse(reply.body,status_code=422)


@app.get("/api/health")
def health():
    return {"status": "ok"}



class LynchTakeRequest(BaseModel):
    symbol: str
    passing: list
    failing: list


@app.post("/api/stock/lynch-take")
def lynch_take(req: LynchTakeRequest):
    from rag_chain import ask

    question = (
        f"Using Peter Lynch's principles, evaluate {req.symbol}. "
        f"Criteria passed: {', '.join(req.passing) or 'none'}. "
        f"Criteria failed: {', '.join(req.failing) or 'none'}. "
        f"Which of Lynch's six stock categories does it fit, and would he buy it?"
    )
    try:
        return {"answer": ask(question)["answer"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class LynchAnalysisRequest(BaseModel):
    symbol: str


@app.post("/api/stock/lynch-analysis")
def lynch_analysis(req: LynchAnalysisRequest):
    """Generate a Peter Lynch-style scorecard for a stock."""
    from stock_analysis import fetch_stock_data
    from rag_chain import ask

    d = fetch_stock_data(req.symbol)
    if not d:
        return {"error": f"Could not fetch data for {req.symbol}"}

    scorecard = []

    def add(metric, value, threshold, score, reason):
        scorecard.append({"metric": metric, "value": value, "threshold": threshold,
                          "score": score, "reason": reason})

    peg = d.get("peg_ratio")
    if peg is not None:
        add("PEG Ratio", f"{peg:.2f}", "< 1",
            "pass" if peg < 1 else "caution" if peg < 2 else "fail",
            "Lynch's favourite: a P/E below the growth rate means you're not overpaying for growth.")

    g = d.get("earnings_growth")
    if g is not None:
        add("Earnings Growth", f"{g * 100:.1f}%", "20-25%",
            "pass" if 0.20 <= g <= 0.25 else "caution" if 0.10 <= g <= 0.50 else "fail",
            "Lynch liked fast growers at 20-25% a year; much higher is hard to sustain.")

    dte = d.get("debt_to_equity")
    if dte is not None:
        add("Debt / Equity", f"{dte:.1f}", "< 50",
            "pass" if dte < 50 else "caution" if dte < 100 else "fail",
            "Companies with little debt can't go bankrupt in a downturn.")

    pe = d.get("trailing_pe")
    if pe is not None:
        add("P/E Ratio", f"{pe:.1f}", "< 25",
            "pass" if pe < 25 else "caution" if pe < 40 else "fail",
            "Lynch avoided stocks priced far ahead of their earnings.")

    passed = sum(s["score"] == "pass" for s in scorecard)
    total = len(scorecard)
    rating = "Strong" if passed >= total * 0.75 else "Mixed" if passed >= total * 0.5 else "Weak"
    rag = ask(f"What would Peter Lynch think of {req.symbol} stock?")

    return {
        "stock_data": d,
        "scorecard": scorecard,
        "rating": rating,
        # The existing UI reads "moat" (Wide/Narrow/None); kept so it works until you relabel it.
        "moat": {"Strong": "Wide", "Mixed": "Narrow", "Weak": "None"}[rating],
        "passCount": passed,
        "totalCriteria": total,
        "verdict": rag.get("answer", ""),
        "sources": rag.get("sources", []),
    }


class ClusterRequest(BaseModel):
    tickers: list[str]
    n_clusters: int = 4                        # same default as config.N_CLUSTERS
    mode: str = "professor"                    # "professor" (default, notebook-faithful; "Default" in the UI) or "ratios" ("Ratio mode")
    max_missing: int = 1                       # ratios mode: exclude stocks missing more ratio inputs than this
    long_min_quality: float = 0.35             # ratios mode: LONG needs at least this quality score (0-1)
    n_runs: int = 50                           # ratios mode: K-means repeated this many times (consensus)
    consensus: float = 0.6                     # ratios mode: share of runs a stock must be in a group
    role_rule: str = "composite"               # ratios mode: "composite" (default) or "balanced" (experimental)
    include_figure: bool = True
    refresh: bool = False


@app.post("/api/stocks/clusters")
def clusters(req: ClusterRequest):
    """K-means value/quality clustering -> long / short lists (+ optional PNG figure)."""
    import stock_analysis as sa
    import cluster_strategy as cs

    tickers = sa.clean_tickers(req.tickers)
    try:
        df = sa.fetch_financial_df(tickers, refresh=req.refresh)
        result = cs.run_clustering(df, n_clusters=req.n_clusters, mode=req.mode,
                                   max_missing=req.max_missing, long_min_quality=req.long_min_quality,
                                   n_runs=req.n_runs, consensus=req.consensus,
                                   role_rule=req.role_rule)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"Could not fetch data: {e}")
    if req.include_figure:
        result["figure_png_base64"] = cs.figure_base64(result)      # <img src="data:image/png;base64,...">
    result["missing"] = [t for t in tickers if t not in df.index]
    return result


@app.post("/api/chat", response_model=protocol.ChatReply, response_model_exclude_unset=True,
          responses={202:{"model":protocol.Processing},409:{"model":protocol.ErrorReply},
                     422:{"model":protocol.ErrorReply},503:{"model":protocol.ErrorReply},
                     500:{"model":protocol.ErrorReply}})
def chat(req: QuestionRequest):
    from rag_chain import ask

    try:
        trace = protocol.Trace.begin(req)
        return ask(req.question,[m.model_dump() for m in req.history],req.tickers,trace=trace)
    except protocol.Returned as reply:
        return JSONResponse(reply.body,status_code=reply.status)


# ------------------------------------------------------------- stock universe + ratio dashboard
@app.get("/api/stocks/default")
def default_stocks():
    """Dow Jones 30 tickers: the default selection for the dashboard and clustering."""
    import stock_analysis as sa

    tickers, source = sa.get_default_tickers_info()
    return {"tickers": tickers, "source": source}


@app.get("/api/stocks/glossary")
def glossary():
    """Plain-English meaning of every dashboard ratio and how Lynch used it."""
    import stock_analysis as sa

    return sa.glossary_records()


class DashboardRequest(BaseModel):
    tickers: list[str]
    full: bool = False          # True = every numeric column of fin_data_df
    refresh: bool = False


@app.post("/api/stocks/dashboard")
def dashboard(req: DashboardRequest):
    """Key financial ratios (the notebook's fin_data_df) for the selected stocks."""
    import stock_analysis as sa

    tickers = sa.clean_tickers(req.tickers)
    if not tickers:
        raise HTTPException(400, "Select at least one stock.")
    try:
        df = sa.fetch_financial_df(tickers, refresh=req.refresh)
    except Exception as e:
        raise HTTPException(502, f"Could not fetch data: {e}")
    records = sa.dashboard_records(df, full=req.full)
    for rec in records:
        rec["category"] = sa.estimate_category(df.loc[rec["ticker"]])
    return {"records": records,
            "columns": [c for c in sa.DASHBOARD_COLUMNS if c in df.columns],
            "missing": [t for t in tickers if t not in df.index]}

@app.get("/api/evaluation/search-methods")
def eval_search_methods():
    """Run evaluation comparing FAISS-only, Hybrid, and Hybrid+Reranking."""
    from evaluate import evaluate_retrieval
    from retriever import get_vectorstore, hybrid_search, retrieve

    vs = get_vectorstore()

    methods = {
        "FAISS Only": lambda q, k: vs.similarity_search(q, k=k),
        "Hybrid (BM25 + FAISS)": lambda q, k: hybrid_search(q, k=k),
        "Hybrid + Reranking": lambda q, k: retrieve(q, k_retrieve=10, k_final=k),
    }

    results = {}
    for name, fn in methods.items():
        metrics, details = evaluate_retrieval(fn)
        results[name] = {"metrics": metrics, "details": details}

    return results


@app.get("/api/evaluation/chunk-sizes")
def eval_chunk_sizes():
    """Run evaluation comparing different chunking strategies."""
    from evaluate import compare_chunk_sizes

    return compare_chunk_sizes()


@app.get("/api/evaluation/test-suite")
def eval_test_suite():
    """Return the test suite used for evaluation."""
    from evaluate import TEST_SUITE

    return TEST_SUITE


@app.get("/api/evaluation/embedding-projection")
def embedding_projection():
    """Return the pre-computed UMAP 2D projection of document embeddings."""
    import json
    import os
    from config import VECTORSTORE_DIR

    path = os.path.join(VECTORSTORE_DIR, "umap_projection.json")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Projection not yet computed. Run: python visualize.py",
        )
    with open(path) as f:
        return json.load(f)