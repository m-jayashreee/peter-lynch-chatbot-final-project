"""Chat wire contracts, durable request ownership and trace records."""
import json
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from router import TICKER_RE, issue

provider_request_id = ContextVar("provider_request_id", default=None)
LEASE_SECONDS = 120


def uid():
    return str(uuid4())


def pack(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Origin(Contract):
    trace_id: UUID
    message_id: UUID


    @field_validator("trace_id", "message_id", mode="before")
    @classmethod
    def canonical_id(cls, value):
        if isinstance(value, str) and str(UUID(value)) != value.lower():
            raise ValueError("Expected a hyphenated UUID.")
        return value


class Envelope(Origin):
    in_reply_to: UUID | None

    @field_validator("in_reply_to", mode="before")
    @classmethod
    def canonical_parent(cls, value):
        return cls.canonical_id(value) if value is not None else None


class ReplyEnvelope(Envelope):
    origin: Origin | None = None


class HistoryItem(Contract):
    role: Literal["user", "assistant"]
    content: StrictStr


class QuestionRequest(Contract):
    question: StrictStr
    history: list[HistoryItem] = Field(default_factory=list)
    tickers: list[StrictStr] = Field(default_factory=list)
    metadata: Envelope | None = None

    @field_validator("question")
    @classmethod
    def nonempty(cls, text):
        if not text.strip():
            raise ValueError("A nonempty question is required.")
        return text

    @field_validator("metadata", mode="before")
    @classmethod
    def supplied_envelope(cls, value):
        if value is None:
            raise ValueError("Expected a complete message envelope.")
        return value


class Detail(Contract):
    code: str
    field: str
    message: str
    action: Literal["clarify","finish","reject","fallback_regex","report_unavailable"]


class Source(Contract):
    source: str
    content: str
    page: int | None


class RouteInfo(Contract):
    kind: Literal["stock_eval","stock_data","general","clarify","not_found"]
    tickers: list[str]
    source: Literal["llm","fallback"]


class ChatReply(Contract):
    metadata: ReplyEnvelope
    answer: StrictStr = Field(min_length=1, pattern=r"\S")
    sources: list[Source]
    route: RouteInfo
    validation_errors: list[Detail]
    stock_data: list[dict] | None = None
    citation_offset: Literal[0, 1] | None = None


class Failure(Contract):
    code: str
    message: str
    field: str | None = None


class ErrorReply(Contract):
    metadata: ReplyEnvelope
    error: Failure
    validation_errors: list[Detail]


class Processing(Contract):
    metadata: ReplyEnvelope
    status: Literal["processing"]


class OutboundInvalid(ValueError):
    def __init__(self, key):
        self.key = key
        super().__init__("Invalid outgoing " + key + ".")


def validate_call(stage, payload):
    if stage == "yahoo":
        tickers = payload.get("tickers")
        if not isinstance(tickers,list) or not 1 <= len(tickers) <= 5 or not all(
            isinstance(t,str) and TICKER_RE.fullmatch(t) for t in tickers
        ):
            raise OutboundInvalid("tickers")
    elif stage in ("router","answer","retrieve"):
        key = "query" if stage == "retrieve" else "prompt"
        if not isinstance(payload.get(key),str) or not payload[key].strip():
            raise OutboundInvalid(key)
        if stage != "retrieve" and (type(payload.get("max_tokens")) is not int or payload["max_tokens"] <= 0):
            raise OutboundInvalid("max_tokens")


class Returned(Exception):
    def __init__(self, status, body):
        self.status = status
        self.body = body
        super().__init__(body.get("error", {}).get("message", "Request already registered."))


def envelope(trace_id, parent=None, origin=None):
    meta = {"trace_id": trace_id, "message_id": uid(), "in_reply_to": parent}
    if origin:
        meta["origin"] = origin
    return meta


def failure(meta, code, field, message, details=None):
    body = dict(metadata=meta, error=dict(code=code, message=message, field=field),
                validation_errors=details or [issue(code, field, message, "reject")])
    ErrorReply.model_validate(body)
    return body


SCHEMA = """
CREATE TABLE IF NOT EXISTS traces(id TEXT PRIMARY KEY, root TEXT UNIQUE NOT NULL, origin_trace TEXT, origin_message TEXT);
CREATE TABLE IF NOT EXISTS messages(id TEXT PRIMARY KEY, trace TEXT NOT NULL, parent TEXT, request TEXT, stage TEXT NOT NULL,
 status TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS trace_messages ON messages(trace, created);
CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, submitted TEXT NOT NULL, final_trace TEXT NOT NULL,
 owner TEXT NOT NULL, expires REAL NOT NULL, decision TEXT, http INTEGER, result TEXT);
CREATE TABLE IF NOT EXISTS clarifications(id TEXT PRIMARY KEY, trace TEXT NOT NULL, question TEXT NOT NULL,
 intent TEXT NOT NULL, metrics TEXT NOT NULL, status TEXT NOT NULL, accepted TEXT UNIQUE);
"""


@contextmanager
def transaction():
    default = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "LynchChat" / "traces.sqlite3"
    path = Path(os.environ.get("LYNCH_TRACE_DB") or default)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15, isolation_level=None)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise


def record(db, meta, request, stage, status, payload):
    db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?)",
               (meta["message_id"],meta["trace_id"],meta["in_reply_to"],request,stage,status,pack(payload),time.time()))


def diagnostic(meta, code, field, message, status=409, details=None):
    body = failure(meta, code, field, message, details)
    with transaction() as db:
        record(db, meta, meta["in_reply_to"], "error", str(status), body)
    return Returned(status, body)


class Trace:
    def __init__(self, meta, legacy):
        self.id = meta["trace_id"]
        self.request = meta["message_id"]
        self.parent = meta["in_reply_to"]
        self.legacy = legacy
        self.owner = uid()
        self.origin = None
        self.pending = None
        self.decision = None

    def reply_meta(self):
        return envelope(self.id, self.request, self.origin)

    def _own(self, db):
        row = db.execute("SELECT * FROM requests WHERE id=?", (self.request,)).fetchone()
        if row["owner"] != self.owner or row["result"]:
            if row["result"]:
                raise Returned(row["http"], json.loads(row["result"]))
            raise Returned(202, {"metadata":envelope(row["final_trace"], self.request, self.origin), "status":"processing"})
        db.execute("UPDATE requests SET expires=? WHERE id=?", (time.time()+LEASE_SECONDS, self.request))

    @classmethod
    def begin(cls, req):
        legacy = req.metadata is None
        meta = envelope(uid()) if legacy else req.metadata.model_dump(mode="json")
        self = cls(meta, legacy)
        submitted = pack(req.model_dump(mode="json", exclude_unset=False))
        reason = None
        with transaction() as db:
            row = db.execute("SELECT * FROM requests WHERE id=?", (self.request,)).fetchone()
            if row:
                if row["submitted"] != submitted:
                    reason = ("ID_CONFLICT","metadata.message_id","Message ID already belongs to another request.")
                else:
                    self.id = row["final_trace"]
                    info = db.execute("SELECT * FROM traces WHERE id=?", (self.id,)).fetchone()
                    if info and info["origin_trace"]:
                        self.origin = dict(trace_id=info["origin_trace"], message_id=info["origin_message"])
                    if row["result"]:
                        raise Returned(row["http"], json.loads(row["result"]))
                    if time.time() < row["expires"]:
                        body = {"metadata":self.reply_meta(), "status":"processing"}
                        Processing.model_validate(body)
                        record(db, body["metadata"], self.request, "processing", "202", body)
                        db.commit()
                        raise Returned(202, body)
                    db.execute("UPDATE requests SET owner=?, expires=? WHERE id=?",
                               (self.owner,time.time()+LEASE_SECONDS,self.request))
                    db.execute("UPDATE messages SET status='unknown' WHERE request=? AND status='calling'", (self.request,))
                    self.decision = json.loads(row["decision"]) if row["decision"] else None
            elif db.execute("SELECT 1 FROM messages WHERE id=?", (self.request,)).fetchone():
                reason = ("ID_CONFLICT","metadata.message_id","Message ID is already in use.")
            elif self.parent:
                pending = db.execute("SELECT * FROM clarifications WHERE id=?", (self.parent,)).fetchone()
                if pending is None or pending["trace"] != self.id:
                    reason = ("INVALID_REPLY_REFERENCE","metadata.in_reply_to","Unknown or cross-trace clarification.")
                elif pending["status"] != "waiting":
                    reason = ("CLARIFICATION_CLOSED","metadata.in_reply_to","This clarification has already closed.")
            elif db.execute("SELECT 1 FROM traces WHERE id=?", (self.id,)).fetchone():
                reason = ("ID_CONFLICT","metadata.trace_id","This trace already has a root.")
            if reason is None:
                if not row:
                    if not self.parent:
                        db.execute("INSERT INTO traces VALUES(?,?,NULL,NULL)",(self.id,self.request))
                    db.execute("INSERT INTO requests VALUES(?,?,?,?,?,NULL,NULL,NULL)",
                               (self.request,submitted,self.id,self.owner,time.time()+LEASE_SECONDS))
                    record(db, meta,self.request,"user","accepted",json.loads(submitted))
                if self.parent:
                    self.pending = dict(db.execute("SELECT * FROM clarifications WHERE id=?", (self.parent,)).fetchone())
                    if self.origin is None:
                        parent_trace = db.execute("SELECT * FROM traces WHERE id=?", (self.id,)).fetchone()
                        if parent_trace and parent_trace["origin_trace"]:
                            self.origin = dict(trace_id=parent_trace["origin_trace"],message_id=parent_trace["origin_message"])
            elif not row and not db.execute("SELECT 1 FROM messages WHERE id=?", (self.request,)).fetchone():
                # A rejected request is also replayable, with its own response ID.
                origin = db.execute("SELECT origin_trace,origin_message FROM traces WHERE id=?", (self.id,)).fetchone()
                if origin and origin["origin_trace"]:
                    self.origin = dict(trace_id=origin["origin_trace"],message_id=origin["origin_message"])
                body = failure(self.reply_meta(), *reason)
                db.execute("INSERT INTO requests VALUES(?,?,?,?,?,NULL,NULL,NULL)",
                           (self.request,submitted,self.id,self.owner,0))
                record(db,meta,self.request,"user","rejected",json.loads(submitted))
                self._finish(db,body,409)
                db.commit()
                raise Returned(409,body)
        if reason:
            raise diagnostic(self.reply_meta(), *reason)
        return self

    def decide(self, route):
        with transaction() as db:
            self._own(db)
            if self.pending:
                if route.reply_kind == "new_question":
                    status = "topic_changed"
                elif route.reply_kind == "relation_unknown" or route.kind == "not_found":
                    status = "closed_unresolved"
                else:
                    status = "answered"
                updated = db.execute("UPDATE clarifications SET status=?,accepted=? WHERE id=? AND status='waiting'",
                                     (status,self.request,self.parent)).rowcount
                if not updated:
                    body = failure(self.reply_meta(),"CLARIFICATION_CLOSED","metadata.in_reply_to","This clarification has already closed.")
                    self._finish(db, body, 409)
                    db.commit()
                    raise Returned(409, body)
                if route.reply_kind in ("new_question","relation_unknown"):
                    self.origin = dict(trace_id=self.id,message_id=self.parent)
                    self.id = uid()
                    db.execute("INSERT INTO traces VALUES(?,?,?,?)",(self.id,self.request,self.origin["trace_id"],self.parent))
                    db.execute("UPDATE messages SET trace=?,parent=NULL WHERE id=?",(self.id,self.request))
                    db.execute("UPDATE messages SET trace=? WHERE request=?",(self.id,self.request))
                elif route.source == "llm" and route.reply_kind == "supplement":
                    route.question = self.pending["question"]
                    if route.kind in ("stock_data","stock_eval"):
                        route.kind = self.pending["intent"]
                        route.metrics = json.loads(self.pending["metrics"])
            self.decision = vars(route).copy()
            db.execute("UPDATE requests SET final_trace=?,decision=? WHERE id=?",(self.id,pack(self.decision),self.request))
            record(db,self.reply_meta(),self.request,"route",route.source,self.decision)
        return route

    def call(self, stage, payload, function):
        """Checkpoint JSON-compatible results; preserve the request/response edge across retries."""
        with transaction() as db:
            self._own(db)
            try:
                validate_call(stage, payload)
            except OutboundInvalid as exc:
                record(db,self.reply_meta(),self.request,stage,"invalid",
                       issue("OUTBOUND_INVALID",exc.key,str(exc),"reject"))
                db.commit()
                raise
            prior = db.execute("SELECT payload FROM messages WHERE request=? AND stage=? AND status='received' ORDER BY created DESC LIMIT 1",
                               (self.request,stage)).fetchone()
            if prior:
                return json.loads(prior["payload"])["value"]
            start = self.reply_meta()
            record(db,start,self.request,stage,"calling",payload)
        token = provider_request_id.set(None)
        began = time.monotonic()
        try:
            value = function()
            outcome = "received"
            data = {"value":value}
        except Exception as exc:
            outcome = "failed"
            data = {"reason":type(exc).__name__}
            raise
        finally:
            data["duration_ms"] = round((time.monotonic()-began)*1000)
            data["provider_request_id"] = provider_request_id.get()
            provider_request_id.reset(token)
            with transaction() as db:
                self._own(db)
                db.execute("UPDATE messages SET status=? WHERE id=?",(outcome+"_request",start["message_id"]))
                record(db,envelope(self.id,start["message_id"]),self.request,stage,outcome,data)
        return value

    def _finish(self, db, body, status):
        record(db,body["metadata"],self.request,"reply",str(status),body)
        db.execute("UPDATE requests SET http=?,result=? WHERE id=?", (status,pack(body),self.request))

    def finish(self, body, route=None, status=200):
        body["metadata"] = self.reply_meta()
        if status == 200:
            ChatReply.model_validate(body)
        else:
            ErrorReply.model_validate(body)
        with transaction() as db:
            self._own(db)
            self._finish(db,body,status)
            if route and route.kind == "clarify":
                db.execute("INSERT INTO clarifications VALUES(?,?,?,?,?,'waiting',NULL)",
                           (body["metadata"]["message_id"],self.id,route.question,route.intent,pack(route.metrics)))
        return body
