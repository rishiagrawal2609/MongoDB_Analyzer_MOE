"""FastAPI inference server for the Mixture-of-SLM ensemble.

Serves a rich single-page UI (app/static/index.html) plus a JSON/SSE API:

    GET  /api/meta            -> models, personas, tool schemas, device info
    POST /api/route           -> routing decision only (no model load)
    POST /api/generate        -> full generation (non-streaming)
    POST /api/generate/stream -> Server-Sent Events token stream

Run:
    .venv/bin/uvicorn app.server:app --port 8765
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from shared.device import detect_backend, preferred_dtype, summary as device_summary
from shared.ensemble import ROUTING_KEYWORDS, route_request
from shared.tool_calling_formats import parse_tool_call, system_prompt_with_tools
from shared.utils import load_yaml
from evaluation.metrics import validate_against_tool_schema

# The fast (smoke-trained) adapters are the ones that exist locally; fall
# back to the full checkpoints dir when it has been populated by a real run.
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

MODELS: dict[str, dict[str, Any]] = {
    "query_translator": {
        "title": "Query Translator",
        "subtitle": "English → MongoDB queries & aggregation pipelines",
        "dir": "models/1_query_translator",
        "samples": [
            "Find all e-commerce orders for user_id 'u-42' that are still in 'pending' status, sorted by newest first, top 20.",
            "List the 10 most recent blog posts tagged 'mongodb' with more than 100 likes.",
            "Aggregate total revenue per product category for orders placed in the last 30 days.",
        ],
    },
    "optimizer": {
        "title": "Architecture Optimizer",
        "subtitle": "Indexes, sharding, schema design, connection pooling",
        "dir": "models/2_architecture_optimizer",
        "samples": [
            "Cluster: M60 (5 members, sharded=False). Data size 800 GB, avg doc 8 KB. Throughput 8000 qps with 80/20 read/write split. Open connections: 1000. Recommend an indexing strategy.",
            "Pick a shard key for the `orders` collection. Workload: e-commerce, targeted reads by customer_id, uniform growth.",
            "Our API opens 2000 concurrent connections against a transactional workload. Suggest connection pool settings.",
        ],
    },
    "analyzer": {
        "title": "Performance Analyzer",
        "subtitle": "explain() plans, profiler output, slow-query diagnosis",
        "dir": "models/3_performance_analyzer",
        "samples": [
            "An aggregation pipeline against `events` is slow. nReturned=120, totalDocsExamined=2,500,000, winningPlan_stage=COLLSCAN, executionTimeMillis=4200. Diagnose and fix.",
            "Suggest a faster rewrite of this query.\n\nContext:\noriginal: {'$where': 'this.tags.length > 0'}",
            "The profiler shows an in-memory SORT on `sessions` taking 900ms. What index removes it?",
        ],
    },
}


def _load_tools(model_dir: str) -> list[dict[str, Any]]:
    path = REPO_ROOT / model_dir / "src" / "tool_definitions.py"
    spec = importlib.util.spec_from_file_location(f"tools_{Path(model_dir).name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.TOOLS


def _checkpoint_dir(model_dir: str) -> Path | None:
    for name in ("checkpoints", "checkpoints_fast"):
        p = REPO_ROOT / model_dir / name
        if (p / "adapter_model.safetensors").exists():
            return p
    return None


for key, spec in MODELS.items():
    cfg = load_yaml(REPO_ROOT / spec["dir"] / "training_config.yaml")
    spec["persona"] = cfg["system_persona"]
    spec["tools"] = _load_tools(spec["dir"])
    ckpt = _checkpoint_dir(spec["dir"])
    spec["checkpoint"] = str(ckpt.relative_to(REPO_ROOT)) if ckpt else None


class _Engine:
    """Single base model + hot-swappable LoRA adapters, behind one lock."""

    def __init__(self) -> None:
        self.backend = detect_backend()
        self.lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._loaded: set[str] = set()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def _ensure_base(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = getattr(torch, preferred_dtype(self.backend))
        self._tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
        kwargs: dict[str, Any] = dict(torch_dtype=dtype, trust_remote_code=True)
        if self.backend == "cuda":
            kwargs["device_map"] = "auto"
        self._model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)
        if self.backend in ("mps", "cpu"):
            self._model.to(self.backend)
        self._model.eval()

    def _activate(self, model_key: str):
        from peft import PeftModel

        self._ensure_base()
        ckpt = _checkpoint_dir(MODELS[model_key]["dir"])
        if ckpt is None:
            raise RuntimeError(f"no trained adapter found for {model_key}")
        if model_key not in self._loaded:
            if not self._loaded:
                self._model = PeftModel.from_pretrained(
                    self._model, str(ckpt), adapter_name=model_key
                )
            else:
                self._model.load_adapter(str(ckpt), adapter_name=model_key)
            self._loaded.add(model_key)
        self._model.set_adapter(model_key)
        return self._model

    def build_prompt(self, model_key: str, user_text: str) -> str:
        spec = MODELS[model_key]
        msgs = [
            {"role": "system", "content": system_prompt_with_tools(spec["persona"], spec["tools"])},
            {"role": "user", "content": user_text},
        ]
        return self._tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    def generate_stream(self, model_key: str, user_text: str,
                        max_new_tokens: int, temperature: float):
        """Yield (event, payload) tuples; runs generation in a thread."""
        import torch
        from transformers import TextIteratorStreamer

        with self.lock:
            model = self._activate(model_key)
            prompt = self.build_prompt(model_key, user_text)
            enc = self._tokenizer(prompt, return_tensors="pt").to(model.device)
            n_prompt = enc["input_ids"].shape[1]
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs: dict[str, Any] = dict(
                **enc, max_new_tokens=max_new_tokens, streamer=streamer,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )
            if temperature and temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
            else:
                gen_kwargs["do_sample"] = False

            def _run():
                with torch.no_grad():
                    model.generate(**gen_kwargs)

            t0 = time.perf_counter()
            worker = threading.Thread(target=_run, daemon=True)
            worker.start()

            pieces: list[str] = []
            for piece in streamer:
                if piece:
                    pieces.append(piece)
                    yield "token", {"text": piece}
            worker.join()
            elapsed = time.perf_counter() - t0

        text = "".join(pieces)
        parsed = parse_tool_call(text)
        validation = None
        if parsed is not None:
            ok, reason = validate_against_tool_schema(parsed, MODELS[model_key]["tools"])
            validation = {"ok": ok, "reason": reason}
        n_new = len(self._tokenizer(text, add_special_tokens=False)["input_ids"])
        yield "done", {
            "raw_text": text,
            "tool_call": parsed,
            "validation": validation,
            "stats": {
                "prompt_tokens": n_prompt,
                "new_tokens": n_new,
                "seconds": round(elapsed, 2),
                "tokens_per_sec": round(n_new / elapsed, 1) if elapsed > 0 else None,
                "backend": self.backend,
                "base_model": BASE_MODEL,
                "adapter": MODELS[model_key]["checkpoint"],
            },
        }


ENGINE = _Engine()
app = FastAPI(title="Mixture-of-SLM")


class InferRequest(BaseModel):
    prompt: str
    context: str | None = None
    model: str | None = None          # None -> auto-route
    max_new_tokens: int = 512
    temperature: float = 0.0


def _user_text(req: InferRequest) -> str:
    if req.context and req.context.strip():
        return f"{req.prompt}\n\nContext:\n{req.context.strip()}"
    return req.prompt


def _resolve_route(req: InferRequest) -> dict[str, Any]:
    if req.model:
        if req.model not in MODELS:
            raise ValueError(f"unknown model: {req.model}")
        return {"model": req.model, "confidence": 1.0, "reason": "explicit selection",
                "scores": None, "mode": "manual"}
    decision = route_request(_user_text(req))
    text_l = _user_text(req).lower()
    import re
    hits = {
        m: [kw for kw in kws if re.search(kw, text_l, re.IGNORECASE)]
        for m, kws in ROUTING_KEYWORDS.items()
    }
    return {"model": decision.model, "confidence": decision.confidence,
            "reason": decision.reason,
            "scores": {m: len(v) for m, v in hits.items()},
            "matched_keywords": hits, "mode": "auto"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    return {
        "base_model": BASE_MODEL,
        "device": device_summary(),
        "engine_ready": ENGINE.ready,
        "models": {
            k: {
                "title": v["title"],
                "subtitle": v["subtitle"],
                "persona": v["persona"],
                "tools": v["tools"],
                "checkpoint": v["checkpoint"],
                "samples": v["samples"],
            }
            for k, v in MODELS.items()
        },
        "routing_keywords": ROUTING_KEYWORDS,
    }


@app.post("/api/route")
def route(req: InferRequest) -> dict[str, Any]:
    return _resolve_route(req)


@app.post("/api/generate/stream")
def generate_stream(req: InferRequest) -> StreamingResponse:
    routing = _resolve_route(req)
    user_text = _user_text(req)

    def _events():
        yield f"event: routing\ndata: {json.dumps(routing)}\n\n"
        try:
            for event, payload in ENGINE.generate_stream(
                routing["model"], user_text,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
            ):
                yield f"event: {event}\ndata: {json.dumps(payload)}\n\n"
        except Exception as exc:  # surface load/generation errors to the UI
            yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"

    return StreamingResponse(_events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/generate")
def generate(req: InferRequest) -> dict[str, Any]:
    routing = _resolve_route(req)
    result: dict[str, Any] = {"routing": routing}
    for event, payload in ENGINE.generate_stream(
        routing["model"], _user_text(req),
        max_new_tokens=req.max_new_tokens, temperature=req.temperature,
    ):
        if event == "done":
            result.update(payload)
    return result
