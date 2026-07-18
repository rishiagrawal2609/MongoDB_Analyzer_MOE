"""Ensemble inference pipeline.

Routes a user request to one of the three fine-tuned models based on
intent. The router is a small keyword classifier with a deterministic
fallback. For higher accuracy in production, swap ``KeywordRouter`` for
a tiny zero-shot classifier or have the user pass an explicit
``model_hint``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROUTING_KEYWORDS: dict[str, list[str]] = {
    "query_translator": [
        r"\bfind\b", r"\bquery\b", r"\baggregat", r"\blookup", r"\bgroup by\b",
        r"\bprojection\b", r"\bpipeline\b", r"\bretrieve\b", r"\blist\b",
    ],
    "optimizer": [
        r"\bshard", r"\bschema\b", r"\bconnection pool", r"\bdeploy",
        r"\barchitect", r"\bcluster\b", r"\bsizing\b", r"\boptimi[sz]e the (deployment|architecture|cluster)",
    ],
    "analyzer": [
        r"\bexplain\b", r"\bcollscan\b", r"\bixscan\b", r"\bperformance\b",
        r"\bbottleneck\b", r"\bslow\b", r"\bprofiler\b", r"\bexecution plan\b",
        r"\bnReturned\b", r"\btotalDocsExamined\b",
    ],
}


@dataclass
class RoutingDecision:
    model: str
    confidence: float
    reason: str


def route_request(text: str) -> RoutingDecision:
    """Pick the right model for ``text`` based on keyword overlap."""
    text_l = text.lower()
    scores = {
        m: sum(1 for kw in kws if re.search(kw, text_l, re.IGNORECASE))
        for m, kws in ROUTING_KEYWORDS.items()
    }
    best_model = max(scores, key=scores.get)
    best_score = scores[best_model]
    total = sum(scores.values()) or 1
    if best_score == 0:
        # nothing matched -> default to query translator
        return RoutingDecision("query_translator", 0.0, "default fallback")
    return RoutingDecision(
        model=best_model,
        confidence=best_score / total,
        reason=f"keyword scores: {scores}",
    )

REPO_ROOT = Path(__file__).resolve().parent.parent

MODEL_REGISTRY = {
    "query_translator": {
        "config": "models/1_query_translator/training_config.yaml",
        "tools_module": "models.1_query_translator.src.tool_definitions",
        "checkpoint": "models/1_query_translator/checkpoints",
    },
    "optimizer": {
        "config": "models/2_architecture_optimizer/training_config.yaml",
        "tools_module": "models.2_architecture_optimizer.src.tool_definitions",
        "checkpoint": "models/2_architecture_optimizer/checkpoints",
    },
    "analyzer": {
        "config": "models/3_performance_analyzer/training_config.yaml",
        "tools_module": "models.3_performance_analyzer.src.tool_definitions",
        "checkpoint": "models/3_performance_analyzer/checkpoints",
    },
}


class Ensemble:
    """Lazy multi-LoRA loader.

    Each model's adapter is loaded on first use and cached. Designed for
    a single base model in memory; switching adapter is cheap.
    """

    def __init__(self, base_model: str | None = None):
        from shared.device import detect_backend, preferred_dtype, summary
        self.backend = detect_backend()
        self.base_model = base_model or self._default_base_for_backend()
        self._dtype_str = preferred_dtype(self.backend)
        self._tokenizer = None
        self._base = None
        self._peft: dict[str, Any] = {}
        self._configs: dict[str, dict[str, Any]] = {}
        print(f"[ensemble] device: {summary()}; base model: {self.base_model}")

    def _default_base_for_backend(self) -> str:
        # Mac-class hardware can't host the full 32B model; fall back to a
        # smaller Qwen variant when CUDA isn't available.
        if self.backend == "cuda":
            return "Qwen/Qwen3.6-35B"
        return "Qwen/Qwen3.6-35B"

    # --- lazy loaders ----------------------------------------------------
    def _ensure_base(self):
        if self._base is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)

        load_kwargs: dict[str, Any] = dict(
            torch_dtype=getattr(torch, self._dtype_str),
            trust_remote_code=True,
        )
        if self.backend == "cuda":
            load_kwargs["device_map"] = "auto"

        self._base = AutoModelForCausalLM.from_pretrained(self.base_model, **load_kwargs)
        if self.backend == "mps":
            self._base.to("mps")
        elif self.backend == "cpu":
            self._base.to("cpu")
        self._base.eval()

    def _load_adapter(self, model_key: str):
        if model_key in self._peft:
            return self._peft[model_key]
        from peft import PeftModel
        self._ensure_base()
        ckpt = REPO_ROOT / MODEL_REGISTRY[model_key]["checkpoint"]
        self._peft[model_key] = PeftModel.from_pretrained(self._base, str(ckpt))
        return self._peft[model_key]

    def _load_persona_tools(self, model_key: str):
        if model_key in self._configs:
            return self._configs[model_key]
        from shared.utils import load_yaml
        cfg = load_yaml(REPO_ROOT / MODEL_REGISTRY[model_key]["config"])
        # Import the matching tool definitions module dynamically.
        import importlib
        mod_name = MODEL_REGISTRY[model_key]["tools_module"]
        # Replace numeric prefix because Python disallows leading digits.
        mod_path = REPO_ROOT / mod_name.replace(".", "/") / ".."
        # easier: read the module file path directly
        tdef_file = (
            REPO_ROOT / "/".join(mod_name.split(".")[:-1]) / (mod_name.split(".")[-1] + ".py")
        )
        spec = importlib.util.spec_from_file_location(mod_name, tdef_file)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        self._configs[model_key] = {
            "persona": cfg["system_persona"],
            "tools": module.TOOLS,
        }
        return self._configs[model_key]

    # --- inference -------------------------------------------------------
    def predict(self, request: str, model_hint: str | None = None) -> dict[str, Any]:
        """Route ``request`` to a model and return the parsed tool call."""
        from shared.tool_calling_formats import parse_tool_call, system_prompt_with_tools

        decision = (
            RoutingDecision(model_hint, 1.0, "explicit hint")
            if model_hint else route_request(request)
        )
        cfg = self._load_persona_tools(decision.model)
        adapter = self._load_adapter(decision.model)

        import torch
        msgs = [
            {"role": "system", "content": system_prompt_with_tools(cfg["persona"], cfg["tools"])},
            {"role": "user", "content": request},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )
        enc = self._tokenizer(prompt_text, return_tensors="pt").to(adapter.device)
        with torch.no_grad():
            out = adapter.generate(**enc, max_new_tokens=512, do_sample=False)
        text = self._tokenizer.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
        )

        return {
            "routing": {"model": decision.model, "confidence": decision.confidence, "reason": decision.reason},
            "raw_text": text,
            "tool_call": parse_tool_call(text),
        }

def _cli() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Mixture-of-SLM ensemble runner")
    parser.add_argument("request", help="Natural-language user request")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY), default=None,
                        help="Force a specific model (skips routing)")
    parser.add_argument(
        "--base-model",
        default=None,
        help="Override the base model. Defaults to Qwen/Qwen3.6-35B on CUDA "
             "and Qwen/Qwen3.6-35B on Apple Silicon / CPU.",
    )
    parser.add_argument("--route-only", action="store_true",
                        help="Print the routing decision without loading any model.")
    args = parser.parse_args()

    if args.route_only:
        decision = (
            RoutingDecision(args.model, 1.0, "explicit hint")
            if args.model else route_request(args.request)
        )
        print(json.dumps(decision.__dict__, indent=2))
        return

    ens = Ensemble(base_model=args.base_model) if args.base_model else Ensemble()
    print(json.dumps(ens.predict(args.request, model_hint=args.model), indent=2))


if __name__ == "__main__":
    _cli()
