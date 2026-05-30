"""Shared training-time utilities used by all three models.

The per-model ``finetune.py`` scripts are tiny wrappers around
``run_lora_finetune`` defined here. The per-model ``dataset.py`` scripts
build on ``build_chat_dataset``. Keeping the heavy logic in one place
ensures the three models train with an identical recipe, only differing
in their data and system persona.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared.device import (                  # noqa: E402
    detect_backend,
    patch_base_config,
    patch_training_config,
    summary as device_summary,
)
from shared.tool_calling_formats import (   # noqa: E402
    system_prompt_with_tools,
    render_tool_call,
)
from shared.utils import load_yaml, read_jsonl  # noqa: E402


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

def _format_user_turn(instruction: str, ctx: str | None) -> str:
    if ctx:
        return f"{instruction}\n\nContext:\n{ctx}"
    return instruction


def _format_assistant_turn(output: dict[str, Any]) -> str:
    body = render_tool_call(output["tool_use"], output["parameters"])
    expl = output.get("explanation")
    if expl:
        body = f"{body}\n\n{expl}"
    return body


def build_chat_dataset(
    jsonl_path: str | os.PathLike,
    *,
    persona: str,
    tools: list[dict[str, Any]],
    tokenizer,
    max_seq_length: int = 2048,
):
    """Load a JSONL file and convert each row to a tokenized chat example.

    Returns a Hugging Face ``datasets.Dataset`` with ``input_ids``,
    ``attention_mask`` and ``labels`` columns. Loss is masked on the
    system + user turns so we only train on the assistant tool-call.
    """
    from datasets import Dataset

    rows = read_jsonl(jsonl_path)
    system_text = system_prompt_with_tools(persona, tools)

    def _to_id_list(template_out: Any) -> list[int]:
        """Normalise the various return shapes of apply_chat_template across
        transformers 4.x / 5.x to a flat ``list[int]``."""
        # transformers 4.x with tokenize=True -> list[int]
        if isinstance(template_out, list) and (not template_out or isinstance(template_out[0], int)):
            return list(template_out)
        # transformers 5.x with tokenize=True -> BatchEncoding-like
        if hasattr(template_out, "input_ids"):
            ids = template_out.input_ids
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            if ids and isinstance(ids[0], list):  # batched [[...]]
                ids = ids[0]
            return list(ids)
        if isinstance(template_out, dict) and "input_ids" in template_out:
            ids = template_out["input_ids"]
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return list(ids)
        # Fallback: render to text + tokenise.
        text = template_out if isinstance(template_out, str) else str(template_out)
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    tokenised: list[dict[str, list[int]]] = []
    for row in rows:
        user_text = _format_user_turn(row["instruction"], row.get("input"))
        assistant_text = _format_assistant_turn(row["output"])

        prompt_messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ]
        full_messages = prompt_messages + [
            {"role": "assistant", "content": assistant_text}
        ]

        prompt_ids = _to_id_list(tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True,
        ))
        full_ids = _to_id_list(tokenizer.apply_chat_template(
            full_messages, tokenize=True, add_generation_prompt=False,
        ))

        # If the full sequence is too long, *first* try to keep the
        # assistant turn intact by trimming the prompt (system+user)
        # from the left. Naive right-truncation would drop the
        # assistant tokens, which are the only positions that carry
        # non-masked labels and therefore the only positions training
        # learns from.
        assistant_len = len(full_ids) - len(prompt_ids)
        if len(full_ids) > max_seq_length and assistant_len > 0:
            keep_prompt = max(1, max_seq_length - assistant_len)
            prompt_ids = prompt_ids[-keep_prompt:]
            full_ids = prompt_ids + full_ids[-assistant_len:]
        elif len(full_ids) > max_seq_length:
            full_ids = full_ids[:max_seq_length]

        labels = [-100] * min(len(prompt_ids), len(full_ids))
        labels.extend(full_ids[len(prompt_ids):])
        labels = labels[: len(full_ids)]

        tokenised.append({
            "input_ids": list(full_ids),
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })

    return Dataset.from_list(tokenised)


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------

@dataclass
class FinetuneArgs:
    """Resolved configuration after merging shared + per-model YAML."""
    base_config: dict[str, Any]
    train_config: dict[str, Any]
    persona: str
    tools: list[dict[str, Any]]
    train_file: str
    eval_file: str
    output_dir: str


def run_lora_finetune(args: FinetuneArgs) -> None:
    """Execute LoRA fine-tuning. Imports of heavy ML libraries are
    deferred so the data-generation / evaluation tooling does not pay the
    import cost."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model

    backend = detect_backend()
    print(f"[finetune] device backend: {device_summary()}")

    base = patch_base_config(args.base_config, backend)
    cfg = patch_training_config(args.train_config, backend)

    bnb = None
    if backend == "cuda" and base.get("load_in_4bit", False):
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, base["bnb_4bit_compute_dtype"]),
            bnb_4bit_quant_type=base["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=base["bnb_4bit_use_double_quant"],
        )

    tokenizer = AutoTokenizer.from_pretrained(
        base["model_name"],
        trust_remote_code=base.get("trust_remote_code", True),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Pick a placement strategy that works on each backend:
    #   cuda -> device_map='auto' (accelerate sharding works well)
    #   mps  -> load on CPU, then move the patched (LoRA) model to MPS
    #   cpu  -> stay on CPU
    load_kwargs: dict[str, Any] = dict(
        torch_dtype=getattr(torch, base.get("torch_dtype", "float16")),
        trust_remote_code=base.get("trust_remote_code", True),
    )
    if backend == "cuda":
        load_kwargs["device_map"] = "auto"
        if bnb is not None:
            load_kwargs["quantization_config"] = bnb

    model = AutoModelForCausalLM.from_pretrained(base["model_name"], **load_kwargs)

    if bnb is not None:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"],
        bias=cfg.get("lora_bias", "none"),
        task_type=cfg.get("lora_task_type", "CAUSAL_LM"),
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # On MPS / CPU the model was loaded on CPU; move it to the target
    # device after LoRA is attached so adapter weights land on-device too.
    if backend == "mps":
        model.to("mps")
    elif backend == "cpu":
        model.to("cpu")

    train_ds = build_chat_dataset(
        args.train_file,
        persona=args.persona,
        tools=args.tools,
        tokenizer=tokenizer,
        max_seq_length=cfg["max_seq_length"],
    )
    eval_ds = build_chat_dataset(
        args.eval_file,
        persona=args.persona,
        tools=args.tools,
        tokenizer=tokenizer,
        max_seq_length=cfg["max_seq_length"],
    )

    # Transformers 5.x renamed ``evaluation_strategy`` -> ``eval_strategy``
    # and ``Trainer(tokenizer=...)`` -> ``Trainer(processing_class=...)``.
    # Detect at runtime so the same code works on 4.x and 5.x.
    import inspect
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    eval_strategy_kw = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    ta_kwargs: dict[str, Any] = dict(
        output_dir=args.output_dir,
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_steps=cfg["warmup_steps"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        optim=cfg["optim"],
        gradient_checkpointing=cfg["gradient_checkpointing"] and backend != "mps",
        bf16=cfg["bf16"],
        fp16=cfg["fp16"],
        save_strategy=cfg["save_strategy"],
        save_total_limit=cfg["save_total_limit"],
        logging_steps=cfg["logging_steps"],
        report_to=cfg["report_to"],
        seed=cfg["seed"],
        remove_unused_columns=False,
    )
    ta_kwargs[eval_strategy_kw] = cfg.get("evaluation_strategy", "no")
    if cfg.get("evaluation_strategy", "no") == "steps":
        ta_kwargs["eval_steps"] = cfg["eval_steps"]
    if cfg["save_strategy"] == "steps":
        ta_kwargs["save_steps"] = cfg["save_steps"]
    if cfg.get("load_best_model_at_end", False):
        ta_kwargs["load_best_model_at_end"] = True
        ta_kwargs["metric_for_best_model"] = cfg.get("metric_for_best_model", "eval_loss")
        ta_kwargs["greater_is_better"] = cfg.get("greater_is_better", False)

    training_args = TrainingArguments(**ta_kwargs)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
        label_pad_token_id=-100,
    )

    trainer_params = set(inspect.signature(Trainer.__init__).parameters)
    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    if eval_ds is not None and ta_kwargs[eval_strategy_kw] != "no":
        trainer_kwargs["eval_dataset"] = eval_ds
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "tools.json"), "w") as f:
        json.dump({"persona": args.persona, "tools": args.tools}, f, indent=2)


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------

def resolve_config(
    model_yaml: str | os.PathLike,
    base_yaml: str | os.PathLike | None = None,
    shared_train_yaml: str | os.PathLike | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load (base, train) configs, merging shared defaults with the
    per-model override file passed on the CLI.

    Parameters
    ----------
    model_yaml:
        Per-model training config (always required).
    base_yaml:
        Optional override for the base-model config. Defaults to
        ``config/qwen_base_config.yaml``; pass
        ``config/qwen_base_config.mps.yaml`` for Apple Silicon.
    shared_train_yaml:
        Optional override for the shared training-parameter file.
        Defaults to ``config/training_params.yaml``; pass
        ``config/training_params.mps.yaml`` for Apple Silicon.
    """
    repo_root = REPO_ROOT
    base = load_yaml(base_yaml or (repo_root / "config" / "qwen_base_config.yaml"))
    shared_train = load_yaml(
        shared_train_yaml or (repo_root / "config" / "training_params.yaml")
    )
    per_model = load_yaml(model_yaml)
    train = {**shared_train, **per_model}
    return base, train
