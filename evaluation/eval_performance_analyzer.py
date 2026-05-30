"""Evaluate the performance-analyzer model. See eval_query_translator.py."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from evaluation._runner import main_for                          # noqa: E402
from shared.utils import load_yaml                                # noqa: E402


def main() -> None:
    cfg_path = REPO_ROOT / "models/3_performance_analyzer/training_config.yaml"
    cfg = load_yaml(cfg_path)

    sys.path.insert(0, str(REPO_ROOT / "models/3_performance_analyzer"))
    from src.tool_definitions import TOOLS  # type: ignore

    main_for(
        label="performance_analyzer",
        eval_file=str(REPO_ROOT / cfg["eval_file"].lstrip("./")),
        tools=TOOLS,
        persona=cfg["system_persona"],
    )


if __name__ == "__main__":
    main()
