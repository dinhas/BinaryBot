from pathlib import Path
import pandas as pd

def write_report(path: Path, config: dict, experiments: pd.DataFrame, holdout: dict, limitations: list[str]):
    lines = ["# BTC/USDT Order-Flow Research Report", "", "## Configuration", "", "```json", __import__('json').dumps(config, indent=2, default=str), "```", "", "## Experiment table", ""]
    lines.append(experiments.to_markdown(index=False) if not experiments.empty else "No experiments were run.")
    lines += ["", "## Hold-out evaluation", "", __import__('json').dumps(holdout, indent=2, default=str), "", "## Limitations", ""]
    lines.extend(f"- {item}" for item in limitations)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def save_feature_definitions(path: Path, registry: list[dict], importance: dict):
    rows = []
    for item in registry:
        if item["name"] in importance:
            rows.append({**item, "importance": float(importance[item["name"]])})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(__import__('json').dumps(rows, indent=2), encoding="utf-8")
