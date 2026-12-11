from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from btc_research.config import ResearchConfig, BarrierSpec
from btc_research.features.pipeline import build_features
from btc_research.labels.triple_barrier import triple_barrier


def main():
    parser = argparse.ArgumentParser(description="Run BTC/USDT feature research stages on local Parquet bars.")
    parser.add_argument("--bars", type=Path, required=True, help="Minute-bar Parquet file")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--start-after-close", action="store_true")
    args = parser.parse_args()
    bars = pd.read_parquet(args.bars)
    config = ResearchConfig(artifact_dir=args.artifacts, decision_after_bar_close=args.start_after_close)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    config.save(args.artifacts / "config.json")
    features, registry = build_features(bars, config.decision_after_bar_close)
    features.to_parquet(args.artifacts / "features.parquet", index=False)
    (args.artifacts / "feature_registry.json").write_text(__import__('json').dumps(registry, indent=2), encoding="utf-8")
    labels = triple_barrier(bars, BarrierSpec(config.tp_multiple, config.sl_multiple, config.max_hold_minutes))
    pd.DataFrame({"timestamp": bars.timestamp, "label": labels.labels, "label_end": labels.end_times}).to_parquet(args.artifacts / "labels.parquet", index=False)
    print(f"Built {features.shape[1] - 1} features and {labels.labels.notna().sum()} labels")

if __name__ == "__main__":
    main()
