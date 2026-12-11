"""Configuration primitives for reproducible research runs."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json

@dataclass(frozen=True)
class ResearchConfig:
    symbol: str = "BTCUSDT"
    timezone: str = "UTC"
    decision_after_bar_close: bool = True
    fee_per_side: float = 0.001
    slippage_per_side: float = 0.0001
    atr_window: int = 20
    max_hold_minutes: int = 5
    tp_multiple: float = 1.5
    sl_multiple: float = 1.0
    probability_threshold: float = 0.55
    holdout_days: int = 30
    train_days: int = 60
    test_days: int = 30
    embargo_minutes: int = 60
    seed: int = 42
    artifact_dir: Path = field(default_factory=lambda: Path("artifacts"))

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["artifact_dir"] = str(self.artifact_dir)
        return value

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

@dataclass(frozen=True)
class BarrierSpec:
    tp_multiple: float
    sl_multiple: float
    max_hold_minutes: int
    mode: str = "atr"
    width_bps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
