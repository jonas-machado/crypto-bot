from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd


class SignalAction(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(slots=True)
class SignalResult:
    action: SignalAction
    reason: str
    confidence: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    """Interface base para estratégias plugáveis (usada ao vivo e no backtest)."""

    name: str = ""
    title: str = ""
    description: str = ""
    min_candles: int = 55

    @abstractmethod
    def evaluate(self, df: pd.DataFrame, has_open_position: bool) -> SignalResult:
        """Avalia o último candle fechado do DataFrame já enriquecido com indicadores."""
