from app.strategies.adaptive_regime import AdaptiveRegimeStrategy
from app.strategies.base import BaseStrategy
from app.strategies.bollinger_rsi import BollingerRsiStrategy
from app.strategies.ema_rsi import EmaRsiStrategy
from app.strategies.ml_lgbm import MlLgbmStrategy

_STRATEGIES: dict[str, type[BaseStrategy]] = {
    AdaptiveRegimeStrategy.name: AdaptiveRegimeStrategy,
    EmaRsiStrategy.name: EmaRsiStrategy,
    BollingerRsiStrategy.name: BollingerRsiStrategy,
    MlLgbmStrategy.name: MlLgbmStrategy,
}


def get_strategy(name: str) -> BaseStrategy:
    cls = _STRATEGIES.get(name)
    if cls is None:
        available = ", ".join(_STRATEGIES.keys())
        raise ValueError(f"Estratégia '{name}' não encontrada. Disponíveis: {available}")
    return cls()


def list_strategies() -> list[dict[str, str]]:
    return [
        {
            "name": cls.name,
            "title": cls.title,
            "description": cls.description,
        }
        for cls in _STRATEGIES.values()
    ]
