import pandas as pd

from app.services.ml_trainer import load_trained_model
from app.services.regime import detect_market_regime
from app.strategies.base import BaseStrategy, SignalAction, SignalResult
from app.strategies.bollinger_rsi import BollingerRsiStrategy
from app.strategies.ema_rsi import EmaRsiStrategy
from app.strategies.ml_lgbm import MlLgbmStrategy


class AdaptiveRegimeStrategy(BaseStrategy):
    """
    Degrau 3 — Meta-Estratégia Adaptativa por Regime de Mercado:
    - Tendência de Alta (ADX >= 22, EMA21 > EMA50): usa IA LightGBM (se treinada) ou EMA 9/21 + RSI.
    - Mercado Lateral (ADX < 22): troca automaticamente para Bollinger + RSI (reversão à média).
    - Tendência de Queda (ADX >= 22, EMA21 < EMA50): Modo Proteção (bloqueia novas compras).
    """

    name = "adaptive_regime"
    title = "Regime Adaptativo (Tendência / Lateral / Proteção)"
    description = (
        "Detecta automaticamente o regime do mercado via ADX + EMAs: surfa tendências de alta "
        "(IA LightGBM ou EMA+RSI), opera reversão à média em lateralização (Bollinger+RSI) e "
        "protege o caixa em quedas fortes."
    )
    min_candles = 60

    def __init__(self) -> None:
        self._ema = EmaRsiStrategy()
        self._bb = BollingerRsiStrategy()
        self._ml = MlLgbmStrategy()

    def evaluate(self, df: pd.DataFrame, has_open_position: bool) -> SignalResult:
        if len(df) < self.min_candles:
            return SignalResult(
                action=SignalAction.HOLD,
                reason=f"Aguardando histórico mínimo ({len(df)}/{self.min_candles} candles)",
            )

        reg = detect_market_regime(df)
        regime_code = reg["regime"]
        adx_txt = f"ADX {reg['adx_14']}" if reg.get("adx_14") is not None else "ADX --"

        if regime_code == "BEAR_TREND":
            if not has_open_position:
                return SignalResult(
                    action=SignalAction.HOLD,
                    reason=(
                        f"[QUEDA/PROTEÇÃO • {adx_txt}] Tendência baixista forte; "
                        "compras bloqueadas para preservar caixa."
                    ),
                    confidence=0.85,
                )

            last = df.iloc[-1]
            ema9 = float(last.get("ema_9", 0.0))
            ema21 = float(last.get("ema_21", 0.0))
            rsi = float(last.get("rsi_14", 50.0))
            if ema9 < ema21 or rsi < 42.0:
                return SignalResult(
                    action=SignalAction.SELL,
                    reason=(
                        f"[QUEDA/PROTEÇÃO • {adx_txt}] Encerrando posição contra tendência "
                        f"(RSI {rsi:.1f})"
                    ),
                    confidence=0.85,
                )
            return SignalResult(
                action=SignalAction.HOLD,
                reason=f"[QUEDA/PROTEÇÃO • {adx_txt}] Monitorando saída protetora",
                confidence=0.5,
            )

        if regime_code == "BULL_TREND":
            # Usa modelo de IA se existir para este par/timeframe; caso contrário usa EMA+RSI
            sym = df.attrs.get("symbol")
            tf = df.attrs.get("timeframe")
            has_ml = load_trained_model(symbol=sym, timeframe=tf) is not None
            sub = self._ml if has_ml else self._ema
            sig = sub.evaluate(df, has_open_position=has_open_position)
            tag = "ALTA/IA" if has_ml else "ALTA/EMA"
            return SignalResult(
                action=sig.action,
                reason=f"[{tag} • {adx_txt}] {sig.reason}",
                confidence=sig.confidence,
            )

        # Mercado lateral (SIDEWAYS) ou indefinido -> Reversão à Média (Bollinger + RSI)
        sig = self._bb.evaluate(df, has_open_position=has_open_position)
        return SignalResult(
            action=sig.action,
            reason=f"[LATERAL/BB • {adx_txt}] {sig.reason}",
            confidence=sig.confidence,
        )
