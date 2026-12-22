import pandas as pd

from app.strategies.base import BaseStrategy, SignalAction, SignalResult


class BollingerRsiStrategy(BaseStrategy):
    """Estratégia clássica de reversão à média (Bandas de Bollinger + RSI)."""

    name = "bollinger_rsi"
    title = "Bollinger + RSI (Reversão à Média)"
    description = (
        "Compra quando o preço toca/rompe a banda inferior de Bollinger com RSI < 35. "
        "Vende quando o preço retorna à banda superior ou RSI entra em sobrecompra (>68)."
    )
    min_candles = 30

    def evaluate(self, df: pd.DataFrame, has_open_position: bool) -> SignalResult:
        if len(df) < self.min_candles:
            return SignalResult(
                action=SignalAction.HOLD,
                reason=f"Aguardando histórico mínimo ({len(df)}/{self.min_candles} candles)",
            )

        curr = df.iloc[-1]
        required = ["close", "bb_lower", "bb_middle", "bb_upper", "rsi_14"]
        if any(pd.isna(curr.get(col)) for col in required):
            return SignalResult(SignalAction.HOLD, "Indicadores ainda em aquecimento")

        close = float(curr["close"])
        bb_lower = float(curr["bb_lower"])
        bb_upper = float(curr["bb_upper"])
        rsi_curr = float(curr["rsi_14"])

        if not has_open_position:
            if close <= bb_lower * 1.002 and rsi_curr <= 35.0:
                return SignalResult(
                    action=SignalAction.BUY,
                    reason=(
                        f"Preço ({close:.2f}) na banda inferior ({bb_lower:.2f}) "
                        f"com RSI={rsi_curr:.1f}"
                    ),
                    confidence=0.78,
                )
            return SignalResult(
                action=SignalAction.HOLD,
                reason=(
                    f"Aguardando sobrevenda (Preço={close:.2f}, "
                    f"BB_Inf={bb_lower:.2f}, RSI={rsi_curr:.1f})"
                ),
            )

        if close >= bb_upper * 0.998 or rsi_curr >= 68.0:
            return SignalResult(
                action=SignalAction.SELL,
                reason=(
                    f"Alvo de reversão atingido (Preço={close:.2f}, "
                    f"BB_Sup={bb_upper:.2f}, RSI={rsi_curr:.1f})"
                ),
                confidence=0.75,
            )

        return SignalResult(
            action=SignalAction.HOLD,
            reason=f"Mantendo posição aguardando reversão (RSI={rsi_curr:.1f})",
        )
