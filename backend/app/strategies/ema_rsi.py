import pandas as pd

from app.strategies.base import BaseStrategy, SignalAction, SignalResult


class EmaRsiStrategy(BaseStrategy):
    """Estratégia clássica de tendência + momentum (EMA 9/21 + RSI + MACD)."""

    name = "ema_rsi"
    title = "EMA 9/21 + RSI (Tendência)"
    description = (
        "Compra quando EMA 9 cruza acima da EMA 21 com RSI em zona saudável (42-68) "
        "e MACD positivo. Vende quando EMA 9 perde a EMA 21 ou RSI fica muito esticado."
    )
    min_candles = 55

    def evaluate(self, df: pd.DataFrame, has_open_position: bool) -> SignalResult:
        if len(df) < self.min_candles:
            return SignalResult(
                action=SignalAction.HOLD,
                reason=f"Aguardando histórico mínimo ({len(df)}/{self.min_candles} candles)",
            )

        prev = df.iloc[-2]
        curr = df.iloc[-1]

        required = ["ema_9", "ema_21", "rsi_14", "macd_diff"]
        if any(pd.isna(curr.get(col)) or pd.isna(prev.get(col)) for col in required):
            return SignalResult(SignalAction.HOLD, "Indicadores ainda em aquecimento")

        ema9_prev, ema21_prev = float(prev["ema_9"]), float(prev["ema_21"])
        ema9_curr, ema21_curr = float(curr["ema_9"]), float(curr["ema_21"])
        rsi_curr = float(curr["rsi_14"])
        macd_diff = float(curr["macd_diff"])
        vol_ratio = float(curr["volume_ratio"]) if not pd.isna(curr.get("volume_ratio")) else 1.0

        bullish_cross = ema9_prev <= ema21_prev and ema9_curr > ema21_curr
        bearish_cross = ema9_prev >= ema21_prev and ema9_curr < ema21_curr
        uptrend_momentum = ema9_curr > ema21_curr and macd_diff > 0 and 45.0 <= rsi_curr <= 65.0

        if not has_open_position:
            if bullish_cross and 40.0 <= rsi_curr <= 68.0:
                macd_bonus = 0.15 if macd_diff > 0 else 0.0
                vol_bonus = 0.1 if vol_ratio >= 1.1 else 0.0
                confidence = min(0.95, 0.7 + macd_bonus + vol_bonus)
                return SignalResult(
                    action=SignalAction.BUY,
                    reason=(
                        f"Cruzamento altista EMA9 ({ema9_curr:.2f}) > EMA21 ({ema21_curr:.2f}), "
                        f"RSI={rsi_curr:.1f}, Vol={vol_ratio:.2f}x"
                    ),
                    confidence=round(confidence, 2),
                )
            if uptrend_momentum and float(prev["macd_diff"]) <= 0 and vol_ratio >= 1.0:
                return SignalResult(
                    action=SignalAction.BUY,
                    reason=(
                        f"Continuação de alta: EMA9 > EMA21, MACD virou positivo "
                        f"({macd_diff:.3f}), RSI={rsi_curr:.1f}"
                    ),
                    confidence=0.68,
                )
            return SignalResult(
                action=SignalAction.HOLD,
                reason=(
                    f"Sem entrada clara (EMA9={ema9_curr:.2f}, "
                    f"EMA21={ema21_curr:.2f}, RSI={rsi_curr:.1f})"
                ),
            )

        # Posição aberta: checa sinal técnico de saída (além de SL/TP/Trailing no PaperTrader)
        if bearish_cross:
            return SignalResult(
                action=SignalAction.SELL,
                reason=f"Cruzamento baixista EMA9 ({ema9_curr:.2f}) < EMA21 ({ema21_curr:.2f})",
                confidence=0.8,
            )
        if rsi_curr >= 78.0 and macd_diff < float(prev["macd_diff"]):
            return SignalResult(
                action=SignalAction.SELL,
                reason=f"Sobrecompra extrema com perda de força (RSI={rsi_curr:.1f})",
                confidence=0.72,
            )

        return SignalResult(
            action=SignalAction.HOLD,
            reason=(
                f"Mantendo posição (EMA9={ema9_curr:.2f}, "
                f"EMA21={ema21_curr:.2f}, RSI={rsi_curr:.1f})"
            ),
        )
