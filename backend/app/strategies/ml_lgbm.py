import pandas as pd

from app.services.ml_trainer import FEATURE_COLUMNS, build_feature_matrix, load_trained_model
from app.strategies.base import BaseStrategy, SignalAction, SignalResult


class MlLgbmStrategy(BaseStrategy):
    """
    Estratégia impulsionada por Machine Learning (LightGBM / Gradient Boosting):
    prevê a probabilidade de atingir o alvo de alta antes do stop usando 20 features técnicas.
    """

    name = "ml_lgbm"
    title = "IA LightGBM (Machine Learning)"
    description = (
        "Usa o modelo treinado na aba IA & Quant (20 features de tendência, momentum, "
        "volatilidade e volume). Só compra quando a confiança da IA supera o limiar configurado."
    )
    min_candles = 60

    def evaluate(self, df: pd.DataFrame, has_open_position: bool) -> SignalResult:
        if len(df) < self.min_candles:
            return SignalResult(
                action=SignalAction.HOLD,
                reason=f"Aguardando histórico mínimo ({len(df)}/{self.min_candles} candles)",
            )

        bundle = load_trained_model(
            symbol=df.attrs.get("symbol"),
            timeframe=df.attrs.get("timeframe"),
        )
        if bundle is None:
            return SignalResult(
                action=SignalAction.HOLD,
                reason="Nenhum modelo de IA treinado ainda. Treine na aba IA & Quant.",
            )

        model = bundle["model"]
        meta = bundle.get("metadata", {})
        buy_th = float(meta.get("buy_threshold", 0.58))
        sell_th = float(meta.get("sell_threshold", 0.40))
        engine = str(meta.get("engine", "LightGBM"))

        feats = build_feature_matrix(df)
        latest = feats.iloc[[-1]][FEATURE_COLUMNS]
        if latest.isna().any(axis=1).iloc[0]:
            return SignalResult(
                action=SignalAction.HOLD,
                reason="Features da IA ainda em aquecimento.",
            )

        prob_up = float(model.predict_proba(latest)[0, 1])
        prob_pct = round(prob_up * 100.0, 1)

        if not has_open_position:
            if prob_up >= buy_th:
                return SignalResult(
                    action=SignalAction.BUY,
                    reason=(
                        f"{engine} prevê alta com {prob_pct}% de confiança "
                        f"(limiar >= {round(buy_th * 100)}%)"
                    ),
                    confidence=round(prob_up, 3),
                )
            return SignalResult(
                action=SignalAction.HOLD,
                reason=(
                    f"{engine}: confiança {prob_pct}% abaixo do limiar de compra "
                    f"({round(buy_th * 100)}%)"
                ),
                confidence=round(prob_up, 3),
            )

        if prob_up <= sell_th:
            return SignalResult(
                action=SignalAction.SELL,
                reason=(
                    f"{engine} detectou perda de força: confiança caiu para {prob_pct}% "
                    f"(<= {round(sell_th * 100)}%)"
                ),
                confidence=round(1.0 - prob_up, 3),
            )

        return SignalResult(
            action=SignalAction.HOLD,
            reason=f"{engine}: mantendo posição (confiança atual {prob_pct}%)",
            confidence=round(prob_up, 3),
        )
