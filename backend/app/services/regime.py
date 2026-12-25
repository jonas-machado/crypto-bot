import math
from typing import Any

import pandas as pd

from app.services.indicators import compute_indicators


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) or math.isinf(f) else f
    except Exception:
        return None


def detect_market_regime(df: pd.DataFrame) -> dict[str, Any]:
    """
    Classifica o regime atual de mercado usando ADX (força da tendência), EMAs 21/50/200
    e volatilidade (ATR% + largura de Bollinger):
    - BULL_TREND: tendência de alta definida (ADX >= 22 e preço/EMA21 acima da EMA50)
    - BEAR_TREND: tendência de queda forte (ADX >= 22 e preço/EMA21 abaixo da EMA50)
    - SIDEWAYS: consolidação / mercado lateral (ADX < 22 ou médias emboladas)
    """
    if df.empty or len(df) < 55:
        return {
            "regime": "UNKNOWN",
            "label": "Aquecendo indicadores",
            "recommended_mode": "Aguardando histórico mínimo de 55 candles",
            "adx_14": None,
            "atr_pct": None,
            "bb_width": None,
            "trend_bias": "NEUTRAL",
        }

    enriched = df if "adx_14" in df.columns and "ema_50" in df.columns else compute_indicators(df)
    last = enriched.iloc[-1]

    close = _safe_float(last.get("close")) or 0.0
    adx = _safe_float(last.get("adx_14"))
    ema21 = _safe_float(last.get("ema_21"))
    ema50 = _safe_float(last.get("ema_50"))
    ema200 = _safe_float(last.get("ema_200"))
    atr_14 = _safe_float(last.get("atr_14"))
    bb_width = _safe_float(last.get("bb_width"))
    atr_pct = round((atr_14 / close) * 100.0, 3) if atr_14 is not None and close > 0 else None

    if adx is None or ema21 is None or ema50 is None or close <= 0:
        return {
            "regime": "UNKNOWN",
            "label": "Calculando regime",
            "recommended_mode": "Aguardando fechamento completo das médias",
            "adx_14": round(adx, 2) if adx is not None else None,
            "atr_pct": atr_pct,
            "bb_width": round(bb_width, 2) if bb_width is not None else None,
            "trend_bias": "NEUTRAL",
        }

    macro_bull = ema200 is None or ema50 >= ema200 * 0.995
    is_bull_structure = ema21 > ema50 and close >= ema50 and macro_bull
    is_bear_structure = ema21 < ema50 and close < ema50

    if adx >= 22.0 and is_bull_structure:
        return {
            "regime": "BULL_TREND",
            "label": "Tendência de Alta",
            "recommended_mode": "Seguir tendência (IA/EMA) + Trailing Stop livre",
            "adx_14": round(adx, 2),
            "atr_pct": atr_pct,
            "bb_width": round(bb_width, 2) if bb_width is not None else None,
            "trend_bias": "BULL",
        }

    if adx >= 22.0 and is_bear_structure:
        return {
            "regime": "BEAR_TREND",
            "label": "Queda • Modo Proteção",
            "recommended_mode": "Ficar em caixa (USDT) — bloqueia compras contra tendência",
            "adx_14": round(adx, 2),
            "atr_pct": atr_pct,
            "bb_width": round(bb_width, 2) if bb_width is not None else None,
            "trend_bias": "BEAR",
        }

    return {
        "regime": "SIDEWAYS",
        "label": "Mercado Lateral",
        "recommended_mode": "Reversão à média (Bollinger + RSI) — compra suporte, realiza topo",
        "adx_14": round(adx, 2),
        "atr_pct": atr_pct,
        "bb_width": round(bb_width, 2) if bb_width is not None else None,
        "trend_bias": "NEUTRAL",
    }
