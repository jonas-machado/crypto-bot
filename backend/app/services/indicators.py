import math
from typing import Any

import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, ADXIndicator, EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator


def _clean_float(value: Any, decimals: int = 6) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, decimals)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula a bateria completa das 4 famílias de indicadores técnicos em um DataFrame OHLCV."""
    result = df.copy()
    if result.empty:
        return result

    close = result["close"].astype(float)
    high = result["high"].astype(float)
    low = result["low"].astype(float)
    volume = result["volume"].astype(float)

    # 1. Tendência (EMAs, MACD, ADX)
    result["ema_9"] = EMAIndicator(close=close, window=9).ema_indicator()
    result["ema_21"] = EMAIndicator(close=close, window=21).ema_indicator()
    result["ema_50"] = EMAIndicator(close=close, window=50).ema_indicator()
    result["ema_200"] = EMAIndicator(close=close, window=200).ema_indicator()

    macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    result["macd"] = macd.macd()
    result["macd_signal"] = macd.macd_signal()
    result["macd_diff"] = macd.macd_diff()

    if len(result) >= 30:
        adx = ADXIndicator(high=high, low=low, close=close, window=14)
        result["adx_14"] = adx.adx()
    else:
        result["adx_14"] = float("nan")

    # 2. Momentum (RSI, Estocástico)
    result["rsi_14"] = RSIIndicator(close=close, window=14).rsi()
    if len(result) >= 14:
        stoch = StochasticOscillator(high=high, low=low, close=close, window=14, smooth_window=3)
        result["stoch_k"] = stoch.stoch()
        result["stoch_d"] = stoch.stoch_signal()
    else:
        result["stoch_k"] = float("nan")
        result["stoch_d"] = float("nan")

    # 3. Volatilidade (Bandas de Bollinger, ATR)
    bb = BollingerBands(close=close, window=20, window_dev=2)
    result["bb_upper"] = bb.bollinger_hband()
    result["bb_middle"] = bb.bollinger_mavg()
    result["bb_lower"] = bb.bollinger_lband()
    result["bb_width"] = bb.bollinger_wband()

    if len(result) >= 15:
        atr = AverageTrueRange(high=high, low=low, close=close, window=14)
        result["atr_14"] = atr.average_true_range()
    else:
        result["atr_14"] = float("nan")

    # 4. Volume (Média de volume, Ratio, OBV)
    result["volume_sma_20"] = volume.rolling(window=20).mean()
    result["volume_ratio"] = volume / result["volume_sma_20"].replace(0, float("nan"))
    result["obv"] = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()

    return result


def extract_latest_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    """Extrai o snapshot JSON limpo do último candle com leituras amigáveis dos indicadores."""
    if df.empty:
        return {}

    row = df.iloc[-1]
    close = _clean_float(row.get("close"), 4)
    ema_9 = _clean_float(row.get("ema_9"), 4)
    ema_21 = _clean_float(row.get("ema_21"), 4)
    ema_50 = _clean_float(row.get("ema_50"), 4)
    ema_200 = _clean_float(row.get("ema_200"), 4)
    rsi = _clean_float(row.get("rsi_14"), 2)
    adx = _clean_float(row.get("adx_14"), 2)
    atr = _clean_float(row.get("atr_14"), 4)
    macd = _clean_float(row.get("macd"), 4)
    macd_signal = _clean_float(row.get("macd_signal"), 4)
    macd_diff = _clean_float(row.get("macd_diff"), 4)
    bb_upper = _clean_float(row.get("bb_upper"), 4)
    bb_middle = _clean_float(row.get("bb_middle"), 4)
    bb_lower = _clean_float(row.get("bb_lower"), 4)
    bb_width = _clean_float(row.get("bb_width"), 2)
    stoch_k = _clean_float(row.get("stoch_k"), 2)
    stoch_d = _clean_float(row.get("stoch_d"), 2)
    vol_ratio = _clean_float(row.get("volume_ratio"), 2)
    obv = _clean_float(row.get("obv"), 2)

    trend_label = "Neutro"
    if ema_9 is not None and ema_21 is not None:
        trend_label = "Alta" if ema_9 > ema_21 else "Baixa"

    rsi_label = "Neutro"
    if rsi is not None:
        if rsi >= 70:
            rsi_label = "Sobrecomprado"
        elif rsi <= 30:
            rsi_label = "Sobrevendido"

    atr_pct = round((atr / close) * 100, 2) if atr is not None and close else None

    return {
        "price": close,
        "ema_9": ema_9,
        "ema_21": ema_21,
        "ema_50": ema_50,
        "ema_200": ema_200,
        "macd": macd,
        "macd_signal": macd_signal,
        "macd_diff": macd_diff,
        "adx_14": adx,
        "rsi_14": rsi,
        "stoch_k": stoch_k,
        "stoch_d": stoch_d,
        "bb_upper": bb_upper,
        "bb_middle": bb_middle,
        "bb_lower": bb_lower,
        "bb_width": bb_width,
        "atr_14": atr,
        "atr_pct": atr_pct,
        "volume_ratio": vol_ratio,
        "obv": obv,
        "summary": {
            "trend": trend_label,
            "rsi_zone": rsi_label,
            "strong_trend": bool(adx is not None and adx >= 25),
            "high_volume": bool(vol_ratio is not None and vol_ratio >= 1.2),
        },
    }
