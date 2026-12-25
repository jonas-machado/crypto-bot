import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score

from app.services.indicators import compute_indicators
from app.services.paper_trader import (
    PositionState,
    RiskConfig,
    evaluate_exit_rules,
    resolve_effective_risk_pcts,
)

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except Exception:
    LGBMClassifier = None
    HAS_LIGHTGBM = False

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"

FEATURE_COLUMNS: list[str] = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "dist_ema9",
    "dist_ema21",
    "dist_ema50",
    "ema9_vs_21",
    "ema21_vs_50",
    "rsi_14",
    "rsi_delta_3",
    "stoch_k",
    "stoch_d",
    "macd_diff_pct",
    "adx_14",
    "bb_pos",
    "bb_width",
    "atr_pct",
    "volume_ratio",
    "obv_slope_5",
]

FEATURE_LABELS_PT: dict[str, str] = {
    "ret_1": "Retorno 1 candle",
    "ret_3": "Retorno 3 candles",
    "ret_6": "Retorno 6 candles",
    "ret_12": "Retorno 12 candles",
    "dist_ema9": "Distância EMA 9",
    "dist_ema21": "Distância EMA 21",
    "dist_ema50": "Distância EMA 50",
    "ema9_vs_21": "Spread EMA 9/21",
    "ema21_vs_50": "Spread EMA 21/50",
    "rsi_14": "RSI (14)",
    "rsi_delta_3": "Variação RSI (3)",
    "stoch_k": "Estocástico %K",
    "stoch_d": "Estocástico %D",
    "macd_diff_pct": "MACD Histograma (%)",
    "adx_14": "Força Tendência ADX",
    "bb_pos": "Posição Bollinger",
    "bb_width": "Largura Bollinger",
    "atr_pct": "Volatilidade ATR (%)",
    "volume_ratio": "Volume Relativo",
    "obv_slope_5": "Inclinação OBV (5)",
}


def _model_filename(symbol: str, timeframe: str) -> Path:
    safe_sym = symbol.upper().replace("/", "_").replace(" ", "")
    safe_tf = timeframe.lower().replace("/", "")
    return MODELS_DIR / f"ml_{safe_sym}_{safe_tf}.joblib"


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constrói 20 features adimensionais (independentes da escala de preço) a partir
    dos indicadores técnicos. Usa apenas informações até o candle t (zero data leakage).
    """
    enriched = df if "ema_9" in df.columns and "rsi_14" in df.columns else compute_indicators(df)
    close = enriched["close"].astype(float).replace(0, np.nan)
    feats = pd.DataFrame(index=enriched.index)

    feats["ret_1"] = close.pct_change(1) * 100.0
    feats["ret_3"] = close.pct_change(3) * 100.0
    feats["ret_6"] = close.pct_change(6) * 100.0
    feats["ret_12"] = close.pct_change(12) * 100.0

    feats["dist_ema9"] = ((close - enriched["ema_9"]) / close) * 100.0
    feats["dist_ema21"] = ((close - enriched["ema_21"]) / close) * 100.0
    feats["dist_ema50"] = ((close - enriched["ema_50"]) / close) * 100.0
    feats["ema9_vs_21"] = ((enriched["ema_9"] - enriched["ema_21"]) / close) * 100.0
    feats["ema21_vs_50"] = ((enriched["ema_21"] - enriched["ema_50"]) / close) * 100.0

    feats["rsi_14"] = enriched["rsi_14"]
    feats["rsi_delta_3"] = enriched["rsi_14"].diff(3)
    feats["stoch_k"] = enriched["stoch_k"]
    feats["stoch_d"] = enriched["stoch_d"]
    feats["macd_diff_pct"] = (enriched["macd_diff"] / close) * 100.0
    feats["adx_14"] = enriched["adx_14"]

    bb_span = (enriched["bb_upper"] - enriched["bb_lower"]).replace(0, np.nan)
    feats["bb_pos"] = (close - enriched["bb_lower"]) / bb_span
    feats["bb_width"] = enriched["bb_width"]
    feats["atr_pct"] = (enriched["atr_14"] / close) * 100.0
    feats["volume_ratio"] = enriched["volume_ratio"]

    obv = enriched["obv"].astype(float)
    obv_std = obv.rolling(window=20).std().replace(0, np.nan)
    feats["obv_slope_5"] = (obv - obv.shift(5)) / obv_std

    return feats[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)


def build_triple_barrier_labels(
    df: pd.DataFrame,
    horizon: int = 12,
    take_profit_pct: float = 2.0,
    stop_loss_pct: float = 1.5,
) -> pd.Series:
    """
    Triple-Barrier Labeling:
    y = 1 se nos próximos `horizon` candles o preço atingir +take_profit_pct antes do stop.
    y = 0 caso contrário (bateu stop ou expirou sem atingir o alvo).
    """
    closes = df["close"].astype(float).to_numpy()
    highs = df["high"].astype(float).to_numpy()
    lows = df["low"].astype(float).to_numpy()
    n = len(df)
    labels = np.full(n, np.nan, dtype=float)

    for i in range(n - horizon):
        entry = closes[i]
        if entry <= 0 or math.isnan(entry):
            continue
        upper = entry * (1.0 + take_profit_pct / 100.0)
        lower = entry * (1.0 - stop_loss_pct / 100.0)

        hit = 0.0
        for j in range(i + 1, i + 1 + horizon):
            if lows[j] <= lower:
                hit = 0.0
                break
            if highs[j] >= upper:
                hit = 1.0
                break
        labels[i] = hit

    return pd.Series(labels, index=df.index, name="target")


def simulate_ml_backtest(
    val_df: pd.DataFrame,
    probs: np.ndarray,
    buy_threshold: float,
    sell_threshold: float,
    initial_balance_brl: float,
    trade_amount_brl: float,
    stop_loss_pct: float,
    take_profit_pct: float | None,
    trailing_stop_pct: float | None,
    trailing_activation_pct: float | None = None,
    use_atr_stops: bool = False,
    atr_sl_mult: float = 2.0,
    atr_trailing_mult: float = 1.5,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
) -> dict[str, Any]:
    """Simula paper trading realista nos candles usando as probabilidades da IA + ATR opcional."""
    act_pct = (
        trailing_activation_pct
        if trailing_activation_pct is not None
        else max(1.0, (take_profit_pct or 3.0) * 0.45)
    )

    cash = float(initial_balance_brl)
    total_fees = 0.0
    position: PositionState | None = None
    pos_qty = 0.0
    pos_cost = 0.0
    pos_entry_fee = 0.0
    trades: list[dict[str, Any]] = []
    equity_vals: list[float] = []

    first_price = float(val_df.iloc[0]["close"])
    last_price = float(val_df.iloc[-1]["close"])

    for i in range(len(val_df)):
        row = val_df.iloc[i]
        prob = float(probs[i])
        close_p = float(row["close"])
        high_p = float(row["high"])
        low_p = float(row["low"])
        atr_raw = row.get("atr_14")
        atr_pct = (
            (float(atr_raw) / close_p) * 100.0
            if atr_raw is not None and not math.isnan(float(atr_raw)) and close_p > 0
            else None
        )
        eff_sl, eff_trailing = resolve_effective_risk_pcts(
            stop_loss_pct=stop_loss_pct,
            trailing_stop_pct=trailing_stop_pct,
            atr_pct=atr_pct,
            use_atr_stops=use_atr_stops,
            atr_sl_mult=atr_sl_mult,
            atr_trailing_mult=atr_trailing_mult,
        )
        risk = RiskConfig(
            stop_loss_pct=eff_sl,
            take_profit_pct=take_profit_pct,
            trailing_stop_pct=eff_trailing,
            trailing_activation_pct=act_pct,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )

        if position is not None:
            decision = evaluate_exit_rules(
                pos=position,
                current_price=close_p,
                risk=risk,
                candle_high=high_p,
                candle_low=low_p,
            )
            position.highest_price = decision.updated_highest_price
            position.trailing_active = decision.updated_trailing_active
            position.trailing_stop_price = decision.updated_trailing_stop_price

            exit_reason: str | None = None
            raw_exit = close_p
            if decision.should_exit and decision.exit_price is not None:
                exit_reason = decision.reason or "RISK_EXIT"
                raw_exit = decision.exit_price
            elif prob <= sell_threshold:
                exit_reason = f"ML_SELL (prob={prob * 100:.1f}%)"
                raw_exit = close_p

            if exit_reason is not None:
                exec_p = raw_exit * (1.0 - slippage_rate)
                gross = pos_qty * exec_p
                exit_fee = gross * fee_rate
                net = gross - exit_fee
                pnl = net - (pos_cost + pos_entry_fee)
                cash += net
                total_fees += exit_fee
                trades.append({"pnl_brl": round(pnl, 2), "reason": exit_reason})
                position = None
                pos_qty = 0.0
                pos_cost = 0.0
                pos_entry_fee = 0.0

        if position is None and prob >= buy_threshold and cash >= 10.0:
            spend = min(trade_amount_brl, cash)
            exec_p = close_p * (1.0 + slippage_rate)
            cost = spend / (1.0 + fee_rate)
            entry_fee = spend - cost
            pos_qty = cost / exec_p
            pos_cost = cost
            pos_entry_fee = entry_fee
            cash -= spend
            total_fees += entry_fee
            tp_price = (
                exec_p * (1.0 + take_profit_pct / 100.0)
                if take_profit_pct is not None and take_profit_pct > 0
                else None
            )
            position = PositionState(
                entry_price=exec_p,
                highest_price=exec_p,
                stop_loss_price=exec_p * (1.0 - eff_sl / 100.0),
                take_profit_price=tp_price,
            )

        equity = cash + (pos_qty * close_p if position is not None else 0.0)
        equity_vals.append(equity)

    final_eq = cash + (pos_qty * last_price * (1.0 - fee_rate) if position is not None else 0.0)
    total_ret = ((final_eq - initial_balance_brl) / initial_balance_brl) * 100.0
    bh_ret = ((last_price - first_price) / first_price) * 100.0 if first_price > 0 else 0.0
    wins = [t for t in trades if t["pnl_brl"] > 0]
    losses = [t for t in trades if t["pnl_brl"] <= 0]
    win_rate = (len(wins) / len(trades)) * 100.0 if trades else 0.0

    gross_profit = sum(t["pnl_brl"] for t in wins)
    gross_loss = abs(sum(t["pnl_brl"] for t in losses))
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    eq_arr = np.array(equity_vals, dtype=float)
    if len(eq_arr) > 0:
        run_max = np.maximum.accumulate(eq_arr)
        dds = (eq_arr - run_max) / np.where(run_max == 0, 1, run_max)
        max_dd = abs(float(dds.min()) * 100.0)
    else:
        max_dd = 0.0

    if len(eq_arr) > 2:
        rets = np.diff(eq_arr) / eq_arr[:-1]
        std = float(np.std(rets))
        sharpe = (float(np.mean(rets)) / std) * math.sqrt(len(rets)) if std > 1e-12 else 0.0
    else:
        sharpe = 0.0

    p_start = val_df.iloc[0]["timestamp"]
    p_end = val_df.iloc[-1]["timestamp"]

    return {
        "period_start": p_start.isoformat() if hasattr(p_start, "isoformat") else str(p_start),
        "period_end": p_end.isoformat() if hasattr(p_end, "isoformat") else str(p_end),
        "candles_analyzed": len(val_df),
        "final_equity_brl": round(final_eq, 2),
        "net_profit_brl": round(final_eq - initial_balance_brl, 2),
        "total_return_pct": round(total_ret, 2),
        "buy_and_hold_return_pct": round(bh_ret, 2),
        "total_trades": len(trades),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": profit_factor,
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "total_fees_brl": round(total_fees, 2),
    }


def train_ml_model(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    horizon: int = 12,
    take_profit_pct: float = 2.0,
    stop_loss_pct: float = 1.5,
    buy_threshold: float = 0.58,
    train_ratio: float = 0.70,
    initial_balance_brl: float = 10000.0,
    trade_amount_brl: float = 1000.0,
    save_model: bool = True,
) -> dict[str, Any]:
    """
    Degrau 2 — Treina classificador LightGBM (ou HistGradientBoosting) com:
    - Split temporal rigoroso (70% treino / embargo de `horizon` candles / 30% validação inédita)
    - Triple-Barrier Labeling
    - Avaliação Out-of-Sample (ROC-AUC, Precisão, Backtest financeiro real)
    - Persistência do modelo para operar ao vivo na estratégia `ml_lgbm`.
    """
    if len(df) < 300:
        raise ValueError(
            "Histórico insuficiente para treinar IA (mínimo 300 candles; ideal 1000+)."
        )

    enriched = compute_indicators(df)
    features = build_feature_matrix(enriched)
    labels = build_triple_barrier_labels(
        enriched,
        horizon=horizon,
        take_profit_pct=take_profit_pct,
        stop_loss_pct=stop_loss_pct,
    )

    valid_mask = features.notna().all(axis=1) & labels.notna()
    clean_idx = features.index[valid_mask]
    if len(clean_idx) < 200:
        raise ValueError(
            "Amostras válidas insuficientes após aquecimento dos indicadores (tente 800+ candles)."
        )

    X_all = features.loc[clean_idx]
    y_all = labels.loc[clean_idx].astype(int)
    df_all = enriched.loc[clean_idx].reset_index(drop=True)

    split = int(len(X_all) * train_ratio)
    # Embargo temporal entre treino e teste para evitar vazamento do horizonte futuro
    val_start = min(len(X_all) - 40, split + horizon)
    if split < 100 or (len(X_all) - val_start) < 40:
        raise ValueError("Dados insuficientes após embargo temporal. Aumente o número de candles.")

    X_train = X_all.iloc[:split]
    y_train = y_all.iloc[:split]
    X_val = X_all.iloc[val_start:]
    y_val = y_all.iloc[val_start:]
    df_val = df_all.iloc[val_start:].reset_index(drop=True)

    if y_train.nunique() < 2:
        raise ValueError(
            "O período de treino teve apenas uma classe (sem alternância entre alvos e stops). "
            "Ajuste o Take Profit / Stop Loss ou aumente a janela."
        )

    if HAS_LIGHTGBM and LGBMClassifier is not None:
        model_engine = "LightGBM"
        model: Any = LGBMClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    else:
        model_engine = "HistGradientBoosting"
        model = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=20,
            random_state=42,
        )
        model.fit(X_train, y_train)
        raw_imp = np.ones(len(FEATURE_COLUMNS), dtype=float)

    val_probs = model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= buy_threshold).astype(int)

    acc = float(accuracy_score(y_val, val_preds))
    prec = (
        float(precision_score(y_val, val_preds, zero_division=0))
        if int(val_preds.sum()) > 0
        else 0.0
    )
    auc = float(roc_auc_score(y_val, val_probs)) if y_val.nunique() > 1 else 0.5

    imp_sum = float(raw_imp.sum()) or 1.0
    feature_importance = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS_PT.get(col, col),
                "importance_pct": round((float(val) / imp_sum) * 100.0, 2),
            }
            for col, val in zip(FEATURE_COLUMNS, raw_imp, strict=False)
        ],
        key=lambda x: x["importance_pct"],
        reverse=True,
    )[:8]

    sell_threshold = max(0.25, round(buy_threshold - 0.18, 2))
    oos_bt = simulate_ml_backtest(
        val_df=df_val,
        probs=val_probs,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        initial_balance_brl=initial_balance_brl,
        trade_amount_brl=trade_amount_brl,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        trailing_stop_pct=round(stop_loss_pct * 0.9, 2),
    )

    trained_at = datetime.now(UTC).isoformat()
    positive_rate_train = round(float(y_train.mean()) * 100.0, 2)
    positive_rate_val = round(float(y_val.mean()) * 100.0, 2)

    metadata: dict[str, Any] = {
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "engine": model_engine,
        "trained_at": trained_at,
        "candles_total": len(df),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "horizon": horizon,
        "take_profit_pct": take_profit_pct,
        "stop_loss_pct": stop_loss_pct,
        "buy_threshold": buy_threshold,
        "sell_threshold": sell_threshold,
        "positive_rate_train_pct": positive_rate_train,
        "positive_rate_val_pct": positive_rate_val,
        "metrics": {
            "roc_auc": round(auc, 4),
            "accuracy_pct": round(acc * 100.0, 2),
            "buy_precision_pct": round(prec * 100.0, 2),
            "buy_signals_val": int(val_preds.sum()),
        },
        "out_of_sample_backtest": oos_bt,
        "top_features": feature_importance,
    }

    if save_model:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        artifact_path = _model_filename(symbol, timeframe)
        joblib.dump(
            {
                "model": model,
                "feature_columns": FEATURE_COLUMNS,
                "metadata": metadata,
            },
            artifact_path,
        )
        metadata["model_path"] = str(artifact_path.name)

    return metadata


def load_trained_model(
    symbol: str | None = None,
    timeframe: str | None = None,
) -> dict[str, Any] | None:
    """Carrega o modelo exato para (symbol, timeframe) ou o mais recente disponível."""
    if not MODELS_DIR.exists():
        return None

    if symbol and timeframe:
        exact = _model_filename(symbol, timeframe)
        if exact.exists():
            return joblib.load(exact)

    # Fallback: último modelo treinado para o mesmo par ou mais recente
    candidates = sorted(
        MODELS_DIR.glob("ml_*.joblib"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if symbol:
        safe_sym = symbol.upper().replace("/", "_").replace(" ", "")
        for p in candidates:
            if f"ml_{safe_sym}_" in p.name:
                return joblib.load(p)
    return joblib.load(candidates[0]) if candidates else None


def list_trained_models() -> list[dict[str, Any]]:
    """Lista metadados de todos os modelos de IA salvos em disco."""
    if not MODELS_DIR.exists():
        return []

    out: list[dict[str, Any]] = []
    files = sorted(MODELS_DIR.glob("ml_*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
    for f in files:
        try:
            bundle = joblib.load(f)
            meta = bundle.get("metadata")
            if isinstance(meta, dict):
                out.append({**meta, "model_path": f.name})
        except Exception:
            continue
    return out


def delete_trained_model(model_file: str) -> bool:
    """Remove com segurança um arquivo de modelo salvo em MODELS_DIR."""
    safe_name = Path(model_file).name
    if not safe_name.startswith("ml_") or not safe_name.endswith(".joblib"):
        raise ValueError("Nome de modelo inválido.")
    target = MODELS_DIR / safe_name
    if not target.exists():
        return False
    target.unlink()
    return True


def update_model_thresholds(
    symbol: str,
    timeframe: str,
    buy_threshold: float,
    sell_threshold: float,
) -> bool:
    """Atualiza os limiares de compra/venda no arquivo .joblib do modelo otimizado pelo Optuna."""
    target = _model_filename(symbol, timeframe)
    if not target.exists():
        return False
    bundle = joblib.load(target)
    meta = bundle.get("metadata")
    if not isinstance(meta, dict):
        return False
    meta["buy_threshold"] = round(float(buy_threshold), 3)
    meta["sell_threshold"] = round(float(sell_threshold), 3)
    bundle["metadata"] = meta
    joblib.dump(bundle, target)
    return True
