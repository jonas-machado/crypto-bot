from pydantic import BaseModel, Field


class BotConfigUpdate(BaseModel):
    symbol: str | None = Field(default=None, examples=["SOL/BRL"])
    timeframe: str | None = Field(default=None, examples=["5m"])
    strategy: str | None = Field(default=None, examples=["ema_rsi"])
    trade_amount_brl: float | None = Field(default=None, gt=10.0)
    stop_loss_pct: float | None = Field(default=None, gt=0.1, le=50.0)
    take_profit_pct: float | None = Field(default=None, ge=0.0, le=200.0)
    trailing_stop_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    trailing_activation_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    use_atr_stops: bool | None = Field(default=None)
    atr_sl_mult: float | None = Field(default=None, ge=0.5, le=8.0)
    atr_trailing_mult: float | None = Field(default=None, ge=0.0, le=8.0)
    ml_buy_threshold: float | None = Field(default=None, ge=0.45, le=0.85)
    ml_sell_threshold: float | None = Field(default=None, ge=0.15, le=0.60)
    poll_interval_seconds: int | None = Field(default=None, ge=5, le=3600)


class WalletResetRequest(BaseModel):
    initial_balance_brl: float | None = Field(default=10000.0, gt=50.0)


class BacktestRequest(BaseModel):
    symbol: str = Field(default="SOL/BRL")
    timeframe: str = Field(default="15m")
    strategy: str = Field(default="ema_rsi")
    candles: int = Field(default=600, ge=80, le=3000)
    initial_balance_brl: float = Field(default=10000.0, gt=100.0)
    trade_amount_brl: float = Field(default=1000.0, gt=10.0)
    stop_loss_pct: float = Field(default=3.0, gt=0.1, le=50.0)
    take_profit_pct: float | None = Field(default=6.0, ge=0.0, le=200.0)
    trailing_stop_pct: float | None = Field(default=2.5, ge=0.0, le=50.0)
    trailing_activation_pct: float = Field(default=2.0, ge=0.0, le=100.0)
    use_atr_stops: bool = Field(default=False)
    atr_sl_mult: float = Field(default=2.0, ge=0.5, le=8.0)
    atr_trailing_mult: float = Field(default=1.5, ge=0.0, le=8.0)
    fee_rate: float = Field(default=0.001, ge=0.0, le=0.05)
    slippage_rate: float = Field(default=0.0005, ge=0.0, le=0.05)


class OptimizeRequest(BaseModel):
    symbol: str = Field(default="SOL/USDT")
    timeframe: str = Field(default="15m")
    strategy: str = Field(default="ema_rsi")
    candles: int = Field(default=1000, ge=240, le=3000)
    n_trials: int = Field(default=30, ge=10, le=80)
    initial_balance_brl: float = Field(default=10000.0, gt=100.0)
    trade_amount_brl: float = Field(default=1000.0, gt=10.0)
    fee_rate: float = Field(default=0.001, ge=0.0, le=0.05)
    slippage_rate: float = Field(default=0.0005, ge=0.0, le=0.05)


class TrainMlRequest(BaseModel):
    symbol: str = Field(default="SOL/USDT")
    timeframe: str = Field(default="15m")
    candles: int = Field(default=1200, ge=300, le=3000)
    horizon: int = Field(default=12, ge=3, le=60)
    take_profit_pct: float = Field(default=2.0, gt=0.2, le=30.0)
    stop_loss_pct: float = Field(default=1.5, gt=0.2, le=30.0)
    buy_threshold: float = Field(default=0.58, ge=0.45, le=0.85)
    initial_balance_brl: float = Field(default=10000.0, gt=100.0)
    trade_amount_brl: float = Field(default=1000.0, gt=10.0)
