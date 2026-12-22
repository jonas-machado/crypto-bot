from functools import lru_cache
from pathlib import Path

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações tipadas da aplicação carregadas do .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Aplicação
    app_env: str = Field(default="development")
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")
    log_dir: Path = Field(default=Path("logs"))
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000"
    )

    # Banco de dados (PostgreSQL / TimescaleDB)
    postgres_user: str = Field(default="cryptobot")
    postgres_password: str = Field(default="cryptobot_dev")
    postgres_db: str = Field(default="cryptobot")
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    database_url: str | None = Field(default=None)

    # Padrões do Bot (Paper Trading - Binance USDT / BRL)
    default_symbol: str = Field(default="SOL/USDT")
    supported_symbols: str = Field(
        default="SOL/USDT,BTC/USDT,ETH/USDT,SOL/BRL,BTC/BRL,ETH/BRL"
    )
    default_timeframe: str = Field(default="5m")
    default_strategy: str = Field(default="ema_rsi")
    initial_balance_brl: float = Field(default=10000.0, gt=0)
    trade_amount_brl: float = Field(default=1000.0, gt=0)
    stop_loss_pct: float = Field(default=3.0, gt=0)
    take_profit_pct: float | None = Field(default=6.0)
    trailing_stop_pct: float | None = Field(default=2.5)
    trailing_activation_pct: float = Field(default=2.0, ge=0)
    fee_rate: float = Field(default=0.001, ge=0)
    slippage_rate: float = Field(default=0.0005, ge=0)
    poll_interval_seconds: int = Field(default=15, ge=5)

    # Binance API (opcional - não usada no modo simulado)
    binance_api_key: str = Field(default="")
    binance_api_secret: str = Field(default="")

    # Integração interna de alertas com o Sininho da Cripta
    cripta_notify_url: str = Field(default="")
    cryptobot_internal_secret: str = Field(default="")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def symbol_list(self) -> list[str]:
        return [sym.strip().upper() for sym in self.supported_symbols.split(",") if sym.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
