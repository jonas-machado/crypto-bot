import asyncio
from datetime import UTC, datetime

import httpx
import pandas as pd
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.models import Candle

logger = get_logger(__name__)

VALID_TIMEFRAMES = {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"}

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "12h": 43200,
    "1d": 86400,
}

# Mirrors oficiais de dados públicos da Binance (alta disponibilidade + fallback automático)
BINANCE_BASE_URLS = (
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api3.binance.com",
)


class BinanceMarketService:
    """Conector assíncrono resiliente de dados públicos da Binance com failover entre mirrors."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=6.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            headers={"User-Agent": "CriptaBot/1.0"},
        )

    @staticmethod
    def _to_binance_symbol(symbol: str) -> str:
        return symbol.replace("/", "").upper()

    async def _request_json(self, path: str, params: dict[str, object]) -> object:
        """Executa GET público com retry exponencial e failover entre os mirrors da Binance."""
        last_exc: Exception | None = None
        for attempt in range(len(BINANCE_BASE_URLS)):
            base = BINANCE_BASE_URLS[attempt]
            url = f"{base}{path}"
            try:
                resp = await self._client.get(url, params=params)
                if resp.status_code == 200:
                    return resp.json()
                last_exc = RuntimeError(f"HTTP {resp.status_code} em {url}: {resp.text[:160]}")
            except Exception as exc:
                last_exc = exc

            logger.warning(
                "binance_mirror_retry",
                mirror=base,
                path=path,
                attempt=attempt + 1,
                error=str(last_exc),
            )
            await asyncio.sleep(0.4 * (attempt + 1))

        raise RuntimeError(f"Falha ao consultar Binance após failover: {last_exc}")

    async def _fetch_klines_batch(
        self, symbol: str, timeframe: str, limit: int, since_ms: int | None = None
    ) -> list[list[float]]:
        params: dict[str, object] = {
            "symbol": self._to_binance_symbol(symbol),
            "interval": timeframe,
            "limit": min(limit, 1000),
        }
        if since_ms is not None:
            params["startTime"] = since_ms

        data = await self._request_json("/api/v3/klines", params)
        if not isinstance(data, list):
            raise RuntimeError("Resposta inesperada de klines da Binance.")

        return [
            [
                int(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            ]
            for row in data
        ]

    async def fetch_ohlcv_df(
        self, symbol: str, timeframe: str = "5m", limit: int = 250
    ) -> pd.DataFrame:
        """Busca candles OHLCV recentes da Binance e retorna DataFrame ordenado em UTC."""
        if timeframe not in VALID_TIMEFRAMES:
            raise ValueError(f"Timeframe inválido: {timeframe}")

        raw = await self._fetch_klines_batch(symbol, timeframe, min(limit, 1000))
        return self._raw_to_df(raw)

    async def fetch_historical_ohlcv_df(
        self, symbol: str, timeframe: str = "15m", total_candles: int = 1000
    ) -> pd.DataFrame:
        """Busca histórico paginado da Binance para backtests (até 3000 candles)."""
        if timeframe not in VALID_TIMEFRAMES:
            raise ValueError(f"Timeframe inválido: {timeframe}")

        total_candles = max(60, min(total_candles, 3000))
        if total_candles <= 1000:
            return await self.fetch_ohlcv_df(symbol, timeframe, total_candles)

        tf_ms = TIMEFRAME_SECONDS[timeframe] * 1000
        now_ms = int(datetime.now(UTC).timestamp() * 1000)
        since_ms = now_ms - (total_candles * tf_ms)

        collected: list[list[float]] = []
        cursor = since_ms
        while len(collected) < total_candles:
            batch_limit = min(1000, total_candles - len(collected))
            batch = await self._fetch_klines_batch(symbol, timeframe, batch_limit, cursor)
            if not batch:
                break
            collected.extend(batch)
            last_ts = int(batch[-1][0])
            if last_ts <= cursor or len(batch) < batch_limit:
                break
            cursor = last_ts + tf_ms

        return self._raw_to_df(collected[-total_candles:])

    async def fetch_last_price(self, symbol: str) -> float:
        data = await self._request_json(
            "/api/v3/ticker/price",
            {"symbol": self._to_binance_symbol(symbol)},
        )
        if not isinstance(data, dict) or "price" not in data:
            raise RuntimeError("Resposta inesperada de ticker da Binance.")
        return float(data["price"])

    @staticmethod
    def _raw_to_df(raw: list[list[float]]) -> pd.DataFrame:
        if not raw:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df = (
            df.drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        return df

    @staticmethod
    async def persist_candles(
        session: AsyncSession, symbol: str, timeframe: str, df: pd.DataFrame
    ) -> int:
        """Persiste/atualiza candles na hypertable do TimescaleDB (upsert em lote)."""
        if df.empty:
            return 0

        records = [
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": row["timestamp"].to_pydatetime(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
            for _, row in df.iterrows()
        ]

        stmt = insert(Candle).values(records)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol", "timeframe", "timestamp"],
            set_={
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
            },
        )
        await session.execute(stmt)
        await session.commit()
        return len(records)
