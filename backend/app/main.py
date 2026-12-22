from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.services.bot_runner import BotRunner
from app.services.exchange import BinanceMarketService

setup_logging()
logger = get_logger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    market = BinanceMarketService()
    runner = BotRunner(market=market)
    app.state.market = market
    app.state.bot_runner = runner

    logger.info("application_startup")
    try:
        await runner.resume_if_configured()
    except Exception as exc:
        logger.warning("startup_db_resume_skipped", error=str(exc))

    yield

    logger.info("application_shutdown")
    if runner.is_loop_active:
        await runner.stop()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="CryptoBot BRL — Paper Trading & Backtest API",
        version="0.1.0",
        description=(
            "API REST profissional para monitoramento, paper trading e backtesting de criptomoedas "
            "na Binance (BRL), pronta para consumo pelo painel leve e futuro frontend em Next.js."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
