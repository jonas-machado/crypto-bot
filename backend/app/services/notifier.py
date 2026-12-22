import httpx

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


async def notify_cripta(
    title: str,
    message: str,
    href: str = "/bot",
    notif_type: str = "BOT",
) -> bool:
    """Envia alerta silencioso (fire-and-forget) para o Sininho da Cripta na rede interna Docker."""
    settings = get_settings()
    if not settings.cripta_notify_url or not settings.cryptobot_internal_secret:
        return False

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.post(
                settings.cripta_notify_url,
                headers={
                    "x-internal-secret": settings.cryptobot_internal_secret,
                    "Content-Type": "application/json",
                },
                json={
                    "type": notif_type,
                    "title": title[:120],
                    "message": message[:300],
                    "href": href,
                },
            )
            if 200 <= resp.status_code < 300:
                return True
            logger.warning(
                "cripta_notify_rejected",
                status_code=resp.status_code,
                body=resp.text[:160],
            )
            return False
    except Exception as exc:
        logger.warning("cripta_notify_failed", error=str(exc))
        return False
