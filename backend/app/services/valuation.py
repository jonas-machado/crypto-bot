import asyncio
import html
import math
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import pandas as pd
import yfinance as yf

from app.core.logging import get_logger

logger = get_logger(__name__)

_CACHE_TTL_SECONDS = 1800  # 30 minutos
_valuation_cache: dict[str, tuple[float, dict[str, Any]]] = {}

_TESOURO_CACHE_TTL = 3600  # 1 hora
_tesouro_cache: tuple[float, list[dict[str, Any]]] | None = None
TESOURO_CSV_URL = (
    "https://www.tesourotransparente.gov.br/ckan/dataset/"
    "df56aa42-484a-4a59-8184-7676580c81e3/resource/"
    "796d2059-14e9-44e3-80c9-2d9e30b405c1/download/precotaxatesourodireto.csv"
)

_FII_CACHE_TTL = 3600  # 1 hora
_fii_table_cache: tuple[float, dict[str, dict[str, Any]]] | None = None
FUNDAMENTUS_FII_URL = "https://www.fundamentus.com.br/fii_resultado.php"

B3_TICKER_RE = re.compile(r"^[A-Z]{4}\d{1,2}[A-Z]?$")

# Universo líquido curado da B3 (blue-chips, pagadoras de dividendos, utilities, bancos e carteira)
B3_SCREEN_UNIVERSE: tuple[str, ...] = (
    "BBSE3",
    "CXSE3",
    "CPFE3",
    "SAPR11",
    "PETR4",
    "WEGE3",
    "TIMS3",
    "VALE3",
    "VULC3",
    "CMIG4",
    "ITSA4",
    "ITUB4",
    "POMO4",
    "BBAS3",
    "TAEE11",
    "EGIE3",
    "ISAE4",
    "CSMG3",
    "SBSP3",
    "KLBN11",
    "GGBR4",
    "GOAU4",
    "PRIO3",
    "VBBR3",
    "PSSA3",
    "B3SA3",
    "ABEV3",
    "UNIP6",
    "LEVE3",
    "RANI3",
    "CURY3",
    "DIRR3",
    "ODPV3",
    "FLRY3",
    "SANB11",
    "BBDC4",
)


def _normalize_yf_symbol(raw_ticker: str) -> tuple[str, str, str]:
    """Retorna (display_ticker, yfinance_symbol, market)."""
    cleaned = raw_ticker.strip().upper()
    if cleaned.endswith(".SA"):
        return cleaned[:-3], cleaned, "B3"
    if B3_TICKER_RE.match(cleaned):
        return cleaned, f"{cleaned}.SA", "B3"
    return cleaned, cleaned, "US"


def _num(val: Any, decimals: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, decimals)


def _pct(val: Any, already_percent: bool = False) -> float | None:
    n = _num(val, 6)
    if n is None:
        return None
    if already_percent:
        return round(n, 2)
    return round(n * 100.0, 2)


def _compute_dcf_per_share(
    fcf_per_share: float | None,
    growth_pct: float = 6.0,
    discount_pct: float = 12.0,
    terminal_growth_pct: float = 3.0,
    years: int = 5,
) -> float | None:
    if fcf_per_share is None or fcf_per_share <= 0:
        return None
    r = discount_pct / 100.0
    g = growth_pct / 100.0
    tg = min(terminal_growth_pct / 100.0, r - 0.015)
    if r <= tg or r <= 0:
        return None

    pv = 0.0
    cf = fcf_per_share
    for yr in range(1, years + 1):
        cf *= 1.0 + g
        pv += cf / ((1.0 + r) ** yr)

    terminal_val = (cf * (1.0 + tg)) / (r - tg)
    pv += terminal_val / ((1.0 + r) ** years)
    return round(pv, 2)


def _margin_of_safety(fair_price: float | None, current_price: float | None) -> float | None:
    if fair_price is None or current_price is None or fair_price <= 0 or current_price <= 0:
        return None
    return round(((fair_price - current_price) / current_price) * 100.0, 2)


def _compute_earnings_cagr(tkr: yf.Ticker, info: dict[str, Any]) -> float | None:
    """Calcula o CAGR real de Lucro Líquido via DRE anual do Yahoo Finance."""
    try:
        stmt = tkr.income_stmt
        if stmt is not None and not stmt.empty:
            row_key = None
            for cand in (
                "Net Income",
                "Net Income Common Stockholders",
                "Net Income Continuous Operations",
            ):
                if cand in stmt.index:
                    row_key = cand
                    break
            if row_key is not None:
                series = stmt.loc[row_key].dropna()
                # Ordena cronologicamente (do ano mais antigo para o mais recente)
                series = series.sort_index()
                vals = [float(v) for v in series.values if not math.isnan(float(v))]
                if len(vals) >= 2:
                    oldest = vals[0]
                    newest = vals[-1]
                    years = len(vals) - 1
                    if oldest > 0 and newest > 0:
                        cagr = ((newest / oldest) ** (1.0 / years) - 1.0) * 100.0
                        return round(cagr, 2)
                    if oldest <= 0 < newest:
                        return 100.0
                    if newest <= 0:
                        return -100.0
    except Exception:
        pass

    eg = _pct(info.get("earningsGrowth"))
    return eg


def _detect_sector_flags(sector: str, industry: str) -> tuple[bool, bool]:
    s = (sector or "").lower()
    ind = (industry or "").lower()
    is_financial = (
        "financial" in s
        or "bank" in ind
        or "insurance" in ind
        or "credit" in ind
        or "capital markets" in ind
    )
    is_utility = "utilities" in s or "energy" in s or "electric" in ind or "water" in ind
    return is_financial, is_utility


def _evaluate_mgd(
    m: dict[str, Any], is_financial: bool, is_utility: bool
) -> dict[str, Any]:
    """Avalia os 6 filtros quantitativos do Método MGD (com exceções setoriais)."""
    debt_limit = 5.0 if is_utility else 3.0

    dy_ok = m["dy_pct"] is not None and m["dy_pct"] > 6.0
    pe_ok = m["pe"] is not None and 3.0 <= m["pe"] <= 15.0
    roe_ok = m["roe_pct"] is not None and m["roe_pct"] >= 12.0
    margin_ok = m["profit_margin_pct"] is not None and m["profit_margin_pct"] >= 10.0

    if is_financial:
        # Bancos e seguradoras não usam Dívida Líquida / EBITDA
        debt_ok = True
        debt_val = "Exceção Setor"
    else:
        debt_ok = m["net_debt_ebitda"] is not None and m["net_debt_ebitda"] < debt_limit
        debt_val = f"{m['net_debt_ebitda']}x" if m["net_debt_ebitda"] is not None else "N/D"

    cagr_val = m.get("earnings_cagr_5y_pct")
    cagr_ok = cagr_val is not None and cagr_val > 0.0

    criteria = [
        {
            "key": "dy",
            "label": "DY > 6%",
            "passed": dy_ok,
            "value": f"{m['dy_pct']}%" if m["dy_pct"] is not None else "N/D",
        },
        {
            "key": "pe",
            "label": "P/L entre 3 e 15",
            "passed": pe_ok,
            "value": f"{m['pe']}x" if m["pe"] is not None else "N/D",
        },
        {
            "key": "roe",
            "label": "ROE >= 12%",
            "passed": roe_ok,
            "value": f"{m['roe_pct']}%" if m["roe_pct"] is not None else "N/D",
        },
        {
            "key": "margin",
            "label": "Margem Líq. >= 10%",
            "passed": margin_ok,
            "value": (
                f"{m['profit_margin_pct']}%" if m["profit_margin_pct"] is not None else "N/D"
            ),
        },
        {
            "key": "debt",
            "label": f"Dív. Líq./EBITDA < {int(debt_limit)}x",
            "passed": debt_ok,
            "value": debt_val,
        },
        {
            "key": "cagr",
            "label": "CAGR Lucros > 0%",
            "passed": cagr_ok,
            "value": f"{cagr_val}%" if cagr_val is not None else "N/D",
        },
    ]

    passed_count = sum(1 for c in criteria if c["passed"])
    if passed_count == 6:
        grade = "OURO"
    elif passed_count >= 4:
        grade = "BOA"
    else:
        grade = "EVITAR"

    return {
        "passed_count": passed_count,
        "total": 6,
        "grade": grade,
        "is_financial_exception": is_financial,
        "debt_limit_used": debt_limit,
        "criteria": criteria,
    }


def _fetch_valuation_sync(
    raw_ticker: str,
    desired_dy_pct: float = 6.0,
    dcf_growth_pct: float = 6.0,
    dcf_discount_pct: float = 12.0,
) -> dict[str, Any]:
    display_ticker, yf_symbol, market = _normalize_yf_symbol(raw_ticker)
    cache_key = f"{yf_symbol}"

    now = time.time()
    cached = _valuation_cache.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
        base = cached[1]
    else:
        tkr = yf.Ticker(yf_symbol)
        info = tkr.info or {}

        price = _num(
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("previousClose"),
            2,
        )
        if price is None:
            hist = tkr.history(period="5d")
            if not hist.empty:
                price = _num(hist["Close"].iloc[-1], 2)

        if price is None:
            raise ValueError(
                f"Ativo '{display_ticker}' não encontrado no Yahoo Finance ({yf_symbol})."
            )

        # Dividendos históricos dos últimos 5 anos
        annual_dividends: list[dict[str, Any]] = []
        dps_12m: float | None = None
        dps_5y_avg: float | None = None

        try:
            divs = tkr.dividends
            if divs is not None and not divs.empty:
                current_year = datetime.now(UTC).year
                by_year = divs.groupby(divs.index.year).sum()
                recent_years = [y for y in sorted(by_year.index) if y >= current_year - 5]
                for yr in recent_years:
                    annual_dividends.append(
                        {"year": int(yr), "amount": round(float(by_year.loc[yr]), 4)}
                    )

                latest_ts = divs.index.max()
                one_year_ago = latest_ts - pd.Timedelta(days=365)
                last_12m = divs[divs.index >= one_year_ago]
                if not last_12m.empty:
                    dps_12m = round(float(last_12m.sum()), 4)

                complete_years = [
                    d["amount"] for d in annual_dividends if d["year"] < current_year
                ]
                sample = (
                    complete_years[-5:]
                    if complete_years
                    else [d["amount"] for d in annual_dividends]
                )
                if sample:
                    dps_5y_avg = round(sum(sample) / len(sample), 4)
        except Exception as exc:
            logger.warning("valuation_dividends_fetch_failed", ticker=yf_symbol, error=str(exc))

        if dps_12m is None and info.get("dividendRate"):
            dps_12m = _num(info.get("dividendRate"), 4)

        dy_pct: float | None = None
        if dps_12m is not None and price > 0:
            dy_pct = round((dps_12m / price) * 100.0, 2)
        elif info.get("dividendYield") is not None:
            raw_dy = float(info["dividendYield"])
            dy_pct = round(raw_dy if raw_dy > 1.0 else raw_dy * 100.0, 2)

        eps = _num(info.get("trailingEps"), 4)
        bvps = _num(info.get("bookValue"), 4)
        pe = _num(info.get("trailingPE"), 2)
        if pe is None and eps and eps > 0:
            pe = round(price / eps, 2)
        pb = _num(info.get("priceToBook"), 2)
        if pb is None and bvps and bvps > 0:
            pb = round(price / bvps, 2)

        roe = _pct(info.get("returnOnEquity"))
        roa = _pct(info.get("returnOnAssets"))
        profit_margin = _pct(info.get("profitMargins"))
        ebitda_margin = _pct(info.get("ebitdaMargins"))
        payout = _pct(info.get("payoutRatio"))
        ev_ebitda = _num(info.get("enterpriseToEbitda"), 2)

        total_debt = _num(info.get("totalDebt"), 2)
        total_cash = _num(info.get("totalCash"), 2)
        ebitda = _num(info.get("ebitda"), 2)
        net_debt_ebitda: float | None = None
        if total_debt is not None and total_cash is not None and ebitda and ebitda > 0:
            net_debt_ebitda = round((total_debt - total_cash) / ebitda, 2)

        fcf = _num(info.get("freeCashflow"), 2)
        shares = _num(info.get("sharesOutstanding"), 2)
        fcf_per_share = (
            round(fcf / shares, 4) if fcf is not None and shares and shares > 0 else None
        )

        # Earnings Yield (%) para Fórmula Mágica (prefere EBIT/EV ~ 1/EV_EBITDA, fallback 1/PE)
        earnings_yield_pct: float | None = None
        if ev_ebitda is not None and ev_ebitda > 0:
            earnings_yield_pct = round((1.0 / ev_ebitda) * 100.0, 2)
        elif pe is not None and pe > 0:
            earnings_yield_pct = round((1.0 / pe) * 100.0, 2)

        earnings_cagr_5y = _compute_earnings_cagr(tkr, info)

        sector_fallback = "FII / Fundo" if display_ticker.endswith("11") else "N/D"
        fii_info = _get_fii_info_sync(display_ticker) if market == "B3" else None
        is_fii = fii_info is not None

        if fii_info:
            # Para FIIs da B3, o VP/Cota e P/VP oficiais (CVM via Fundamentus) são muito mais
            # completos e confiáveis que o Yahoo Finance (que frequentemente devolve bookValue=None).
            if fii_info.get("vp_cota") and fii_info["vp_cota"] > 0:
                bvps = fii_info["vp_cota"]
                pb = round(price / bvps, 2) if price > 0 else fii_info.get("p_vp")
            elif fii_info.get("p_vp") and fii_info["p_vp"] > 0:
                pb = fii_info["p_vp"]
                if price > 0:
                    bvps = round(price / pb, 2)

            if dy_pct is None and fii_info.get("dy_pct") is not None:
                dy_pct = fii_info["dy_pct"]
            if dps_12m is None and dy_pct is not None and price > 0:
                dps_12m = round(price * (dy_pct / 100.0), 4)

            # Atualiza o objeto fii com P/VP ao vivo baseado na cotação atual
            fii_payload = {
                **fii_info,
                "p_vp": pb,
                "vp_cota": bvps,
                "vp_upside_pct": _margin_of_safety(bvps, price),
            }
            sector_val = fii_info.get("segment") or "FII / Fundo"
            industry_val = "Fundo Imobiliário (FII)"
        else:
            fii_payload = None
            sector_val = info.get("sector") or sector_fallback
            industry_val = info.get("industry") or "N/D"

        is_financial, is_utility = (
            (False, False) if is_fii else _detect_sector_flags(sector_val, industry_val)
        )

        base = {
            "ticker": display_ticker,
            "yf_symbol": yf_symbol,
            "market": market,
            "is_fii": is_fii,
            "fii": fii_payload,
            "name": info.get("longName") or info.get("shortName") or display_ticker,
            "sector": sector_val,
            "industry": industry_val,
            "is_financial_sector": is_financial,
            "is_utility_sector": is_utility,
            "currency": info.get("currency") or ("BRL" if market == "B3" else "USD"),
            "price": price,
            "market_cap": _num(info.get("marketCap"), 0)
            or (fii_info.get("market_cap") if fii_info else None),
            "week_52_low": _num(info.get("fiftyTwoWeekLow"), 2),
            "week_52_high": _num(info.get("fiftyTwoWeekHigh"), 2),
            "beta": _num(info.get("beta"), 2),
            "multiples": {
                "pe": pe,
                "forward_pe": _num(info.get("forwardPE"), 2),
                "pb": pb,
                "ev_ebitda": ev_ebitda,
                "earnings_yield_pct": earnings_yield_pct,
                "dy_pct": dy_pct,
                "eps": eps,
                "bvps": bvps,
                "roe_pct": roe,
                "roa_pct": roa,
                "profit_margin_pct": profit_margin,
                "ebitda_margin_pct": ebitda_margin,
                "net_debt_ebitda": net_debt_ebitda,
                "payout_pct": payout,
                "fcf": fcf,
                "fcf_per_share": fcf_per_share,
                "dps_12m": dps_12m,
                "dps_5y_avg": dps_5y_avg,
                "earnings_cagr_5y_pct": earnings_cagr_5y,
            },
            "annual_dividends": annual_dividends,
            "fetched_at": datetime.now(UTC).isoformat(),
        }
        _valuation_cache[cache_key] = (now, base)

    m = base["multiples"]
    price = base["price"]
    is_fii = bool(base.get("is_fii"))
    fii_data = base.get("fii") or {}

    bazin_dps = (m["dps_12m"] or m["dps_5y_avg"]) if is_fii else (m["dps_5y_avg"] or m["dps_12m"])
    bazin_price = (
        round(bazin_dps / (desired_dy_pct / 100.0), 2)
        if bazin_dps and bazin_dps > 0 and desired_dy_pct > 0
        else None
    )

    graham_price = (
        None
        if is_fii
        else (
            round(math.sqrt(22.5 * m["eps"] * m["bvps"]), 2)
            if m["eps"] and m["eps"] > 0 and m["bvps"] and m["bvps"] > 0
            else None
        )
    )

    dcf_price = (
        None
        if is_fii
        else _compute_dcf_per_share(
            m["fcf_per_share"],
            growth_pct=dcf_growth_pct,
            discount_pct=dcf_discount_pct,
        )
    )

    if is_fii:
        liq = fii_data.get("daily_liquidity")
        mcap = fii_data.get("market_cap") or base.get("market_cap")
        vac = fii_data.get("vacancy_pct")
        props = fii_data.get("properties_count")
        ffo = fii_data.get("ffo_yield_pct")
        is_paper_fii = props == 0

        def _fmt_brl_compact(v: float | None) -> str:
            if v is None:
                return "N/D"
            if v >= 1e9:
                return f"R$ {v / 1e9:.2f} Bi"
            if v >= 1e6:
                return f"R$ {v / 1e6:.1f} Mi"
            if v >= 1e3:
                return f"R$ {v / 1e3:.0f} mil"
            return f"R$ {v:.0f}"

        checklist = [
            {
                "key": "pvp",
                "label": "P/VP Atrativo (0.70x a 1.05x)",
                "value": f"{m['pb']:.2f}x" if m["pb"] is not None else "N/D",
                "passed": bool(m["pb"] is not None and 0.70 <= m["pb"] <= 1.05),
                "available": m["pb"] is not None,
            },
            {
                "key": "dy",
                "label": "Dividend Yield (>= 8% isento IR)",
                "value": f"{m['dy_pct']}%" if m["dy_pct"] is not None else "N/D",
                "passed": bool(m["dy_pct"] is not None and m["dy_pct"] >= 8.0),
                "available": m["dy_pct"] is not None,
            },
            {
                "key": "liquidity",
                "label": "Liquidez Diária (>= R$ 1 Mi)",
                "value": _fmt_brl_compact(liq),
                "passed": bool(liq is not None and liq >= 1_000_000),
                "available": liq is not None,
            },
            {
                "key": "vacancy",
                "label": "Vacância Média (<= 10%)",
                "value": (
                    "Papel / CRI"
                    if is_paper_fii
                    else (f"{vac}%" if vac is not None else "N/D")
                ),
                "passed": bool(is_paper_fii or (vac is not None and vac <= 10.0)),
                "available": is_paper_fii or vac is not None,
            },
            {
                "key": "mcap",
                "label": "Valor de Mercado (>= R$ 500 Mi)",
                "value": _fmt_brl_compact(mcap),
                "passed": bool(mcap is not None and mcap >= 500_000_000),
                "available": mcap is not None,
            },
            {
                "key": "ffo",
                "label": "FFO Yield (>= 7%)",
                "value": f"{ffo}%" if ffo is not None else "N/D",
                "passed": bool(ffo is not None and ffo >= 7.0),
                "available": ffo is not None,
            },
        ]
        evaluated = [c for c in checklist if c["available"]]
        passed_count = sum(1 for c in evaluated if c["passed"])
        ward_score = round((passed_count / len(evaluated)) * 100) if evaluated else 0
        mgd = None
    else:
        checklist = [
            {
                "key": "roe",
                "label": "Rentabilidade (ROE >= 12%)",
                "value": f"{m['roe_pct']}%" if m["roe_pct"] is not None else "N/D",
                "passed": bool(m["roe_pct"] is not None and m["roe_pct"] >= 12.0),
                "available": m["roe_pct"] is not None,
            },
            {
                "key": "margin",
                "label": "Margem Líquida (>= 10%)",
                "value": (
                    f"{m['profit_margin_pct']}%" if m["profit_margin_pct"] is not None else "N/D"
                ),
                "passed": bool(
                    m["profit_margin_pct"] is not None and m["profit_margin_pct"] >= 10.0
                ),
                "available": m["profit_margin_pct"] is not None,
            },
            {
                "key": "debt",
                "label": "Dívida Líq./EBITDA (<= 3.0x)",
                "value": (
                    "Exceção Setor"
                    if base["is_financial_sector"]
                    else (
                        f"{m['net_debt_ebitda']}x" if m["net_debt_ebitda"] is not None else "N/D"
                    )
                ),
                "passed": bool(
                    base["is_financial_sector"]
                    or (
                        m["net_debt_ebitda"] is not None
                        and m["net_debt_ebitda"] <= (5.0 if base["is_utility_sector"] else 3.0)
                    )
                ),
                "available": base["is_financial_sector"] or m["net_debt_ebitda"] is not None,
            },
            {
                "key": "pe",
                "label": "P/L Atrativo (3 <= P/L <= 15)",
                "value": f"{m['pe']}x" if m["pe"] is not None else "N/D",
                "passed": bool(m["pe"] is not None and 3.0 <= m["pe"] <= 15.0),
                "available": m["pe"] is not None,
            },
            {
                "key": "pb",
                "label": "P/VP Saudável (<= 2.5x)",
                "value": f"{m['pb']}x" if m["pb"] is not None else "N/D",
                "passed": bool(m["pb"] is not None and 0 < m["pb"] <= 2.5),
                "available": m["pb"] is not None,
            },
            {
                "key": "dy",
                "label": "Dividend Yield (> 6%)",
                "value": f"{m['dy_pct']}%" if m["dy_pct"] is not None else "N/D",
                "passed": bool(m["dy_pct"] is not None and m["dy_pct"] > 6.0),
                "available": m["dy_pct"] is not None,
            },
            {
                "key": "cagr",
                "label": "CAGR Lucros Positivo",
                "value": (
                    f"{m['earnings_cagr_5y_pct']}%"
                    if m["earnings_cagr_5y_pct"] is not None
                    else "N/D"
                ),
                "passed": bool(
                    m["earnings_cagr_5y_pct"] is not None and m["earnings_cagr_5y_pct"] > 0
                ),
                "available": m["earnings_cagr_5y_pct"] is not None,
            },
        ]
        evaluated = [c for c in checklist if c["available"]]
        passed_count = sum(1 for c in evaluated if c["passed"])
        ward_score = round((passed_count / len(evaluated)) * 100) if evaluated else 0
        mgd = _evaluate_mgd(m, base["is_financial_sector"], base["is_utility_sector"])

    return {
        **base,
        "models": {
            "bazin": {
                "fair_price": bazin_price,
                "margin_of_safety_pct": _margin_of_safety(bazin_price, price),
                "desired_dy_pct": desired_dy_pct,
                "dps_used": bazin_dps,
            },
            "graham": {
                "fair_price": graham_price,
                "margin_of_safety_pct": _margin_of_safety(graham_price, price),
            },
            "dcf": {
                "fair_price": dcf_price,
                "margin_of_safety_pct": _margin_of_safety(dcf_price, price),
                "growth_pct": dcf_growth_pct,
                "discount_pct": dcf_discount_pct,
            },
        },
        "ward_score": ward_score,
        "mgd": mgd,
        "checklist": checklist,
    }


async def analyze_company(
    ticker: str,
    desired_dy_pct: float = 6.0,
    dcf_growth_pct: float = 6.0,
    dcf_discount_pct: float = 12.0,
) -> dict[str, Any]:
    return await asyncio.to_thread(
        _fetch_valuation_sync, ticker, desired_dy_pct, dcf_growth_pct, dcf_discount_pct
    )


def _parse_br_float(raw: str) -> float | None:
    s = raw.strip().replace("%", "").replace(".", "").replace(",", ".")
    try:
        return round(float(s), 4)
    except ValueError:
        return None


def _fetch_fii_table_sync() -> dict[str, dict[str, Any]]:
    """Carrega P/VP, DY, Vacância, Liquidez e Segmento de todos os FIIs da B3 via Fundamentus (cache 1h)."""
    global _fii_table_cache
    now = time.time()
    if _fii_table_cache and (now - _fii_table_cache[0]) < _FII_CACHE_TTL:
        return _fii_table_cache[1]

    resp = httpx.get(
        FUNDAMENTUS_FII_URL,
        follow_redirects=True,
        timeout=15.0,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        },
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Fundamentus FII retornou HTTP {resp.status_code}")

    text = resp.text
    table: dict[str, dict[str, Any]] = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) < 13:
            continue
        clean = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in tds]
        ticker = clean[0].upper()
        if not re.match(r"^[A-Z]{4}11[A-Z]?$", ticker):
            continue

        segment = clean[1] or "FII / Fundo"
        price = _parse_br_float(clean[2])
        ffo_yield = _parse_br_float(clean[3])
        dy_pct = _parse_br_float(clean[4])
        p_vp = _parse_br_float(clean[5])
        market_cap = _parse_br_float(clean[6])
        daily_liq = _parse_br_float(clean[7])
        props_raw = _parse_br_float(clean[8])
        cap_rate = _parse_br_float(clean[11])
        vacancy = _parse_br_float(clean[12])

        vp_cota = round(price / p_vp, 2) if price and p_vp and p_vp > 0 else None
        table[ticker] = {
            "ticker": ticker,
            "segment": segment,
            "price": round(price, 2) if price is not None else None,
            "ffo_yield_pct": round(ffo_yield, 2) if ffo_yield is not None else None,
            "dy_pct": round(dy_pct, 2) if dy_pct is not None else None,
            "p_vp": round(p_vp, 2) if p_vp is not None else None,
            "vp_cota": vp_cota,
            "market_cap": round(market_cap, 0) if market_cap is not None else None,
            "daily_liquidity": round(daily_liq, 0) if daily_liq is not None else None,
            "properties_count": int(props_raw) if props_raw is not None else None,
            "cap_rate_pct": round(cap_rate, 2) if cap_rate is not None else None,
            "vacancy_pct": round(vacancy, 2) if vacancy is not None else None,
        }

    if table:
        _fii_table_cache = (now, table)
    return table


def _get_fii_info_sync(ticker: str) -> dict[str, Any] | None:
    tk = ticker.strip().upper()
    if not tk.endswith("11"):
        return None
    try:
        table = _fetch_fii_table_sync()
        return table.get(tk)
    except Exception as exc:
        logger.warning("fundamentus_fii_fetch_failed", ticker=tk, error=str(exc))
        return None


def _fetch_tesouro_bonds_sync() -> list[dict[str, Any]]:
    """Lê os últimos preços e taxas oficiais do Tesouro Direto via Range HTTP (180 KB)."""
    global _tesouro_cache
    now = time.time()
    if _tesouro_cache and (now - _tesouro_cache[0]) < _TESOURO_CACHE_TTL:
        return _tesouro_cache[1]

    resp = httpx.get(
        TESOURO_CSV_URL,
        follow_redirects=True,
        timeout=15.0,
        headers={"Range": "bytes=0-220000", "User-Agent": "CriptaValuation/1.0"},
    )
    if resp.status_code not in (200, 206):
        raise RuntimeError(f"Tesouro Transparente retornou HTTP {resp.status_code}")

    lines = resp.text.splitlines()
    latest_by_key: dict[str, dict[str, Any]] = {}
    for line in lines[1:]:
        parts = line.split(";")
        if len(parts) < 8:
            continue
        tipo = parts[0].strip()
        venc = parts[1].strip()
        base_date = parts[2].strip()
        buy_rate = _parse_br_float(parts[3])
        sell_rate = _parse_br_float(parts[4])
        pu_buy = _parse_br_float(parts[5])
        pu_sell = _parse_br_float(parts[6])
        if pu_sell is None or pu_sell <= 0:
            continue

        key = f"{tipo}|{venc}"
        # O arquivo vem ordenado do mais recente para o mais antigo -> 1ª ocorrência é a mais nova
        if key not in latest_by_key:
            latest_by_key[key] = {
                "tipo": tipo,
                "vencimento": venc,
                "vencimento_year": int(venc[-4:]) if len(venc) >= 4 and venc[-4:].isdigit() else 0,
                "data_base": base_date,
                "taxa_compra": buy_rate,
                "taxa_venda": sell_rate,
                "pu_compra": pu_buy,
                "pu_venda": pu_sell,
            }

    bonds = list(latest_by_key.values())
    _tesouro_cache = (now, bonds)
    return bonds


def _match_tesouro_ticker(raw_ticker: str) -> dict[str, Any] | None:
    """Resolve tickers como TESOURO-RENDA+2065, TESOURO-IPCA+2035, TESOURO-SELIC2029."""
    tk = raw_ticker.strip().upper()
    if "TESOURO" not in tk:
        return None

    try:
        bonds = _fetch_tesouro_bonds_sync()
    except Exception as exc:
        logger.warning("tesouro_fetch_failed", ticker=tk, error=str(exc))
        return None

    yr_match = re.search(r"(20\d{2})", tk)
    target_year = int(yr_match.group(1)) if yr_match else 0

    best: dict[str, Any] | None = None
    if "RENDA+" in tk or "RENDA" in tk:
        # No Tesouro RendA+, o vencimento final é ano_conversao + 19 (ex.: 2065 -> 15/12/2084)
        mat_year = target_year + 19 if target_year and target_year < 2070 else target_year
        for b in bonds:
            if "renda+" in b["tipo"].lower() and (
                mat_year == 0 or b["vencimento_year"] in (mat_year, target_year)
            ):
                best = b
                break
    elif "EDUCA+" in tk:
        mat_year = target_year + 4 if target_year else 0
        for b in bonds:
            if "educa+" in b["tipo"].lower() and (
                mat_year == 0 or b["vencimento_year"] in (mat_year, target_year)
            ):
                best = b
                break
    elif "IPCA" in tk:
        want_juros = "JUROS" in tk or "SEMEST" in tk
        for b in bonds:
            tl = b["tipo"].lower()
            if (
                "ipca+" in tl
                and (("semestrais" in tl) == want_juros)
                and (target_year == 0 or b["vencimento_year"] == target_year)
            ):
                best = b
                break
    elif "SELIC" in tk:
        for b in bonds:
            if "selic" in b["tipo"].lower() and (
                target_year == 0 or b["vencimento_year"] == target_year
            ):
                best = b
                break
    elif "PRE" in tk:
        for b in bonds:
            if "prefixado" in b["tipo"].lower() and (
                target_year == 0 or b["vencimento_year"] == target_year
            ):
                best = b
                break

    if not best:
        return None

    is_ipca = any(k in best["tipo"].lower() for k in ("ipca", "renda+", "educa+"))
    rate_prefix = "IPCA + " if is_ipca else ("SELIC + " if "selic" in best["tipo"].lower() else "")
    buy_rate_label = (
        f"{rate_prefix}{best['taxa_compra']:.2f}% a.a."
        if best["taxa_compra"] is not None
        else "N/D"
    )
    sell_rate_label = (
        f"{rate_prefix}{best['taxa_venda']:.2f}% a.a."
        if best["taxa_venda"] is not None
        else "N/D"
    )

    return {
        "ticker": tk,
        "yf_symbol": tk,
        "market": "TESOURO",
        "name": f"{best['tipo']} ({best['vencimento']})",
        "sector": "Tesouro Direto",
        "industry": best["tipo"],
        "is_financial_sector": False,
        "is_utility_sector": False,
        "currency": "BRL",
        "price": best["pu_venda"],
        "tesouro": {
            "tipo": best["tipo"],
            "vencimento": best["vencimento"],
            "data_base": best["data_base"],
            "taxa_compra": best["taxa_compra"],
            "taxa_venda": best["taxa_venda"],
            "taxa_compra_label": buy_rate_label,
            "taxa_venda_label": sell_rate_label,
            "pu_compra": best["pu_compra"],
            "pu_venda": best["pu_venda"],
        },
        "multiples": {
            "pe": None,
            "pb": None,
            "dy_pct": best["taxa_compra"],
            "roe_pct": None,
            "profit_margin_pct": None,
            "net_debt_ebitda": None,
        },
        "models": {
            "bazin": {"fair_price": None, "margin_of_safety_pct": None},
            "graham": {"fair_price": None, "margin_of_safety_pct": None},
            "dcf": {"fair_price": None, "margin_of_safety_pct": None},
        },
        "ward_score": None,
        "mgd": None,
        "checklist": [],
    }


async def analyze_batch(tickers: list[str]) -> list[dict[str, Any]]:
    """Analisa múltiplos tickers em paralelo (Bolsa via yfinance + Tesouro Direto oficial)."""
    unique = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))[:50]
    sem = asyncio.Semaphore(8)

    async def _one(tk: str) -> dict[str, Any] | None:
        if "TESOURO" in tk:
            return await asyncio.to_thread(_match_tesouro_ticker, tk)
        async with sem:
            try:
                return await analyze_company(tk)
            except Exception as exc:
                logger.warning("valuation_batch_item_failed", ticker=tk, error=str(exc))
                return None

    results = await asyncio.gather(*(_one(tk) for tk in unique))
    return [r for r in results if r is not None]


def _assign_ranks(items: list[dict[str, Any]], key_fn: Any, reverse: bool) -> dict[str, int]:
    """Atribui posição 1..N apenas aos itens válidos; ausentes recebem posição mediana."""
    valid = [(item["ticker"], key_fn(item)) for item in items if key_fn(item) is not None]
    valid.sort(key=lambda x: x[1], reverse=reverse)
    ranks: dict[str, int] = {tk: idx + 1 for idx, (tk, _) in enumerate(valid)}
    fallback_rank = max(1, (len(valid) // 2) + 1)
    for item in items:
        if item["ticker"] not in ranks:
            ranks[item["ticker"]] = fallback_rank
    return ranks


async def compute_quantitative_ranking(
    strategy: str = "mgd",
    include_financials: bool = True,
    min_criteria: int = 4,
    extra_tickers: list[str] | None = None,
) -> dict[str, Any]:
    """Executa o Ranking Quantitativo (MGD, Fórmula Mágica, Bazin/Graham ou FIIs P/VP + DY)."""
    if strategy == "fii_ranking":
        fii_table = await asyncio.to_thread(_fetch_fii_table_sync)
        all_fiis = list(fii_table.values())

        # Filtra FIIs líquidos e saudáveis (evita distorções de P/VP extremo ou amortizações pontuais)
        pool: list[dict[str, Any]] = []
        for f in all_fiis:
            price = f.get("price")
            p_vp = f.get("p_vp")
            dy = f.get("dy_pct")
            liq = f.get("daily_liquidity") or 0
            if (
                not price
                or price <= 0
                or not p_vp
                or not (0.55 <= p_vp <= 1.15)
                or dy is None
                or not (6.0 <= dy <= 22.0)
                or liq < 500_000
            ):
                continue

            props = f.get("properties_count")
            vac = f.get("vacancy_pct")
            is_paper = props == 0
            passed = sum(
                [
                    1 if 0.70 <= p_vp <= 1.02 else 0,
                    1 if dy >= 9.0 else 0,
                    1 if liq >= 1_000_000 else 0,
                    1 if (is_paper or (vac is not None and vac <= 10.0)) else 0,
                ]
            )
            grade = "OURO" if passed == 4 else ("BOA" if passed >= 3 else "EVITAR")
            bazin_9 = round((price * (dy / 100.0)) / 0.09, 2) if dy > 0 else None

            pool.append(
                {
                    "ticker": f["ticker"],
                    "name": f"FII {f['segment']}",
                    "sector": f["segment"],
                    "is_fii": True,
                    "is_financial_sector": False,
                    "is_utility_sector": False,
                    "price": price,
                    "currency": "BRL",
                    "ward_score": round((passed / 4) * 100),
                    "mgd": {
                        "passed_count": passed,
                        "total": 4,
                        "grade": grade,
                    },
                    "fii": {
                        **f,
                        "vp_upside_pct": _margin_of_safety(f.get("vp_cota"), price),
                    },
                    "multiples": {
                        "dy_pct": dy,
                        "pe": None,
                        "pb": p_vp,
                        "bvps": f.get("vp_cota"),
                        "roe_pct": None,
                        "roa_pct": None,
                        "profit_margin_pct": None,
                        "net_debt_ebitda": None,
                        "earnings_cagr_5y_pct": None,
                        "earnings_yield_pct": f.get("ffo_yield_pct"),
                    },
                    "models": {
                        "bazin": {
                            "fair_price": bazin_9,
                            "margin_of_safety_pct": _margin_of_safety(bazin_9, price),
                        },
                        "graham": {"fair_price": None, "margin_of_safety_pct": None},
                    },
                }
            )

        r_pvp = _assign_ranks(pool, lambda x: x["multiples"].get("pb"), reverse=False)
        r_dy = _assign_ranks(pool, lambda x: x["multiples"].get("dy_pct"), reverse=True)

        ranked_fiis = []
        for item in pool:
            tk = item["ticker"]
            score_sum = r_pvp[tk] + r_dy[tk]
            ranked_fiis.append(
                {
                    **item,
                    "ranking_score": score_sum,
                    "ranking_breakdown": {"pvp_pos": r_pvp[tk], "dy_pos": r_dy[tk]},
                }
            )

        ranked_fiis.sort(key=lambda x: (-x["mgd"]["passed_count"], x["ranking_score"]))
        ranked_fiis = ranked_fiis[:50]
        for idx, row in enumerate(ranked_fiis, start=1):
            row["rank"] = idx

        return {
            "strategy": "fii_ranking",
            "universe_total": len(all_fiis),
            "matched_count": len(ranked_fiis),
            "gold_count": sum(1 for r in ranked_fiis if r["mgd"]["grade"] == "OURO"),
            "good_count": sum(1 for r in ranked_fiis if r["mgd"]["grade"] == "BOA"),
            "items": ranked_fiis,
        }

    universe = list(B3_SCREEN_UNIVERSE)
    if extra_tickers:
        for t in extra_tickers:
            tk = t.strip().upper()
            if tk and tk not in universe:
                universe.append(tk)

    all_rows = await analyze_batch(universe)

    filtered = [
        r
        for r in all_rows
        if include_financials or not r.get("is_financial_sector", False)
    ]

    if strategy == "mgd":
        pool = [r for r in filtered if r["mgd"]["passed_count"] >= min_criteria]
        if not pool:
            pool = filtered

        r_dy = _assign_ranks(pool, lambda x: x["multiples"].get("dy_pct"), reverse=True)
        r_pe = _assign_ranks(
            pool,
            lambda x: (
                x["multiples"]["pe"]
                if x["multiples"].get("pe") and x["multiples"]["pe"] > 0
                else None
            ),
            reverse=False,
        )
        r_margin = _assign_ranks(
            pool, lambda x: x["multiples"].get("profit_margin_pct"), reverse=True
        )
        r_debt = _assign_ranks(
            pool,
            lambda x: (
                None if x.get("is_financial_sector") else x["multiples"].get("net_debt_ebitda")
            ),
            reverse=False,
        )
        r_roe = _assign_ranks(pool, lambda x: x["multiples"].get("roe_pct"), reverse=True)

        ranked = []
        for item in pool:
            tk = item["ticker"]
            score_sum = r_dy[tk] + r_pe[tk] + r_margin[tk] + r_debt[tk] + r_roe[tk]
            ranked.append(
                {
                    **item,
                    "ranking_score": score_sum,
                    "ranking_breakdown": {
                        "dy_pos": r_dy[tk],
                        "pe_pos": r_pe[tk],
                        "margin_pos": r_margin[tk],
                        "debt_pos": r_debt[tk],
                        "roe_pos": r_roe[tk],
                    },
                }
            )
        # Prioriza mais critérios aprovados e, empatando, menor soma das 5 posições
        ranked.sort(key=lambda x: (-x["mgd"]["passed_count"], x["ranking_score"]))

    elif strategy == "magic_formula":
        # Joel Greenblatt: Earnings Yield (maior) + ROA/ROE (maior) -> menor soma vence
        pool = [
            r
            for r in filtered
            if r["multiples"].get("earnings_yield_pct") is not None
            and (
                r["multiples"].get("roa_pct") is not None
                or r["multiples"].get("roe_pct") is not None
            )
        ]
        r_ey = _assign_ranks(
            pool, lambda x: x["multiples"].get("earnings_yield_pct"), reverse=True
        )
        r_ret = _assign_ranks(
            pool,
            lambda x: x["multiples"].get("roa_pct") or x["multiples"].get("roe_pct"),
            reverse=True,
        )
        ranked = []
        for item in pool:
            tk = item["ticker"]
            score_sum = r_ey[tk] + r_ret[tk]
            ranked.append(
                {
                    **item,
                    "ranking_score": score_sum,
                    "ranking_breakdown": {
                        "ey_pos": r_ey[tk],
                        "return_pos": r_ret[tk],
                    },
                }
            )
        ranked.sort(key=lambda x: x["ranking_score"])

    else:
        # Desconto combinado Bazin + Graham (maior margem de segurança vence)
        ranked = []
        for item in filtered:
            b_mos = item["models"]["bazin"]["margin_of_safety_pct"]
            g_mos = item["models"]["graham"]["margin_of_safety_pct"]
            mos_vals = [v for v in (b_mos, g_mos) if v is not None]
            avg_mos = round(sum(mos_vals) / len(mos_vals), 2) if mos_vals else -999.0
            ranked.append(
                {
                    **item,
                    "ranking_score": avg_mos,
                    "ranking_breakdown": {"bazin_mos": b_mos, "graham_mos": g_mos},
                }
            )
        ranked.sort(key=lambda x: x["ranking_score"], reverse=True)

    for idx, row in enumerate(ranked, start=1):
        row["rank"] = idx

    return {
        "strategy": strategy,
        "universe_total": len(all_rows),
        "matched_count": len(ranked),
        "gold_count": sum(1 for r in all_rows if r["mgd"]["passed_count"] == 6),
        "good_count": sum(1 for r in all_rows if 4 <= r["mgd"]["passed_count"] <= 5),
        "items": ranked,
    }
