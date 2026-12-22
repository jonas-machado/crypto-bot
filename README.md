# CryptoBot BRL — Paper Trading & Backtesting Profissional

Plataforma modular em Python para monitoramento de mercado, **paper trading** e **backtesting** de criptomoedas em BRL na Binance (`SOL/BRL`, `BTC/BRL`, `ETH/BRL`), já arquitetada com **API REST (FastAPI)** pronta para integração com **Next.js**.

## Stack Utilizada

- **API & Web**: FastAPI + Pydantic v2 + `pydantic-settings` (CORS liberado para `http://localhost:3000`)
- **Banco de Dados**: PostgreSQL 16 + **TimescaleDB** (hypertable automática para séries temporais `candles`) via Docker Compose
- **ORM & Migrations**: SQLAlchemy 2.0 (assíncrono com `asyncpg`) + Alembic
- **Logs & Auditoria**: `structlog` (console colorido + arquivo JSONL rotacionado em `logs/cryptobot.jsonl`) + tabela `bot_events` no PostgreSQL para eventos de negócio
- **Mercado & Indicadores**: `ccxt` (API pública da Binance, sem precisar de chave para simulado) + `pandas` + `ta`
- **Qualidade**: `pytest` + `ruff`

---

## Como rodar com Docker Compose (1 comando)

Certifique-se de que o **Docker Desktop** está aberto e rodando, então execute na pasta do projeto:

```powershell
docker compose up --build
```

O Compose vai automaticamente:
1. Subir o **PostgreSQL + TimescaleDB** na porta `5432`
2. Rodar as migrations do **Alembic** (`alembic upgrade head`)
3. Iniciar a API + Dashboard na porta `8000`

Acesse no navegador:
- **Painel ao vivo**: http://localhost:8000
- **Documentação Swagger (OpenAPI para integrar com Next.js)**: http://localhost:8000/docs

### Adminer (visualizador opcional do PostgreSQL)
```powershell
docker compose --profile tools up -d
```
Acesse em http://localhost:8080 (Servidor: `postgres`, Usuário: `cryptobot`, Senha: `cryptobot_dev`, Base: `cryptobot`).

---

## Rodar testes e linter dentro do container

```powershell
docker compose exec backend pytest -v
docker compose exec backend ruff check backend tests
```

---

## Como adicionar uma nova estratégia

1. Crie um arquivo em `backend/app/strategies/minha_estrategia.py` herdando de `BaseStrategy`.
2. Registre a classe em `backend/app/strategies/registry.py`.
3. Ela passa a funcionar automaticamente na API, no Dashboard, no Paper Trader e no Backtester!

---

## Integração futura com Next.js

Todos os endpoints estão versionados em `/api/v1`:
- `GET /api/v1/status` — patrimônio, posições abertas, sinal atual e indicadores
- `GET /api/v1/candles` — candles OHLCV + EMAs + marcações de trades
- `PATCH /api/v1/config` — altera par, timeframe, estratégia e gestão de risco
- `POST /api/v1/bot/start` | `/stop` | `/cycle`
- `POST /api/v1/backtest` — roda backtest histórico completo
- `GET /api/v1/trades` | `/events` | `/equity`
