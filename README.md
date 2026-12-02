# Stockman

Discord bot for stock ticker analysis, candlestick charts, AI summaries, and personal watchlists.

## Commands

- `/analyze <ticker>`: Fetches market data, generates a candlestick chart, and posts a summary embed.
- `/watchlist add <ticker>` / `remove <ticker>` / `list`: Manages a personal stock watchlist in SQLite (`quant_core.db`).

## Setup & Run

Requires Python 3.10+ and a Discord bot token.

```bash
git clone git@github.com:wwwrryyy/stockman-discord.git
cd stockman-discord
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirments.txt
```

1. Copy `.env.example` to `.env` and set `DISCORD_TOKEN` (plus your chosen LLM provider key and optional `FINNHUB_API_KEY`).
2. Start the bot:
   ```bash
   python bot.py
   ```

## License

[MIT](./LICENSE). Provided as-is; not financial advice.
