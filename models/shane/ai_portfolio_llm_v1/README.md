# ai_portfolio_llm_v1

LLM-backed portfolio constructor that blends momentum, value, quality, volatility, and liquidity into clear buy/sell signals. Uses an OpenAI-compatible chat endpoint so you can swap providers (`base_url`, `model`) for evaluation and testing. Falls back to a deterministic heuristic if no key is present or the AI call fails.

## Inputs
- `prices` (required): `security_id`, `dates`, `close`, optional `volume`
- `fundamentals` (optional): most recent snapshot per `security_id` using fields like `pe_ratio`, `pb_ratio`, `fcf_yield`, `roe`, `profit_margin`
- `market_features` (optional): uses the latest row; respects `regime_label` and `vix`

## Parameters
- `ai_model` (str, default `gpt-4o-mini`)
- `ai_base_url` / `openai_base_url` (str, optional): e.g. `https://api.openai.com/v1` or a self-hosted proxy
- `ai_api_key` (str, optional): defaults to `OPENAI_API_KEY` or `AI_API_KEY`
- `ai_temperature` (float, default `0.05`)
- `ai_top_p` (float, default `0.9`)
- `ai_timeout` (seconds, default `25`)
- `ai_max_candidates` (int, default `24`): max securities sent to the LLM
- `ai_require` (bool, default `false`): if true, raise when AI call is unavailable
- `objective` (str, optional): portfolio construction goal to show the AI

## Behavior
1. Computes per-security factors (21/63/126d momentum, volatility, liquidity, value, quality, composite).
2. Sends the top `ai_max_candidates` to the OpenAI-compatible endpoint with a JSON response schema requesting buy/sell/hold and target weights.
3. If the AI call fails or no key is provided, a deterministic heuristic ranks composites, emits 8–30 buys and trims weakest names as sells.
4. Signals use `signal_type` of `long` for buys and `exit` for sells; strength reflects target weight (buys) or -0.5 (sells).

## Usage
```bash
cd models/shane/ai_portfolio_llm_v1
export OPENAI_API_KEY=sk-...
# optional: export OPENAI_BASE_URL=https://api.openai.com/v1
python run_model.py < input.json > output.json
```

The model is registered via `model.json` and can be invoked through `quantfw backtest --model-id ai_portfolio_llm_v1 ...`.
