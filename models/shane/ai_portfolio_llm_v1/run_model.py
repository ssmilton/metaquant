from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None


DEFAULT_AI_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL") or os.environ.get("AI_BASE_URL")
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("AI_API_KEY")


@dataclass
class SecuritySeries:
    security_id: int
    ticker: Optional[str]
    dates: List[str]
    close: List[float]
    volume: Optional[List[float]] = None

    def latest_timestamp(self) -> Optional[str]:
        return self.dates[-1] if self.dates else None


@dataclass
class FundamentalSnapshot:
    security_id: int
    data: Dict[str, float]


@dataclass
class AIConfig:
    model: str = DEFAULT_AI_MODEL
    base_url: Optional[str] = DEFAULT_BASE_URL
    api_key: Optional[str] = DEFAULT_API_KEY
    temperature: float = 0.05
    top_p: float = 0.9
    timeout: float = 25.0
    max_candidates: int = 24
    require_ai: bool = False


def to_float(value: Optional[float], default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default


def load_series(payload: Dict) -> List[SecuritySeries]:
    out: List[SecuritySeries] = []
    for entry in payload.get("data", {}).get("prices", []):
        out.append(
            SecuritySeries(
                security_id=int(entry["security_id"]),
                ticker=entry.get("ticker"),
                dates=entry.get("dates") or [],
                close=entry.get("close") or [],
                volume=entry.get("volume"),
            )
        )
    return out


def load_fundamentals(payload: Dict) -> Dict[int, FundamentalSnapshot]:
    latest: Dict[int, Tuple[pd.Timestamp, Dict[str, float]]] = {}
    for row in payload.get("data", {}).get("fundamentals", []):
        security_id = int(row.get("security_id"))
        as_of = pd.to_datetime(row.get("as_of_date") or row.get("date") or "1970-01-01")
        metrics = {k: to_float(v) for k, v in row.items() if k not in {"security_id", "as_of_date", "date"}}
        if security_id not in latest or as_of > latest[security_id][0]:
            latest[security_id] = (as_of, metrics)
    return {sid: FundamentalSnapshot(security_id=sid, data=metrics) for sid, (_, metrics) in latest.items()}


def latest_market_feature(payload: Dict) -> Dict[str, float]:
    features = payload.get("data", {}).get("market_features", [])
    if not features:
        return {}
    df = pd.DataFrame(features)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    return df.iloc[-1].to_dict()


def compute_factor_summary(
    series: SecuritySeries,
    fundamentals: Optional[FundamentalSnapshot],
    market_ctx: Dict[str, float],
) -> Dict[str, float]:
    close = pd.Series(series.close, dtype=float)
    momentum_63 = close.pct_change(63).iloc[-1] if len(close) > 63 else np.nan
    momentum_126 = close.pct_change(126).iloc[-1] if len(close) > 126 else np.nan
    momentum_21 = close.pct_change(21).iloc[-1] if len(close) > 21 else np.nan
    daily_vol = close.pct_change().rolling(21).std().iloc[-1] if len(close) > 21 else np.nan
    volatility = daily_vol * math.sqrt(252) if not math.isnan(daily_vol) else np.nan

    volume = pd.Series(series.volume, dtype=float) if series.volume else pd.Series(dtype=float)
    liquidity = volume.tail(30).mean() if not volume.empty else np.nan

    value_score = np.nan
    quality_score = np.nan
    if fundamentals:
        pe = fundamentals.data.get("pe_ratio") or fundamentals.data.get("trailing_pe")
        pb = fundamentals.data.get("pb_ratio") or fundamentals.data.get("price_to_book")
        fcf_yield = fundamentals.data.get("fcf_yield")
        roe = fundamentals.data.get("roe")
        profit_margin = fundamentals.data.get("profit_margin") or fundamentals.data.get("profit_margins")

        pe_inv = 1 / pe if pe and pe > 0 else np.nan
        pb_inv = 1 / pb if pb and pb > 0 else np.nan
        fcf_norm = fcf_yield if fcf_yield is not None else np.nan
        value_score = np.nanmean([pe_inv, pb_inv, fcf_norm])
        quality_score = np.nanmean([roe or np.nan, profit_margin or np.nan])

    regime_label = str(market_ctx.get("regime_label") or "").lower()
    vix = to_float(market_ctx.get("vix"))
    regime_risk = 0.0
    if not math.isnan(vix):
        if vix >= 30:
            regime_risk = 0.25
        elif vix >= 22:
            regime_risk = 0.15
        elif vix >= 18:
            regime_risk = 0.07

    composite = np.nanmean(
        [
            0.4 * (momentum_126 if not math.isnan(momentum_126) else momentum_63),
            0.25 * momentum_63,
            0.15 * momentum_21,
            -0.2 * (volatility if not math.isnan(volatility) else 0.2),
            0.15 * (value_score if not math.isnan(value_score) else 0.0),
            0.15 * (quality_score if not math.isnan(quality_score) else 0.0),
        ]
    )
    composite = composite - regime_risk

    return {
        "security_id": series.security_id,
        "ticker": series.ticker,
        "momentum_21d": momentum_21,
        "momentum_63d": momentum_63,
        "momentum_126d": momentum_126,
        "volatility": volatility,
        "liquidity": liquidity,
        "value_score": value_score,
        "quality_score": quality_score,
        "composite": composite,
        "regime_label": regime_label or "unknown",
    }


def select_candidates(factors: List[Dict[str, float]], max_candidates: int) -> List[Dict[str, float]]:
    valid = [f for f in factors if not math.isnan(f.get("composite", np.nan))]
    ranked = sorted(valid, key=lambda x: x.get("composite", -np.inf), reverse=True)
    return ranked[:max_candidates]


def build_ai_messages(candidates: List[Dict[str, float]], portfolio_guidelines: str) -> List[Dict[str, str]]:
    summary_lines = []
    for c in candidates:
        ticker = c.get("ticker") or f"SID-{c['security_id']}"
        line = (
            f"{ticker}: mom21={c.get('momentum_21d'):.3f}, "
            f"mom63={c.get('momentum_63d'):.3f}, mom126={c.get('momentum_126d'):.3f}, "
            f"vol={c.get('volatility'):.3f}, value={c.get('value_score'):.3f}, "
            f"quality={c.get('quality_score'):.3f}, regime={c.get('regime_label')}"
        )
        summary_lines.append(line)
    joined = "\n".join(summary_lines)
    system_prompt = (
        "You are a portfolio construction assistant. Blend value, momentum, quality, "
        "and risk. Return balanced buy/trim decisions with clear weights. "
        "Avoid over-weighting illiquid or high-volatility names. Respond with JSON."
    )
    user_prompt = (
        f"Portfolio objective: {portfolio_guidelines}\n"
        "Data per security:\n"
        f"{joined}\n\n"
        "Reply JSON with schema: {\"signals\":[{\"security_id\":int,\"action\":\"buy|sell|hold\","
        "\"target_weight\":float,\"rationale\":str,\"confidence\":float}]}. "
        "Use 8-30 buys with total weight <= 1.0. Mark sells for weakest names."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def call_ai_ranker(ai_cfg: AIConfig, candidates: List[Dict[str, float]], guidelines: str) -> Optional[List[Dict]]:
    if not OpenAI or not ai_cfg.api_key:
        return None
    messages = build_ai_messages(candidates, guidelines)
    try:
        client = OpenAI(api_key=ai_cfg.api_key, base_url=ai_cfg.base_url) if ai_cfg.base_url else OpenAI(api_key=ai_cfg.api_key)
        resp = client.chat.completions.create(
            model=ai_cfg.model,
            messages=messages,
            temperature=ai_cfg.temperature,
            top_p=ai_cfg.top_p,
            response_format={"type": "json_object"},
            timeout=ai_cfg.timeout,
        )
        content = resp.choices[0].message.content
        data = json.loads(content or "{}")
        signals = data.get("signals") or []
        parsed = []
        for sig in signals:
            if "security_id" not in sig:
                continue
            parsed.append(
                {
                    "security_id": int(sig["security_id"]),
                    "action": str(sig.get("action") or "hold").lower(),
                    "target_weight": to_float(sig.get("target_weight"), 0.0),
                    "rationale": sig.get("rationale") or "",
                    "confidence": max(0.0, min(1.0, to_float(sig.get("confidence"), 0.5))),
                }
            )
        return parsed or None
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[ai_portfolio_llm_v1] AI call failed: {exc}", file=sys.stderr)
        return None


def heuristic_signals(candidates: List[Dict[str, float]]) -> List[Dict]:
    ranked = sorted(candidates, key=lambda x: x.get("composite", -np.inf), reverse=True)
    buys = ranked[: min(18, max(8, len(ranked) // 2 or 1))]
    sells = ranked[-5:] if len(ranked) >= 8 else []
    total_score = sum(max(0.0, b.get("composite", 0.0)) for b in buys) or 1.0

    signals = []
    for b in buys:
        weight = max(0.01, min(0.08, max(0.0, b.get("composite", 0.0)) / total_score))
        signals.append(
            {
                "security_id": b["security_id"],
                "action": "buy",
                "target_weight": weight,
                "rationale": "Momentum-value-Quality composite favoring upside with managed volatility.",
                "confidence": 0.6,
            }
        )
    for s in sells:
        signals.append(
            {
                "security_id": s["security_id"],
                "action": "sell",
                "target_weight": 0.0,
                "rationale": "Lagging composite score and elevated volatility/liquidity risk.",
                "confidence": 0.55,
            }
        )
    return signals


def to_model_signals(raw_signals: List[Dict], timestamp: str) -> List[Dict]:
    output = []
    for sig in raw_signals:
        action = sig.get("action", "hold")
        if action not in {"buy", "sell", "hold"}:
            continue
        signal_type = "long" if action == "buy" else ("exit" if action == "sell" else "hold")
        strength = sig.get("target_weight", 0.0) if action == "buy" else (-0.5 if action == "sell" else 0.0)
        output.append(
            {
                "timestamp": timestamp,
                "security_id": int(sig["security_id"]),
                "signal_type": signal_type,
                "strength": strength,
                "confidence": max(0.0, min(1.0, sig.get("confidence", 0.6))),
                "meta": {"rationale": sig.get("rationale", ""), "target_weight": sig.get("target_weight", 0.0)},
            }
        )
    return output


def main() -> None:
    payload = json.load(sys.stdin)
    series_list = load_series(payload)
    fundamentals = load_fundamentals(payload)
    market_ctx = latest_market_feature(payload)

    factors = []
    timestamp = payload.get("time_range", {}).get("end")
    for series in series_list:
        if series.latest_timestamp():
            timestamp = series.latest_timestamp()
        factors.append(compute_factor_summary(series, fundamentals.get(series.security_id), market_ctx))

    params = payload.get("parameters", {})
    ai_cfg = AIConfig(
        model=params.get("ai_model") or DEFAULT_AI_MODEL,
        base_url=params.get("ai_base_url") or params.get("openai_base_url") or DEFAULT_BASE_URL,
        api_key=params.get("ai_api_key") or DEFAULT_API_KEY,
        temperature=float(params.get("ai_temperature", 0.05)),
        top_p=float(params.get("ai_top_p", 0.9)),
        timeout=float(params.get("ai_timeout", 25.0)),
        max_candidates=int(params.get("ai_max_candidates", 24)),
        require_ai=bool(params.get("ai_require", False)),
    )
    portfolio_note = params.get(
        "objective",
        "Maximize risk-adjusted returns with disciplined buy/sell signals and position sizing caps.",
    )

    candidates = select_candidates(factors, ai_cfg.max_candidates)
    ai_signals = call_ai_ranker(ai_cfg, candidates, portfolio_note)
    if ai_cfg.require_ai and not ai_signals:
        raise RuntimeError("AI response required but not available. Provide api key/base URL.")
    raw_signals = ai_signals or heuristic_signals(candidates)
    signals = to_model_signals(raw_signals, timestamp)

    output = {"model_id": payload["model_id"], "run_id": payload["run_id"], "signals": signals}
    json.dump(output, sys.stdout)


if __name__ == "__main__":
    main()
