
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / 'data' / 'metaquant.duckdb'
MACRO_DATA_DIR = PROJECT_ROOT / 'data' / 'macro'
T10Y3M_PATH = MACRO_DATA_DIR / 'fred_T10Y3M.csv'
CPI_PATH = MACRO_DATA_DIR / 'fred_CPIAUCSL.csv'

DEBUG_LOG = Path(__file__).parent / 'debug.log'

DEFAULT_PARAMS: Dict[str, float] = {
    'target_positions': 22,
    'min_market_cap': 1_500_000_000,
    'min_dollar_volume': 4_000_000,
    'max_volatility': 0.85,
    'min_roe': 0.08,
    'min_profit_margin': 0.04,
    'max_debt_to_equity': 12.0,
    'max_pe': 60,
    'max_pb': 12,
    'momentum_12m_min': -0.30,
    'momentum_6m_min': -0.10,
    'momentum_3m_min': -0.15,
    'beta_max': 1.9,
    'candidate_buffer_multiplier': 1.7,
    'candidate_buffer_add': 6,
    'max_relaxations': 2,
    'enable_sector_rotation': True,
    'sector_rotation_strength': 0.35,
    'sector_lookback_months': 6,
    'sector_max_pct': 0.32,
    'sector_max_tilt': 0.45,
    'sector_min_tilt': 0.18,
    'position_weight_cap': 0.11,
    'stop_loss_pct': -0.20,
    'trailing_stop_trigger': 0.12,
    'trailing_stop_pct': 0.08,
    'covered_call_iv_threshold': 55,
    'protective_put_vix_threshold': 24,
    'protective_put_iv_threshold': 25,
    'min_options_oi': 150,
}

FACTOR_WEIGHTS = {
    'value_score': 0.27,
    'momentum_score': 0.23,
    'quality_score': 0.20,
    'stability_score': 0.12,
    'macro_alignment_score': 0.18,
}

SECTOR_STYLES = {
    'Basic Materials': 'cyclical',
    'Communication Services': 'cyclical',
    'Consumer Cyclical': 'cyclical',
    'Consumer Defensive': 'defensive',
    'Energy': 'cyclical',
    'Financial Services': 'cyclical',
    'Healthcare': 'defensive',
    'Industrials': 'cyclical',
    'Real Estate': 'rate_sensitive',
    'Technology': 'cyclical',
    'Utilities': 'defensive',
    None: 'neutral',
    'Unknown': 'neutral',
}

MACRO_REGIME_SETTINGS = {
    'expansion': {
        'position_multiplier': 1.15,
        'max_vol_multiplier': 1.15,
        'momentum_floor_shift': -0.05,
        'weight_cap_adjustment': 1.05,
        'defensive_bias': 0.95,
        'cyclical_bias': 1.10,
        'options_bias': 'offensive',
        'style_weights': {'momentum': 0.32, 'defense': 0.18, 'beta': 0.10},
    },
    'slowdown': {
        'position_multiplier': 0.95,
        'max_vol_multiplier': 1.0,
        'momentum_floor_shift': 0.02,
        'weight_cap_adjustment': 0.95,
        'defensive_bias': 1.05,
        'cyclical_bias': 0.97,
        'options_bias': 'balanced',
        'style_weights': {'momentum': 0.25, 'defense': 0.23, 'beta': 0.12},
    },
    'contraction': {
        'position_multiplier': 0.70,
        'max_vol_multiplier': 0.85,
        'momentum_floor_shift': 0.12,
        'weight_cap_adjustment': 0.85,
        'defensive_bias': 1.18,
        'cyclical_bias': 0.88,
        'options_bias': 'defensive',
        'style_weights': {'momentum': 0.18, 'defense': 0.30, 'beta': 0.22},
    },
    'recovery': {
        'position_multiplier': 0.90,
        'max_vol_multiplier': 1.05,
        'momentum_floor_shift': -0.02,
        'weight_cap_adjustment': 1.0,
        'defensive_bias': 1.05,
        'cyclical_bias': 1.05,
        'options_bias': 'balanced',
        'style_weights': {'momentum': 0.28, 'defense': 0.20, 'beta': 0.18},
    },
}

FUNDAMENTAL_FIELDS = [
    'market_cap',
    'pe_ratio',
    'trailing_pe',
    'forward_pe',
    'pb_ratio',
    'price_to_book',
    'fcf_yield',
    'free_cash_flow',
    'debt_to_equity',
    'roe',
    'roa',
    'profit_margin',
    'profit_margins',
    'earnings_growth',
    'revenue_growth',
    'beta',
    'ev_ebitda',
]


def log(msg: str) -> None:
    DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(DEBUG_LOG, 'a', encoding='utf-8') as fh:
        fh.write(f"{msg}\n")


@dataclass
class MacroRegimeContext:
    regime: str
    unemployment_trend: float
    inflation_yoy: float
    inflation_trend: float
    yield_curve: float
    macro_risk: float
    sector_bias: Dict[str, float]
    adjustments: Dict[str, float]
    def apply_to_params(self, params: Dict[str, float]) -> Dict[str, float]:
        cfg = MACRO_REGIME_SETTINGS.get(self.regime, {})
        updated = dict(params)
        pos_mult = cfg.get('position_multiplier', 1.0)
        updated_target = max(10, min(28, int(round(updated['target_positions'] * pos_mult))))
        updated['target_positions'] = updated_target
        updated['max_volatility'] = updated['max_volatility'] * cfg.get('max_vol_multiplier', 1.0)
        momentum_shift = cfg.get('momentum_floor_shift', 0.0)
        updated['momentum_6m_min'] = updated.get('momentum_6m_min', -0.10) + momentum_shift
        updated['momentum_3m_min'] = updated.get('momentum_3m_min', -0.15) + momentum_shift
        updated['momentum_12m_min'] = updated.get('momentum_12m_min', -0.30) + momentum_shift
        updated['position_weight_cap'] = max(0.05, updated['position_weight_cap'] * cfg.get('weight_cap_adjustment', 1.0))
        if self.regime == "contraction":
            updated['beta_max'] = min(updated.get('beta_max', 1.9), 1.5)
            updated['min_dollar_volume'] = max(2_000_000, updated['min_dollar_volume'] * 0.9)
        options_bias = cfg.get('options_bias')
        if options_bias == "defensive":
            updated['covered_call_iv_threshold'] = max(45, updated['covered_call_iv_threshold'] - 5)
            updated['protective_put_vix_threshold'] = min(updated['protective_put_vix_threshold'], 22)
        elif options_bias == "offensive":
            updated['covered_call_iv_threshold'] = min(70, updated['covered_call_iv_threshold'] + 5)
        return updated

    def get_sector_multiplier(self, sector: Optional[str]) -> float:
        return self.sector_bias.get(sector, 1.0)

    def bias_score(self, sector: Optional[str]) -> float:
        values = list(self.sector_bias.values()) or [1.0]
        min_bias, max_bias = min(values), max(values)
        mult = self.get_sector_multiplier(sector)
        if max_bias == min_bias:
            return 0.5
        normalized = (mult - min_bias) / (max_bias - min_bias)
        return 0.3 + 0.7 * normalized

    @property
    def style_weights(self) -> Dict[str, float]:
        cfg = MACRO_REGIME_SETTINGS.get(self.regime, {})
        return cfg.get('style_weights', {'momentum': 0.25, 'defense': 0.25, 'beta': 0.10})

    def to_meta(self) -> Dict[str, float]:
        return {
            'macro_regime': self.regime,
            'macro_unemployment_trend': round(self.unemployment_trend, 3),
            'macro_inflation_yoy': round(self.inflation_yoy, 3) if not math.isnan(self.inflation_yoy) else None,
            'macro_inflation_trend': round(self.inflation_trend, 3) if not math.isnan(self.inflation_trend) else None,
            'macro_yield_curve': round(self.yield_curve, 3) if not math.isnan(self.yield_curve) else None,
            'macro_risk_score': round(self.macro_risk, 3),
        }


def load_series_from_duckdb(series_id: str) -> pd.Series:
    query = """
        SELECT date, value
        FROM fred_series
        WHERE series_id = ? AND value IS NOT NULL
        ORDER BY date
    """
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute(query, [series_id]).fetch_df()
    con.close()
    if df.empty:
        return pd.Series(dtype=float)
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date')['value'].dropna()


def load_series_from_csv(path: Path, value_col: str) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    date_col = 'observation_date' if 'observation_date' in df.columns else 'DATE'
    df[date_col] = pd.to_datetime(df[date_col])
    df[value_col] = pd.to_numeric(df[value_col], errors='coerce')
    return df.set_index(date_col)[value_col].dropna()


def compute_macro_context() -> MacroRegimeContext:
    unrate = load_series_from_duckdb('UNRATE')
    yield_curve_series = load_series_from_csv(T10Y3M_PATH, 'T10Y3M')
    cpi = load_series_from_csv(CPI_PATH, 'CPIAUCSL')

    def latest_delta(series: pd.Series, months: int) -> float:
        if series.empty or len(series) <= months:
            return 0.0
        return float(series.iloc[-1] - series.iloc[-months])

    unemployment_trend = latest_delta(unrate, 6)
    yield_curve = float(yield_curve_series.iloc[-1]) if not yield_curve_series.empty else 0.0

    def inflation_yoy(series: pd.Series) -> Tuple[float, float]:
        if len(series) < 13:
            return (float('nan'), float('nan'))
        latest = series.iloc[-1]
        prior_year = series.iloc[-13]
        yoy = float(latest / prior_year - 1)
        if len(series) < 19:
            return (yoy, float('nan'))
        prev = series.iloc[-7]
        prev_prior = series.iloc[-19]
        prev_yoy = float(prev / prev_prior - 1)
        return (yoy, prev_yoy)

    inflation_yoy_value, inflation_yoy_prev = inflation_yoy(cpi)
    inflation_trend = (
        float('nan')
        if math.isnan(inflation_yoy_value) or math.isnan(inflation_yoy_prev)
        else inflation_yoy_value - inflation_yoy_prev
    )

    macro_risk = min(
        1.0,
        max(0.0, 0.35 * max(0.0, unemployment_trend / 1.0) + 0.35 * max(0.0, (-yield_curve) / 1.5) + 0.30 * max(0.0, inflation_trend / 0.5)),
    )

    if yield_curve < -0.5 and unemployment_trend > 0.2:
        regime = 'contraction'
    elif unemployment_trend < -0.15 and yield_curve > -0.2:
        regime = 'recovery'
    elif yield_curve > 0.5 and unemployment_trend <= 0.05 and (math.isnan(inflation_trend) or inflation_trend <= 0.05):
        regime = 'expansion'
    else:
        regime = 'slowdown'

    cfg = MACRO_REGIME_SETTINGS.get(regime, MACRO_REGIME_SETTINGS['slowdown'])
    sector_bias: Dict[str, float] = {}
    for sector, style in SECTOR_STYLES.items():
        if style == 'defensive':
            sector_bias[sector] = cfg.get('defensive_bias', 1.0)
        elif style == 'cyclical':
            sector_bias[sector] = cfg.get('cyclical_bias', 1.0)
        elif style == 'rate_sensitive':
            sector_bias[sector] = (cfg.get('cyclical_bias', 1.0) + cfg.get('defensive_bias', 1.0)) / 2
        else:
            sector_bias[sector] = 1.0
    sector_bias.setdefault('Unknown', 1.0)

    context = MacroRegimeContext(
        regime=regime,
        unemployment_trend=float(unemployment_trend),
        inflation_yoy=float(inflation_yoy_value) if not math.isnan(inflation_yoy_value) else float('nan'),
        inflation_trend=float(inflation_trend) if not math.isnan(inflation_trend) else float('nan'),
        yield_curve=float(yield_curve),
        macro_risk=float(macro_risk),
        sector_bias=sector_bias,
        adjustments=cfg,
    )
    log(f"Macro context: {context}")
    return context

def build_price_dataframe(price_payload: Dict) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            'date': pd.to_datetime(price_payload.get('dates', [])),
            'close': price_payload.get('close', []),
            'volume': price_payload.get('volume'),
        }
    )
    return df.dropna(subset=['close']).sort_values('date')


def compute_price_metrics(df: pd.DataFrame) -> Dict[str, float]:
    if df.shape[0] < 40:
        return {
            'ret_12m': np.nan,
            'ret_6m': np.nan,
            'ret_3m': np.nan,
            'ret_1m': np.nan,
            'volatility': np.nan,
            'avg_volume': np.nan,
            'dollar_volume': np.nan,
        }

    latest = df.iloc[-1]

    def pct_return(window: int) -> float:
        if len(df) <= window:
            return np.nan
        try:
            return float(latest.close / df.iloc[-window].close - 1)
        except Exception:
            return np.nan

    returns = df['close'].pct_change()
    volatility = float(returns.std() * math.sqrt(252)) if returns.notna().any() else np.nan
    avg_volume = float(df['volume'].mean()) if 'volume' in df and df['volume'].notna().any() else np.nan
    dollar_volume = float(avg_volume * latest.close) if avg_volume and not math.isnan(avg_volume) else np.nan

    return {
        'ret_12m': pct_return(252),
        'ret_6m': pct_return(126),
        'ret_3m': pct_return(63),
        'ret_1m': pct_return(21),
        'volatility': volatility,
        'avg_volume': avg_volume,
        'dollar_volume': dollar_volume,
    }


def first_valid(series: Optional[pd.Series], keys: List[str]) -> float:
    if series is None:
        return float('nan')
    for key in keys:
        value = series.get(key)
        if value is not None and not pd.isna(value):
            return float(value)
    return float('nan')


def build_candidate(sec_id: int, price_df: pd.DataFrame, fundamentals: Optional[pd.Series], sector: Optional[str]) -> Optional[Dict]:
    if price_df.shape[0] < 40:
        return None

    metrics = compute_price_metrics(price_df)
    candidate: Dict[str, float] = {
        'security_id': sec_id,
        'timestamp': price_df.iloc[-1]['date'].strftime("%Y-%m-%d"),
        'price': float(price_df.iloc[-1]['close']),
        'sector': sector if sector else 'Unknown',
        **metrics,
    }

    if fundamentals is not None and not fundamentals.empty:
        for field in FUNDAMENTAL_FIELDS:
            candidate[field] = float(fundamentals.get(field, np.nan)) if field in fundamentals else np.nan
    else:
        for field in FUNDAMENTAL_FIELDS:
            candidate[field] = np.nan

    candidate['trailing_pe'] = first_valid(fundamentals, ['pe_ratio', 'trailing_pe'])
    candidate['price_to_book'] = first_valid(fundamentals, ['price_to_book', 'pb_ratio'])
    candidate['profit_margins'] = first_valid(fundamentals, ['profit_margins', 'profit_margin'])

    if (math.isnan(candidate.get('fcf_yield', np.nan)) or candidate.get('fcf_yield') is None) and fundamentals is not None:
        fcf = fundamentals.get('free_cash_flow')
        market_cap = fundamentals.get('market_cap')
        if pd.notna(fcf) and pd.notna(market_cap) and market_cap > 0:
            candidate['fcf_yield'] = float(fcf) / float(market_cap)
    if math.isnan(candidate.get('beta', float('nan'))):
        candidate['beta'] = 1.0

    return candidate


def zscore_winsorized(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(0, index=series.index if series is not None else [])
    median = series.median()
    std = series.std()
    if pd.isna(std) or std == 0:
        return pd.Series(0, index=series.index)
    z = (series - median) / std
    return z.clip(-3, 3)


def rank_pct(series: pd.Series, ascending: bool = True) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(0, index=series.index if series is not None else [])
    return series.rank(pct=True, ascending=ascending, na_option="keep").fillna(0.5)


def compute_value_score(df: pd.DataFrame) -> pd.Series:
    pe_score = -zscore_winsorized(df['trailing_pe'])
    pb_score = -zscore_winsorized(df['price_to_book'])
    ev_score = -zscore_winsorized(df.get('ev_ebitda')) if 'ev_ebitda' in df else 0
    fcf_score = zscore_winsorized(df.get('fcf_yield')) if 'fcf_yield' in df else 0
    combined = 0.35 * pe_score + 0.25 * pb_score + 0.20 * ev_score + 0.20 * fcf_score
    return combined.fillna(0)


def compute_quality_score(df: pd.DataFrame) -> pd.Series:
    roe_score = zscore_winsorized(df['roe'])
    margin_score = zscore_winsorized(df['profit_margins'])
    debt_score = -zscore_winsorized(df['debt_to_equity'])
    earnings_score = zscore_winsorized(df['earnings_growth'])
    revenue_score = zscore_winsorized(df['revenue_growth'])
    return (0.30 * roe_score + 0.25 * margin_score + 0.20 * earnings_score + 0.15 * revenue_score + 0.10 * debt_score).fillna(0)


def compute_momentum_score(df: pd.DataFrame) -> pd.Series:
    return (
        0.10 * rank_pct(df['ret_12m']) +
        0.45 * rank_pct(df['ret_6m']) +
        0.30 * rank_pct(df['ret_3m']) +
        0.15 * rank_pct(df['ret_1m'])
    ).fillna(0.5)


def compute_stability_score(df: pd.DataFrame) -> pd.Series:
    vol_component = 1 - rank_pct(df['volatility'], ascending=True)
    beta_component = 1 - rank_pct(df['beta'].abs(), ascending=True)
    return (0.60 * vol_component + 0.40 * beta_component).fillna(0.5)


def compute_macro_alignment_score(df: pd.DataFrame, macro_context: MacroRegimeContext) -> pd.Series:
    bias_score = df['sector'].apply(macro_context.bias_score)
    momentum_rank = rank_pct(df['ret_6m'])
    defense_rank = 1 - rank_pct(df['volatility'], ascending=True)
    beta_rank = 1 - rank_pct(df['beta'].abs(), ascending=True)
    weights = macro_context.style_weights
    score = 0.40 * bias_score + weights.get('momentum', 0.2) * momentum_rank + weights.get('defense', 0.2) * defense_rank + weights.get('beta', 0.1) * beta_rank
    return score.fillna(0.5)


def load_fundamentals(security_ids: List[int]) -> pd.DataFrame:
    if not security_ids:
        return pd.DataFrame()
    placeholders = ','.join(['?'] * len(security_ids))
    query = f"""
        SELECT security_id, report_date, metric_name, metric_value
        FROM fundamentals
        WHERE security_id IN ({placeholders})
        ORDER BY security_id, report_date DESC
    """
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute(query, security_ids).fetch_df()
    con.close()
    if df.empty:
        return pd.DataFrame()
    return df.pivot_table(index='security_id', columns='metric_name', values='metric_value', aggfunc='first')


def load_securities(security_ids: List[int]) -> pd.DataFrame:
    if not security_ids:
        return pd.DataFrame()
    placeholders = ','.join(['?'] * len(security_ids))
    query = f"""
        SELECT security_id, ticker, sector
        FROM securities
        WHERE security_id IN ({placeholders})
    """
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute(query, security_ids).fetch_df()
    con.close()
    return df.set_index('security_id') if not df.empty else pd.DataFrame()

def compute_options_metrics(security_id: int, options_data: List[Dict], lookback_days: int = 30) -> Dict[str, float]:
    if not options_data:
        return {'avg_iv': np.nan, 'iv_rank': np.nan, 'put_call_oi_ratio': np.nan, 'options_activity': np.nan}
    df = pd.DataFrame(options_data)
    if df.empty:
        return {'avg_iv': np.nan, 'iv_rank': np.nan, 'put_call_oi_ratio': np.nan, 'options_activity': np.nan}
    df['date'] = pd.to_datetime(df['date'])
    cutoff = df['date'].max() - pd.Timedelta(days=lookback_days)
    recent = df[df['date'] >= cutoff]
    if recent.empty:
        return {'avg_iv': np.nan, 'iv_rank': np.nan, 'put_call_oi_ratio': np.nan, 'options_activity': np.nan}
    avg_iv = recent['iv'].mean()
    all_iv = df['iv'].dropna()
    iv_rank = float(((all_iv <= avg_iv).sum() / len(all_iv)) * 100) if len(all_iv) > 1 and not pd.isna(avg_iv) else 50.0
    recent['is_call'] = recent['delta'] > 0
    call_oi = recent[recent['is_call']]['open_interest'].sum()
    put_oi = recent[~recent['is_call']]['open_interest'].sum()
    pc_ratio = float(put_oi / call_oi) if call_oi > 0 else np.nan
    total_oi = recent['open_interest'].sum()
    return {'avg_iv': avg_iv, 'iv_rank': iv_rank, 'put_call_oi_ratio': pc_ratio, 'options_activity': total_oi}


def compute_sector_scores(df: pd.DataFrame, params: Dict[str, float]) -> Dict[str, float]:
    if df.empty or 'sector' not in df.columns:
        return {}
    sector_scores = {}
    for sector, group in df.groupby('sector'):
        if len(group) < 2:
            continue
        lookback = params.get('sector_lookback_months', 3)
        momentum = group['ret_3m'].mean() if lookback < 6 else group['ret_6m'].mean()
        quality = group['roe'].mean()
        valuation = group['trailing_pe'].median()
        score = 0.6 * momentum + 0.3 * quality - 0.1 * valuation
        sector_scores[sector] = score
    if not sector_scores:
        return {}
    return pd.Series(sector_scores).rank(pct=True).to_dict()


def apply_sector_rotation(df: pd.DataFrame, sector_scores: Dict[str, float], params: Dict[str, float], macro_context: MacroRegimeContext) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    rotation_strength = params.get('sector_rotation_strength', 0.30)

    def multiplier(sector: Optional[str]) -> float:
        base = sector_scores.get(sector, 0.5)
        if base >= 0.7:
            sector_mult = 1.0 + rotation_strength
        elif base <= 0.3:
            sector_mult = 1.0 - rotation_strength
        else:
            normalized = (base - 0.3) / 0.4
            sector_mult = 1.0 + rotation_strength * (2 * normalized - 1)
        return sector_mult * macro_context.get_sector_multiplier(sector)

    df['sector_multiplier'] = df['sector'].apply(multiplier)
    df['sector_score'] = df['sector'].map(sector_scores).fillna(0.5)
    return df


def compute_position_weights(df: pd.DataFrame, params: Dict[str, float]) -> pd.DataFrame:
    df = df.copy()
    df['inv_vol'] = 1 / (df['volatility'].fillna(df['volatility'].median()) + 0.01)
    composite_80 = df['composite'].quantile(0.80)
    composite_20 = df['composite'].quantile(0.20)

    def quality_multiplier(val: float) -> float:
        if val >= composite_80:
            return 1.2
        if val <= composite_20:
            return 0.85
        return 1.0

    df['quality_mult'] = df['composite'].apply(quality_multiplier)
    df['sector_multiplier'] = df.get('sector_multiplier', 1.0)
    df['raw_weight'] = df['inv_vol'] * df['quality_mult'] * df['sector_multiplier']
    df['position_weight'] = df['raw_weight'] / df['raw_weight'].sum()
    cap = params.get('position_weight_cap', 0.10)
    df['position_weight'] = df['position_weight'].clip(upper=cap)
    df['position_weight'] = df['position_weight'] / df['position_weight'].sum()
    return df


def apply_sector_diversification(df: pd.DataFrame, target_positions: int, params: Dict[str, float]) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.sort_values('composite', ascending=False)
    selected = []
    sector_weights: Dict[str, float] = {}
    base_max = params.get('sector_max_pct', 0.35)
    max_tilt = params.get('sector_max_tilt', 0.45)
    min_tilt = params.get('sector_min_tilt', 0.18)

    for _, row in df.iterrows():
        sector = row['sector']
        sector_limit = base_max
        score = row.get('sector_score', 0.5)
        if score >= 0.7:
            sector_limit = max_tilt
        elif score <= 0.3:
            sector_limit = min_tilt
        current = sector_weights.get(sector, 0.0)
        weight = row['position_weight']
        if current + weight <= sector_limit or len(selected) < target_positions:
            selected.append(row)
            sector_weights[sector] = current + weight
        if len(selected) >= target_positions:
            break

    return pd.DataFrame(selected)


def determine_options_strategy(row: pd.Series, vix: Optional[float], params: Dict[str, float]) -> Optional[Dict]:
    iv_rank = row.get('iv_rank', np.nan)
    options_activity = row.get('options_activity', 0)
    min_oi = params.get('min_options_oi', 150)
    if pd.isna(options_activity) or options_activity < min_oi:
        return None
    cc_threshold = params.get('covered_call_iv_threshold', 55)
    if pd.notna(iv_rank) and iv_rank > cc_threshold:
        return {'strategy': 'covered_call', 'strike_pct': 1.07, 'dte_target': 35, 'trigger': 'iv_rank'}
    vix_threshold = params.get('protective_put_vix_threshold', 24)
    if vix and vix > vix_threshold:
        return {'strategy': 'protective_put', 'strike_pct': 0.92, 'dte_target': 60, 'trigger': 'vix'}
    put_iv_threshold = params.get('protective_put_iv_threshold', 25)
    if pd.notna(iv_rank) and iv_rank < put_iv_threshold:
        return {'strategy': 'protective_put', 'strike_pct': 0.90, 'dte_target': 75, 'trigger': 'iv_rank'}
    return None


def get_current_vix(market_features: List[Dict]) -> Optional[float]:
    if not market_features:
        return None
    df = pd.DataFrame(market_features)
    if df.empty or 'vix' not in df.columns:
        return None
    df['date'] = pd.to_datetime(df['date'])
    latest = df.sort_values('date').iloc[-1]
    return float(latest.get('vix')) if not pd.isna(latest.get('vix')) else None


def apply_filters(
    df: pd.DataFrame,
    params: Dict[str, float],
    macro_context: MacroRegimeContext,
    relax_level: int = 0,
    source_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if df.empty:
        return df, params
    if source_df is None:
        source_df = df.copy()

    filtered = df.copy()
    filtered = filtered[(filtered['dollar_volume'] >= params.get('min_dollar_volume', 5_000_000)) | filtered['dollar_volume'].isna()]
    filtered = filtered[(filtered['market_cap'] >= params.get('min_market_cap', 1_000_000_000)) | filtered['market_cap'].isna()]
    filtered = filtered[(filtered['roe'] >= params.get('min_roe', 0.08)) | filtered['roe'].isna()]
    filtered = filtered[(filtered['profit_margins'] >= params.get('min_profit_margin', 0.05)) | filtered['profit_margins'].isna()]
    filtered = filtered[(filtered['debt_to_equity'] <= params.get('max_debt_to_equity', 15.0)) | filtered['debt_to_equity'].isna()]
    filtered = filtered[((filtered['trailing_pe'] > 0) & (filtered['trailing_pe'] <= params.get('max_pe', 60))) | filtered['trailing_pe'].isna()]
    filtered = filtered[((filtered['price_to_book'] > 0) & (filtered['price_to_book'] <= params.get('max_pb', 12))) | filtered['price_to_book'].isna()]
    filtered = filtered[(filtered['ret_12m'] >= params.get('momentum_12m_min', -0.30)) | filtered['ret_12m'].isna()]
    filtered = filtered[(filtered['ret_6m'] >= params.get('momentum_6m_min', -0.10)) | filtered['ret_6m'].isna()]
    filtered = filtered[(filtered['ret_3m'] >= params.get('momentum_3m_min', -0.15)) | filtered['ret_3m'].isna()]
    filtered = filtered[(filtered['volatility'] <= params.get('max_volatility', 0.85)) | filtered['volatility'].isna()]
    filtered = filtered[(filtered['beta'].abs() <= params.get('beta_max', 1.9)) | filtered['beta'].isna()]

    min_candidates = max(
        int(params.get('target_positions', 20) * params.get('candidate_buffer_multiplier', 1.5)),
        params.get('target_positions', 20) + params.get('candidate_buffer_add', 5),
    )

    if len(filtered) < min_candidates and relax_level < params.get('max_relaxations', 2):
        relax_params = dict(params)
        step = relax_level + 1
        relax_params['max_volatility'] *= 1 + 0.15 * step
        relax_params['momentum_6m_min'] -= 0.05 * step
        relax_params['momentum_3m_min'] -= 0.05 * step
        relax_params['momentum_12m_min'] -= 0.05 * step
        relax_params['min_roe'] = max(0.02, relax_params['min_roe'] - 0.01 * step)
        relax_params['min_profit_margin'] = max(0.01, relax_params['min_profit_margin'] - 0.01 * step)
        relax_params['min_dollar_volume'] *= 0.9
        log(f"Relaxing filters (level {step}) due to limited candidates: {len(filtered)} < {min_candidates}")
        return apply_filters(source_df, relax_params, macro_context, relax_level=step, source_df=source_df)

    target_positions = params.get('target_positions', 20)
    if len(filtered) < target_positions:
        missing = target_positions - len(filtered)
        fallback = source_df[~source_df['security_id'].isin(filtered['security_id'])] if not filtered.empty else source_df
        fallback = fallback.sort_values(['ret_6m', 'market_cap'], ascending=[False, False]).head(missing)
        if not fallback.empty:
            filtered = pd.concat([filtered, fallback], ignore_index=True)

    return filtered, params

def make_signal(row: pd.Series, params: Dict[str, float], macro_context: MacroRegimeContext) -> Dict:
    meta = {
        'composite': float(row['composite']),
        'value_score': float(row.get('value_score', 0)),
        'momentum_score': float(row.get('momentum_score', 0)),
        'quality_score': float(row.get('quality_score', 0)),
        'stability_score': float(row.get('stability_score', 0)),
        'macro_alignment_score': float(row.get('macro_alignment_score', 0)),
        'sector': str(row.get('sector', 'Unknown')),
        'sector_score': float(row.get('sector_score', 0.5)),
        'sector_multiplier': float(row.get('sector_multiplier', 1.0)),
        'position_weight': float(row.get('position_weight', 0)),
        'stop_loss_pct': float(params.get('stop_loss_pct', -0.20)),
        'trailing_stop_trigger': float(params.get('trailing_stop_trigger', 0.12)),
        'trailing_stop_pct': float(params.get('trailing_stop_pct', 0.08)),
        **macro_context.to_meta(),
    }
    for key in ['trailing_pe', 'price_to_book', 'roe', 'profit_margins', 'ret_12m', 'ret_6m', 'ret_3m', 'volatility', 'beta']:
        if key in row and pd.notna(row[key]):
            meta[key] = float(row[key])
    if row.get('options_strategy'):
        meta['options_strategy'] = row['options_strategy']
    max_comp = row.get('_max_composite', row['composite'])
    strength = float(row['composite'] / max_comp) if max_comp else 0.5
    confidence = max(0.2, min(0.95, 1 / (1 + row.get('volatility', 0.30))))
    return {
        'timestamp': row['timestamp'],
        'security_id': int(row['security_id']),
        'signal_type': 'long',
        'strength': strength,
        'confidence': confidence,
        'meta': meta,
    }


def main() -> None:
    payload = json.load(sys.stdin)
    model_id = payload.get('model_id', 'macro_value_momentum_v1')
    params = {**DEFAULT_PARAMS, **(payload.get('parameters') or {})}
    macro_context = compute_macro_context()
    effective_params = macro_context.apply_to_params(params)

    prices_data = payload.get('data', {}).get('prices', [])
    options_data = payload.get('data', {}).get('options', {})
    market_features = payload.get('data', {}).get('market_features', [])

    security_ids = [p['security_id'] for p in prices_data]
    fundamentals_df = load_fundamentals(security_ids)
    securities_df = load_securities(security_ids)

    candidates: List[Dict] = []
    for price_payload in prices_data:
        sec_id = price_payload['security_id']
        price_df = build_price_dataframe(price_payload)
        if price_df.empty:
            continue
        fund_row = fundamentals_df.loc[sec_id] if sec_id in fundamentals_df.index else None
        sector = securities_df.loc[sec_id]['sector'] if sec_id in securities_df.index else 'Unknown'
        options_metrics = compute_options_metrics(sec_id, options_data.get(str(sec_id), []))
        candidate = build_candidate(sec_id, price_df, fund_row, sector)
        if candidate:
            candidate.update(options_metrics)
            candidates.append(candidate)

    if not candidates:
        json.dump({'model_id': model_id, 'run_id': payload.get('run_id', ''), 'signals': []}, sys.stdout)
        return

    candidates_df = pd.DataFrame(candidates)
    filtered, filter_params = apply_filters(candidates_df, effective_params, macro_context)
    if filtered.empty:
        json.dump({'model_id': model_id, 'run_id': payload.get('run_id', ''), 'signals': []}, sys.stdout)
        return

    filtered['value_score'] = compute_value_score(filtered)
    filtered['momentum_score'] = compute_momentum_score(filtered)
    filtered['quality_score'] = compute_quality_score(filtered)
    filtered['stability_score'] = compute_stability_score(filtered)
    filtered['macro_alignment_score'] = compute_macro_alignment_score(filtered, macro_context)
    filtered['composite'] = sum(filtered[factor] * weight for factor, weight in FACTOR_WEIGHTS.items())

    buffer = filter_params.get('target_positions', effective_params['target_positions']) * 2
    filtered = filtered.sort_values('composite', ascending=False).head(int(buffer))

    sector_scores = compute_sector_scores(filtered, filter_params)
    filtered = apply_sector_rotation(filtered, sector_scores, filter_params, macro_context)
    filtered = compute_position_weights(filtered, filter_params)
    selected = apply_sector_diversification(filtered, filter_params.get('target_positions', 20), filter_params)
    if selected.empty:
        json.dump({'model_id': model_id, 'run_id': payload.get('run_id', ''), 'signals': []}, sys.stdout)
        return

    vix = get_current_vix(market_features)
    selected = selected.copy()
    selected['options_strategy'] = selected.apply(lambda row: determine_options_strategy(row, vix, filter_params), axis=1)
    max_composite = selected['composite'].max()
    selected['_max_composite'] = max_composite

    signals = [make_signal(row, filter_params, macro_context) for _, row in selected.iterrows()]
    output = {'model_id': model_id, 'run_id': payload.get('run_id', ''), 'signals': signals}
    json.dump(output, sys.stdout)


if __name__ == '__main__':
    main()
