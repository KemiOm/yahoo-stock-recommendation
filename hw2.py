"""
Stock recommendation (buy/sell/hold) via decision tree on Yahoo Finance data.

Dependencies (pip install): pandas, yahooquery, scikit-learn
Optional: yesg (for ESG when yahooquery has none)
"""
import warnings
import logging

# Suppress warnings for clean transcript output (urllib3/OpenSSL, pandas, sklearn, etc.)
warnings.filterwarnings("ignore")
for _name in ("urllib3", "requests", "yahooquery"):
    logging.getLogger(_name).setLevel(logging.WARNING)


import pandas as pd
from yahooquery import Ticker

# Optional: yesg can provide ESG when yahooquery doesn't (Sustainalytics risk: lower = better).
try:
    import yesg
    _HAS_YESG = True
except ImportError:
    _HAS_YESG = False
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path
import random
from sklearn.preprocessing import LabelEncoder

"Fixed lookback period every stock compared over the same span "
YEARS_LOOKBACK = 10
SP500_TICKER = "^GSPC"
# Hold when |stock_return - market_return| <= this (decimal: 0.02 = ±2 pp). Use 0 for strict Good/Bad only.
HOLD_BAND = 0.02
# https://www.finra.org/investors/insights/market-cap where these numbers are from
LARGE_CAP = 10e9
MID_CAP = 2e9
SMALL_CAP = 250e6
CHUNK_SIZE = 20

# Cache for dataset with features (build once, reuse).
DATASET_CACHE_PATH = Path(__file__).resolve().parent / "dataset_with_features.pkl"

# Dataset tickers: many companies across sectors and market caps (large/mid/small) so the model sees variety.
TICKERS_FOR_DATASET = [
    # Technology (large)
    "AAPL", "MSFT", "GOOGL", "META", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "CSCO", "INTC", "AMD", "IBM", "QCOM", "TXN",
    # Technology (mid/small)
    "SNOW", "CRWD", "PANW", "NOW", "INTU", "AMAT", "LRCX", "MU", "KLAC", "MRVL",
    # Healthcare
    "JNJ", "UNH", "PFE", "ABBV", "TMO", "ABT", "DHR", "BMY", "AMGN", "GILD", "LLY", "MRK", "MRNA", "REGN", "VRTX",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW", "USB", "PNC", "COF", "BK", "STT",
    # Consumer (discretionary / staples)
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "TGT", "LOW", "BKNG", "MAR", "CMG", "PG", "KO", "PEP", "WMT", "COST",
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "PXD",
    # Industrials
    "CAT", "DE", "UNP", "UPS", "HON", "GE", "BA", "LMT", "RTX", "MMM", "FDX",
]


def fetch_history_for_one_stock(ticker: str) -> pd.DataFrame:
    """
    Fetch 10y daily adjclose for one ticker. Returns a Series index=dates so
    callers can align dates across tickers, or None if not enough data.
    """
    stock = Ticker(ticker)
    # https://yahooquery.dpguthrie.com/guide/ticker/historical/?query=xs#history how to format
    # hist is a dataframe with the columns: date, open, high, low, close, volume
    hist = stock.history(period="10y", interval="1d")
    if hist is None or hist.empty:
        return None
    # Smulti-symbol returns (symbol, date).
    if isinstance(hist.index, pd.MultiIndex):
        close_price = hist.xs(ticker, level=0)["adjclose"].dropna()
    else:
        close_price = hist["adjclose"].dropna()
    if len(close_price) < 2:
        return None
    # Normalize to UTC so get rid of never mix tz-aware/tz-naive or datetime/date error 
    close_price.index = pd.to_datetime(close_price.index, utc=True)
    return close_price 

def compare_returns(stock_ticker: str, sp_series: pd.Series):
    """
    Compare returns for one stock vs S&P 500 over the same period 
    Returns a dict with: ticker, stock_return, market_return, label.
    """
    stock_series = fetch_history_for_one_stock(stock_ticker)
    if stock_series is None or sp_series is None:
        return None
    common_dates = stock_series.index.intersection(sp_series.index).sort_values()
    if len(common_dates) < 2:
        return None
    first_date = common_dates[0]
    last_date = common_dates[-1]
    stock_price_first = stock_series.loc[first_date]
    stock_price_last = stock_series.loc[last_date]
    sp_price_first = sp_series.loc[first_date]
    sp_price_last = sp_series.loc[last_date]
    stock_return = (stock_price_last / stock_price_first) - 1.0
    sp_return = (sp_price_last / sp_price_first) - 1.0

    diff = stock_return - sp_return
    if diff > HOLD_BAND:
        label = "Good"
    elif diff < -HOLD_BAND:
        label = "Bad"
    else:
        label = "Hold"
    return {
        "ticker": stock_ticker,
        "stock_return": stock_return,
        "market_return": sp_return,
        "label": label,
    }


def _raw(v):
    """Extract raw numeric from yahooquery dict or return as-is."""
    return v.get("raw") if isinstance(v, dict) and "raw" in v else v


def _get_values_proxies_from_yahooquery(t, ticker: str, sector: str, industry: str, profile: dict) -> dict:
    """
    Using only yahooquery (summary_profile, major_holders, financial_data), compute:
    - values_flag_fossil, values_flag_defense, values_flag_detention_surveillance
    - governance_insider_pct, governance_institution_pct (major_holders)
    - risk_leverage_bucket (financial_data debtToEquity when available)
    """
    out = {
        "values_flag_fossil": False,
        "values_flag_defense": False,
        "values_flag_detention_surveillance": False,
        "governance_insider_pct": None,
        "governance_institution_pct": None,
        "risk_leverage_bucket": "unknown",
    }
    s = (sector or "").strip().lower()
    i = (industry or "").strip().lower()

    # Values flags from sector/industry keywords (yahooquery summary_profile; see https://yahooquery.dpguthrie.com/)
    fossil_kw = ("oil", "gas", "petroleum", "refining", "coal", "oil & gas", "integrated oil", "energy")
    if any(k in s or k in i for k in fossil_kw):
        out["values_flag_fossil"] = True
    defense_kw = ("aerospace", "defense", "military", "weapon", "armament")
    if any(k in i for k in defense_kw):
        out["values_flag_defense"] = True

    # Detention/surveillance from business summary (summaryProfile)
    if profile and isinstance(profile, dict):
        summary = (profile.get("longBusinessSummary") or profile.get("description") or "").strip().lower()
        det_surv_kw = (
            "detention", "private prison", "prison", "corrections", "incarceration",
            "surveillance", "ice ", "immigration and customs", "homeland security",
            "law enforcement", "government contracting",
        )
        if any(k in summary for k in det_surv_kw):
            out["values_flag_detention_surveillance"] = True

    # Governance: major_holders (majorHoldersBreakdown) — insiderPercent, institutionPercent
    try:
        mh = t.major_holders
        mh = mh.get(ticker) if isinstance(mh, dict) else None
        if mh and isinstance(mh, dict):
            for key, outkey in (("insiderPercent", "governance_insider_pct"), ("institutionPercent", "governance_institution_pct")):
                val = _raw(mh.get(key)) if mh.get(key) is not None else None
                if val is not None and val != "":
                    try:
                        v = float(val) if not isinstance(val, (int, float)) else val
                        if 0 <= v <= 100:
                            out[outkey] = v
                        elif 0 <= v <= 1:
                            out[outkey] = v * 100  # assume decimal form
                    except (TypeError, ValueError):
                        pass
    except Exception:
        pass

    # Risk: financial_data (debtToEquity for leverage bucket).
    # High leverage is used as an ESG proxy: research shows ESG ratings are associated with lower
    # corporate leverage (e.g. "Do ESG ratings inhibit corporate leverage?", SAMPJ 16(5), Emerald;
    # https://www.emerald.com/sampj/article-abstract/16/5/1269/1256182/Do-ESG-ratings-inhibit-corporate-leverage).
    try:
        fd = t.financial_data
        fd = fd.get(ticker) if isinstance(fd, dict) else None
        if fd and isinstance(fd, dict):
            d2e = _raw(fd.get("debtToEquity")) if fd.get("debtToEquity") is not None else None
            if d2e is not None:
                try:
                    val = float(d2e)
                    if val < 0.5:
                        out["risk_leverage_bucket"] = "low"
                    elif val < 1.5:
                        out["risk_leverage_bucket"] = "medium"
                    else:
                        out["risk_leverage_bucket"] = "high"
                except (TypeError, ValueError):
                    pass
    except Exception:
        pass

    return out


def get_features_for_ticker(ticker: str, verbose: bool = False) -> dict:
    """
    Get features for one ticker.
    Fetch beta, market cap, dividend, sector, earning surprise, ESG for one ticker.
    Returns a dict with keys like beta, market_cap_bucket, dividend_yield, sector, earning_surprise, ESG_scores.
    Set verbose=True to print values (e.g. when testing with AAPL).
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return None
    t = Ticker(ticker)
    try:
        sd = t.summary_detail
        sd = sd.get(ticker) if isinstance(sd, dict) else None
        beta = _raw(sd.get("beta")) if sd else None
        market_cap = _raw(sd.get("marketCap")) if sd else None
        dividend_yield = _raw(sd.get("dividendYield")) if sd else None
        # Step 5: categorize the market cap
        if market_cap is None or market_cap <= 0:
            market_cap_bucket = "unknown"
        elif market_cap >= LARGE_CAP:
            market_cap_bucket = "large"
        elif market_cap >= MID_CAP:
            market_cap_bucket = "mid"
        elif market_cap >= SMALL_CAP:
            market_cap_bucket = "small"
        else:
            market_cap_bucket = "micro"
        # Step 6: growth vs value
        if dividend_yield is None or dividend_yield <= 0 or dividend_yield < 0.01:
            growth_value = "growth"
        elif dividend_yield >= 0.02:
            growth_value = "value"
        else:
            growth_value = "blend"
        # Step 7: sector, industry
        profile = t.summary_profile
        profile = profile.get(ticker) if isinstance(profile, dict) else None
        sector = (profile.get("sector") or "").strip() if profile else ""
        industry = (profile.get("industry") or "").strip() if profile else ""
        # Values/governance/risk proxies from yahooquery (summary_profile, major_holders, financial_data)
        proxies = _get_values_proxies_from_yahooquery(t, ticker, sector, industry, profile)
        # Step 8: earnings surprise
        earning_surprise = "unknown"
        earnings = t.earnings
        earnings = earnings.get(ticker) if isinstance(earnings, dict) else None
        if earnings:
            quarterly = earnings.get("earningsChart", {}).get("quarterly", [])
            if quarterly:
                latest = quarterly[0]
                actual = _raw(latest.get("actual")) if latest else None
                estimate = _raw(latest.get("estimate")) if latest else None
                if actual is not None and estimate is not None:
                    if actual > estimate:
                        earning_surprise = "beat"
                    elif actual < estimate:
                        earning_surprise = "miss"
                    else:
                        earning_surprise = "in_line"
        # Step 9: ESG score (Sustainalytics risk: lower = more sustainable).
        # Yahoo/yahooquery often no longer exposes this; fallback to yesg when available.
        esg_score = None
        try:
            esg_data = t.esg_scores
            esg_data = esg_data.get(ticker) if isinstance(esg_data, dict) else None
            if esg_data and isinstance(esg_data, dict) and "totalEsg" in esg_data:
                val = esg_data.get("totalEsg")
                esg_score = _raw(val) if val is not None else None
        except Exception:
            pass
        if esg_score is None and _HAS_YESG:
            try:
                df = yesg.get_esg_short(ticker)
                if df is not None and not df.empty and "Total-Score" in df.columns:
                    raw = df["Total-Score"].iloc[0]
                    if pd.notna(raw):
                        esg_score = float(raw)
            except Exception:
                pass
        if verbose:
            print(f"--- Features for {ticker} ---")
            print(f"  beta:              {beta}")
            print(f"  market_cap:       {market_cap}")
            print(f"  market_cap_bucket: {market_cap_bucket}")
            print(f"  dividend_yield:   {dividend_yield}")
            print(f"  growth_value:     {growth_value}")
            print(f"  sector:           {sector or 'Unknown'}")
            print(f"  industry:         {industry or 'Unknown'}")
            print(f"  earning_surprise: {earning_surprise}")
            print(f"  esg_score:        {esg_score}")
            print(f"--- End features ---")
        return {
            "beta": beta,
            "market_cap_bucket": market_cap_bucket,
            "dividend_yield": dividend_yield,
            "sector": sector,
            "industry": industry,
            "earning_surprise": earning_surprise,
            "ESG_scores": esg_score,
            "growth_value": growth_value,
            **proxies,
        }
    except Exception:
        return None


def build_dataset(tickers=None):
    """
    Build dataset fast: fetch S&P once, then fetch stocks in chunks (one API call per chunk).
    Returns a DataFrame with columns: ticker, stock_return, market_return, label.
    """
    if tickers is None:
        tickers = TICKERS_FOR_DATASET

    # Fetch market once one API call for the whole run
    market_prices = fetch_history_for_one_stock(SP500_TICKER)
    if market_prices is None:
        print("Could not fetch S&P 500 history")
        return pd.DataFrame()
    market_prices.index = pd.to_datetime(market_prices.index, utc=True)

    rows = []
    chunks = [tickers[i : i + CHUNK_SIZE] for i in range(0, len(tickers), CHUNK_SIZE)]

    for c, chunk in enumerate(chunks):
        t = Ticker(chunk)
        hist = t.history(period="10y", interval="1d")
        if hist is None or hist.empty:
            continue
        if not isinstance(hist.index, pd.MultiIndex):
            continue

        for ticker in chunk:
            try:
                stock_prices = hist.xs(ticker, level=0)["adjclose"].dropna()
            except KeyError:
                continue
            if len(stock_prices) < 2:
                continue
            stock_prices.index = pd.to_datetime(stock_prices.index, utc=True)
            aligned_dates = stock_prices.index.intersection(market_prices.index).sort_values()
            if len(aligned_dates) < 2:
                continue
            first_date = aligned_dates[0]
            last_date = aligned_dates[-1]
            stock_price_first = stock_prices.loc[first_date]
            stock_price_last = stock_prices.loc[last_date]
            market_price_first = market_prices.loc[first_date]
            market_price_last = market_prices.loc[last_date]
            stock_return = (stock_price_last / stock_price_first) - 1.0
            market_return = (market_price_last / market_price_first) - 1.0
            diff = stock_return - market_return
            if diff > HOLD_BAND:
                label = "Good"
            elif diff < -HOLD_BAND:
                label = "Bad"
            else:
                label = "Hold"
            rows.append({
                "ticker": ticker,
                "stock_return": stock_return,
                "market_return": market_return,
                "label": label,
            })
        print(f"  Chunk {c + 1}/{len(chunks)} done, {len(rows)} rows so far")

    print(f"Dataset: {len(rows)} rows")
    return pd.DataFrame(rows)


def build_dataset_with_features(tickers=None, verbose_features: bool = False, use_cache: bool = True, force_rebuild: bool = False):
    """
    Build label dataset then add features per ticker (same encoding as for prediction).
    If use_cache=True and DATASET_CACHE_PATH exists and force_rebuild=False, load from cache.
    Otherwise build, then save to cache. Returns DataFrame with: ticker, stock_return, market_return,
    label, beta, market_cap_bucket, dividend_yield, growth_value, sector, industry, earning_surprise, ESG_scores.
    """
    cache_path = DATASET_CACHE_PATH.resolve()
    if use_cache and not force_rebuild:
        if cache_path.exists():
            try:
                out = pd.read_pickle(cache_path)
                print(f"Loaded dataset from cache: {len(out)} rows ({cache_path})")
                return out
            except Exception as e:
                print(f"Cache read failed ({e}), rebuilding dataset...")
        else:
            print(f"Cache not found at {cache_path}; building dataset (this may take a while)...")

    df = build_dataset(tickers=tickers)
    if df.empty:
        return df

    feature_rows = []
    for _, row in df.iterrows():
        ticker = row["ticker"]
        feats = get_features_for_ticker(ticker, verbose=verbose_features)
        if feats is None:
            continue
        feature_rows.append({
            **row.to_dict(),
            "beta": feats.get("beta"),
            "market_cap_bucket": feats.get("market_cap_bucket"),
            "dividend_yield": feats.get("dividend_yield"),
            "growth_value": feats.get("growth_value"),
            "sector": feats.get("sector") or "Unknown",
            "industry": feats.get("industry") or "Unknown",
            "earning_surprise": feats.get("earning_surprise"),
            "ESG_scores": feats.get("ESG_scores"),
            "values_flag_fossil": 1.0 if feats.get("values_flag_fossil") else 0.0,
            "values_flag_defense": 1.0 if feats.get("values_flag_defense") else 0.0,
            "values_flag_detention_surveillance": 1.0 if feats.get("values_flag_detention_surveillance") else 0.0,
            "governance_insider_pct": feats.get("governance_insider_pct"),
            "governance_institution_pct": feats.get("governance_institution_pct"),
            "risk_leverage_bucket": feats.get("risk_leverage_bucket") or "unknown",
        })
    out = pd.DataFrame(feature_rows)
    print(f"Dataset with features: {len(out)} rows (dropped {len(df) - len(out)} with missing features)")

    if use_cache:
        try:
            out.to_pickle(cache_path)
            print(f"Saved dataset to cache: {cache_path}")
        except Exception as e:
            print(f"Could not save cache: {e}")

    return out


# Columns used by the tree: numeric (fillna 0) + one-hot categorical. ESG proxies in tree for client=esg.
NUMERIC_FEATURES = [
    "beta", "dividend_yield", "ESG_scores",
    "values_flag_fossil", "values_flag_defense", "values_flag_detention_surveillance",
    "governance_insider_pct", "governance_institution_pct",
]
CATEGORICAL_FEATURES = ["market_cap_bucket", "growth_value", "sector", "earning_surprise", "risk_leverage_bucket"]
TREE_MAX_DEPTH = 4

# Label mapping: model predicts Good/Bad/Hold -> invest() returns buy/sell/hold.
LABEL_TO_ACTION = {"Good": "buy", "Bad": "sell", "Hold": "hold"}

# Module-level cache: (clf, encoders, feature_columns, label_encoder) after first train.
_MODEL_CACHE = None


def _encode_features(df: pd.DataFrame, fit_encoders: dict = None, columns_out: list = None):
    """
    Encode feature DataFrame for sklearn: numeric (fillna 0) + one-hot for categoricals.
    If fit_encoders is None, fit (training); else transform (prediction) using provided encoders.
    Returns (X DataFrame, encoders dict, feature_columns list).
    """
    encoders = fit_encoders if fit_encoders is not None else {}
    # Numeric: ensure columns exist (e.g. old cache may lack proxy columns), fill missing with 0
    numeric = df.reindex(columns=NUMERIC_FEATURES).fillna(0).astype(float)

    dummies_list = []
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        s = df[col].fillna("unknown").astype(str)
        if fit_encoders is None or col not in encoders:
            dummies = pd.get_dummies(s, prefix=col, drop_first=False)
            encoders[col] = list(dummies.columns)
        else:
            known = encoders[col]
            dummies = pd.get_dummies(s, prefix=col, drop_first=False)
            for c in known:
                if c not in dummies.columns:
                    dummies[c] = 0
            dummies = dummies.reindex(columns=known, fill_value=0)
        dummies_list.append(dummies)

    if not dummies_list:
        X = numeric
    else:
        X = pd.concat([numeric] + dummies_list, axis=1)

    if columns_out is not None:
        for c in columns_out:
            if c not in X.columns:
                X[c] = 0
        X = X.reindex(columns=columns_out, fill_value=0)

    return X, encoders, list(X.columns)


def train_decision_tree(df: pd.DataFrame):
    """
    Train a shallow decision tree on Good/Bad/Hold.
    df must have label + all feature columns (from build_dataset_with_features).
    Returns (fitted DecisionTreeClassifier, encoders dict, feature_columns list, LabelEncoder for y).
    """
    if df.empty or "label" not in df.columns:
        raise ValueError("DataFrame must have 'label' and feature columns")

    X, encoders, feature_columns = _encode_features(df, fit_encoders=None, columns_out=None)
    y = df["label"].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    clf = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, random_state=42)
    clf.fit(X, y_enc)

    return clf, encoders, feature_columns, le


def get_model(force_rebuild: bool = False, df: pd.DataFrame = None, use_dataset_cache: bool = True):
    """
    Train decision tree, cache and return (clf, encoders, feature_columns, le).
    If df is provided, use it; else build_dataset_with_features(use_cache=use_dataset_cache) so
    the dataset is loaded from disk when already built.
    Uses _MODEL_CACHE so we train once per process.
    """
    global _MODEL_CACHE
    if _MODEL_CACHE is not None and not force_rebuild:
        return _MODEL_CACHE

    if df is None:
        df = build_dataset_with_features(verbose_features=False, use_cache=use_dataset_cache, force_rebuild=False)
    if df.empty or len(df) < 10:
        raise ValueError("Dataset with features is empty or too small to train")

    clf, encoders, feature_columns, le = train_decision_tree(df)
    _MODEL_CACHE = (clf, encoders, feature_columns, le)
    return _MODEL_CACHE


def _features_to_row(feats: dict) -> dict:
    """Build a single-row dict matching training columns (numeric + categorical) from get_features_for_ticker output."""
    sector = (feats.get("sector") or "").strip() or "Unknown"
    return {
        "beta": feats.get("beta"),
        "dividend_yield": feats.get("dividend_yield"),
        "ESG_scores": feats.get("ESG_scores"),
        "market_cap_bucket": feats.get("market_cap_bucket") or "unknown",
        "growth_value": feats.get("growth_value") or "unknown",
        "sector": sector,
        "earning_surprise": feats.get("earning_surprise") or "unknown",
        "values_flag_fossil": 1.0 if feats.get("values_flag_fossil") else 0.0,
        "values_flag_defense": 1.0 if feats.get("values_flag_defense") else 0.0,
        "values_flag_detention_surveillance": 1.0 if feats.get("values_flag_detention_surveillance") else 0.0,
        "governance_insider_pct": feats.get("governance_insider_pct"),
        "governance_institution_pct": feats.get("governance_institution_pct"),
        "risk_leverage_bucket": feats.get("risk_leverage_bucket") or "unknown",
    }


def _sector_context(sector: str, cap: str, growth_value: str) -> str:
    """Short context string tailored to sector and size (not one size fits all)."""
    s = (sector or "").strip().lower()
    cap = (cap or "unknown").lower()
    gv = (growth_value or "unknown").lower()
    if "technology" in s or "tech" in s:
        return (
            f"As a {cap}-cap technology name with a {gv} profile, we weigh growth, competitive position, and earnings quality. "
        )
    if "financial" in s or "bank" in s or "financial services" in s:
        return (
            f"As a {cap}-cap financial with a {gv} profile, we weigh capital strength, dividend sustainability, and interest-rate sensitivity. "
        )
    if "healthcare" in s or "health" in s:
        return (
            f"As a {cap}-cap healthcare name with a {gv} profile, we weigh pipeline, regulatory risk, and pricing. "
        )
    if "consumer" in s:
        return (
            f"As a {cap}-cap consumer name with a {gv} profile, we weigh demand resilience and margin stability. "
        )
    if "energy" in s:
        return (
            f"As a {cap}-cap energy name with a {gv} profile, we weigh commodity exposure, capex discipline, and cash return. "
        )
    if "industrial" in s:
        return (
            f"As a {cap}-cap industrial with a {gv} profile, we weigh cyclicality and capital allocation. "
        )
    return f"As a {cap}-cap {sector or 'sector'} name with a {gv} profile, "


def _esg_proxy_narrative(sector: str, industry: str) -> str:
    """
    ESG-relevant story from sector/industry when no ESG score is available (Yale-style:
    divest from ICE, war, etc.—no score needed, just a coherent narrative).
    """
    s = (sector or "").strip().lower()
    i = (industry or "").strip().lower()
    if "aerospace" in i or "defense" in i or "military" in i or "weapon" in i:
        return "Defense and government contracting; some ESG mandates exclude weapons or military suppliers. "
    if "oil" in i or "gas" in i or "refining" in i or "coal" in i or "petroleum" in i:
        return "Carbon-intensive sector; fossil-fuel exposure may conflict with climate-focused mandates. "
    if "energy" in s:
        return "Energy sector; fossil-fuel and carbon footprint are often material for sustainability-focused investors. "
    if "technology" in s or "technology" in i:
        return "Technology sector; governance and data-privacy practices are often in focus for responsible investors. "
    if "financial" in s or "bank" in i or "capital market" in i:
        return "Financial sector; governance and lending practices (e.g. fossil-fuel financing) can be material for ESG. "
    if "healthcare" in s or "pharma" in i or "biotech" in i:
        return "Healthcare sector; access, pricing, and governance are common ESG themes. "
    if "consumer" in s or "retail" in i:
        return "Consumer sector; supply-chain and labor practices are often in focus for ESG. "
    if "industrial" in s:
        return "Industrials; environmental footprint and supply-chain sustainability are common considerations. "
    return "Sector-specific ESG considerations may apply; review sustainability criteria if relevant. "


def _explain(predicted_label: str, feats: dict) -> str:
    """Qualitative explanation tailored to sector, size, and ESG (no R² or p-values)."""
    action = LABEL_TO_ACTION.get(predicted_label, "hold")
    sector = feats.get("sector") or "Unknown"
    cap = feats.get("market_cap_bucket") or "unknown"
    growth_value = feats.get("growth_value") or "unknown"
    esg = feats.get("ESG_scores")
    earning = feats.get("earning_surprise") or "unknown"

    context = _sector_context(sector, cap, growth_value)

    if action == "buy":
        base = (
            f"Our analysis suggests a buy. {context}"
            "Historically, names with similar sector, size, and profile have tended to outperform the market. "
        )
    elif action == "sell":
        base = (
            f"Our analysis suggests a sell. {context}"
            "Historically, similar names have underperformed; we would reduce or avoid exposure. "
        )
    else:
        base = (
            f"Our analysis suggests a hold. {context}"
            "It has not clearly outperformed or underperformed in our framework; we would wait for a better entry or more clarity. "
        )

    # ESG: use score when available; otherwise proxy narrative from sector/industry (story without a number).
    if esg is not None and isinstance(esg, (int, float)):
        if esg < 25:
            base += f"ESG risk is low ({esg}), which may matter for sustainability-focused investors. "
        elif esg < 50:
            base += f"ESG risk is moderate ({esg}). "
        else:
            base += f"ESG risk is higher ({esg}); consider sustainability criteria if relevant. "
    else:
        base += _esg_proxy_narrative(sector, feats.get("industry") or "")

    # Values/governance/risk proxies: explain what each flag means and why it can matter (not just labels)
    v_fossil = feats.get("values_flag_fossil")
    v_defense = feats.get("values_flag_defense")
    v_det_surv = feats.get("values_flag_detention_surveillance")
    flag_parts = []
    if v_fossil:
        flag_parts.append(
            "The company has significant involvement in oil, gas, or coal; some investors consider climate and transition risk."
        )
    if v_defense:
        flag_parts.append(
            "The company derives meaningful revenue from defense or weapons; some investors apply ethical or norms-based screens."
        )
    if v_det_surv:
        flag_parts.append(
            "The company is linked to immigration detention or surveillance; some investors consider social and human-rights criteria."
        )
    if flag_parts:
        base += " ".join(flag_parts) + " "
    gov_ins = feats.get("governance_insider_pct")
    gov_inst = feats.get("governance_institution_pct")
    if gov_ins is not None or gov_inst is not None:
        g = []
        if gov_ins is not None:
            g.append(f"insider {gov_ins:.1f}%")
        if gov_inst is not None:
            g.append(f"institutions {gov_inst:.1f}%")
        base += f"Governance (ownership): {', '.join(g)}. "
    lev = feats.get("risk_leverage_bucket")
    if lev and lev != "unknown":
        if lev == "high":
            base += (
                "Leverage (debt relative to equity) is high: the company carries substantial debt, "
                "which can mean higher financial risk and less resilience in downturns. "
            )
        elif lev == "medium":
            base += "Leverage is moderate; debt levels are meaningful but not extreme. "
        else:
            base += "Leverage is relatively low; the company has less debt, which can support financial resilience. "

    if earning in ("beat", "miss"):
        base += f"Latest earnings {earning} expectations. "
    return base.strip()


def _explain_esg_only(action: str, feats: dict) -> str:
    """
    Explanation only from ESG and proxy factors (no generic "Our analysis suggests" or historical performance).
    Used when client='esg' so the recommendation is framed purely in terms of ESG portfolio fit.
    Explains what each flag and leverage level means and why it matters for ESG.
    High leverage as ESG proxy: see "Do ESG ratings inhibit corporate leverage?", SAMPJ 16(5), Emerald.
    """
    parts = [f"For an ESG portfolio we recommend {action}."]
    esg = feats.get("ESG_scores")
    sector = feats.get("sector") or "Unknown"
    industry = feats.get("industry") or ""

    if esg is not None and isinstance(esg, (int, float)):
        if esg < 25:
            parts.append(f"ESG risk is low ({esg}), which supports inclusion.")
        elif esg < 50:
            parts.append(f"ESG risk is moderate ({esg}).")
        else:
            parts.append(f"ESG risk is higher ({esg}), which weakens fit for a sustainability-focused portfolio.")
    else:
        parts.append(_esg_proxy_narrative(sector, industry).strip())

    # Explain what each values flag represents and why it matters for ESG
    v_fossil = feats.get("values_flag_fossil")
    v_defense = feats.get("values_flag_defense")
    v_det_surv = feats.get("values_flag_detention_surveillance")
    flag_explanations = []
    if v_fossil:
        flag_explanations.append(
            "Fossil-fuel exposure: the company has significant involvement in oil, gas, or coal; "
            "many ESG investors exclude or underweight fossil-fuel companies due to climate and transition risk."
        )
    if v_defense:
        flag_explanations.append(
            "Defense/aerospace: the company derives meaningful revenue from defense or weapons; "
            "some ESG mandates exclude defense contractors on ethical or norms-based grounds."
        )
    if v_det_surv:
        flag_explanations.append(
            "Detention/surveillance: the company is linked to immigration detention or surveillance; "
            "some investors exclude these on social and human-rights grounds (e.g. Yale-style divestment)."
        )
    if flag_explanations:
        parts.append(" ".join(flag_explanations))

    gov_ins = feats.get("governance_insider_pct")
    gov_inst = feats.get("governance_institution_pct")
    if gov_ins is not None or gov_inst is not None:
        g = []
        if gov_ins is not None:
            g.append(f"insider {gov_ins:.1f}%")
        if gov_inst is not None:
            g.append(f"institutions {gov_inst:.1f}%")
        parts.append(f"Governance (ownership): {', '.join(g)}.")

    # Explain what leverage (debt/equity) means and what "high" implies
    lev = feats.get("risk_leverage_bucket")
    if lev and lev != "unknown":
        if lev == "high":
            parts.append(
                "Leverage (debt relative to equity) is high: the company carries a lot of debt compared to equity, "
                "which means higher financial risk and less resilience in downturns; "
                "many ESG frameworks treat high leverage as a governance and risk concern, so we would not add for an ESG portfolio."
            )
        elif lev == "medium":
            parts.append(
                "Leverage (debt/equity) is moderate: debt levels are meaningful but not extreme; "
                "ESG investors often accept moderate leverage with other strong ESG factors."
            )
        else:
            parts.append(
                f"Leverage (debt/equity): {lev}; lower leverage is generally preferred from an ESG and resilience perspective."
            )

    # Rationale for the recommendation
    if action == "buy":
        parts.append("On balance, ESG and proxy criteria support inclusion in an ESG portfolio.")
    elif action == "hold":
        if v_fossil or v_defense or v_det_surv or lev == "high":
            parts.append(
                "Because of the values-based flags and/or high leverage described above, "
                "we would not add this stock to an ESG portfolio."
            )
        else:
            parts.append("ESG and proxy factors are neutral; we would wait for clearer ESG fit.")
    else:
        parts.append("ESG and proxy factors do not support inclusion in a sustainability-focused portfolio.")
    return " ".join(parts)


def _apply_client_evaluation(action: str, client, feats: dict) -> tuple:
    """
    Evaluate for inclusion in a portfolio. Income and growth are not in the decision tree, so no
    client-specific adjustment. ESG is in the tree via proxy features; action comes from the tree.
    Returns (final_action, adjustment_note); adjustment_note is only set when we add a client note.
    """
    # Only income/growth/esg are valid; ESG and portfolio logic are in the tree (proxy features), so no override
    return (action, None)


VALID_CLIENTS = ("income", "growth", "esg")

def invest(ticker: str, client=False):
    """
    Take a stock ticker symbol and return one of: "buy", "sell", or "hold", plus an explanation.

    - client=False (default): General recommendation. The model's buy/sell/hold is returned
      with a general explanation (sector, size, earnings, ESG narrative). No portfolio-specific
      evaluation or adjustment.

    - client="income" | "growth" | "esg": Evaluate for that one portfolio only. Income and growth
      are not in the tree, so action is the same as general. For client="esg", the tree uses ESG
      proxy features (flags, governance, leverage); explanation is ESG-focused.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return ("hold", "No ticker provided.")
    # Normalize client: only "income", "growth", "esg" (case-insensitive) are used; else treat as no client
    if isinstance(client, str) and client.lower() in VALID_CLIENTS:
        client = client.lower()
    elif client not in (None, False, "income", "growth", "esg"):
        client = False

    feats = get_features_for_ticker(ticker, verbose=False)
    if feats is None:
        return ("hold", "Insufficient data to analyze this ticker.")

    try:
        clf, encoders, feature_columns, le = get_model()
    except Exception as e:
        return ("hold", f"Model not available: {e}")

    # Action from decision tree for all clients (tree includes ESG proxy features for client=esg)
    row = _features_to_row(feats)
    df_one = pd.DataFrame([row])
    X, _, _ = _encode_features(df_one, fit_encoders=encoders, columns_out=feature_columns)
    pred_enc = clf.predict(X)[0]
    predicted_label = le.inverse_transform([pred_enc])[0]
    action = LABEL_TO_ACTION.get(predicted_label, "hold")
    action, adjustment_note = _apply_client_evaluation(action, client, feats)

    # Explain: for ESG client use only ESG/proxy reasoning; otherwise use generic explanation + client tail
    if client == "esg":
        explanation = _explain_esg_only(action, feats)
    else:
        label_for_explain = {"buy": "Good", "sell": "Bad", "hold": "Hold"}.get(action, "Hold")
        explanation = _explain(label_for_explain, feats)
        if adjustment_note:
            explanation += " " + adjustment_note

    return (action, explanation)



# --------------- main: build dataset, train tree, sample transcript ---------------
if __name__ == "__main__":
    # Load from cache if dataset_with_features.pkl exists; else build and save (use_cache=True)
    df = build_dataset_with_features(TICKERS_FOR_DATASET, verbose_features=False, use_cache=True, force_rebuild=False)
    if df.empty:
        print("No data. Exiting.")
    else:
        get_model(df=df)

        # Transcript: 5 random companies — 2 general (client=False), 1 income, 1 growth, 1 esg
        tickers = df["ticker"].unique().tolist()
        sample = random.sample(tickers, min(5, len(tickers)))
        client_specs = [False, False, "income", "growth", "esg"]
        for i, ticker in enumerate(sample):
            client = client_specs[i] if i < len(client_specs) else False
            if client is False:
                print(f"\ninvest({repr(ticker)})")
                action, explanation = invest(ticker)
            else:
                print(f"\ninvest({repr(ticker)}, client={repr(client)})")
                action, explanation = invest(ticker, client=client)
            print(f"  -> {action}")
            print(f"  Explanation: {explanation}")
        print()
