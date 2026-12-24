import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ============================================================
# VALUE BUY SYSTEM — INDIA v3.3
# Combined Value Recovery + Long-term Pullback + Deep Value
# Exact/curated ticker mapping only. Fuzzy matches are NEVER used
# for market-data downloads.
# ============================================================

st.set_page_config(page_title="Value Buy System | India v3.3", page_icon="📊", layout="wide")
st.title("📊 VALUE BUY SYSTEM — INDIA")
st.caption("Nifty 500 | Fundamental Quality | Valuation Screen | Combined Value-Buy Technical Engine")
st.info(
    "Version 3.3. Your original fundamental score is retained. Technical setups are now "
    "Value Recovery, Long-term Pullback and Deep Value. Stage Analysis is optional context only. "
    "Ticker mapping uses exact matches and verified aliases; uncertain names are never auto-mapped."
)

# ------------------------- Configuration -------------------------
QUALITY_THRESHOLD = 20
ALIAS_TO_SYMBOL = {
    # Shortened Screener.in labels -> NSE symbols. A mapping is accepted ONLY
    # when the symbol also exists in the uploaded Nifty 500 constituents file.
    "divi s lab": "DIVISLAB",
    "solar industries": "SOLARINDS",
    "billionbrains": "GROWW",
    "siemens ener ind": "ENRIN",
    "ge vernova t and d": "GVT&D",
    "multi comm exc": "MCX",
    "oracle fin serv": "OFSS",
    "navin fluo intl": "NAVINFLUOR",
    "anand rathi wea": "ANANDRATHI",
    "acutaas chemical": "ACUTAAS",
    "neuland labs": "NEULANDLAB",
    "himadri special": "HSCL",
    "international gemological": "IGIL",
    "shaily engineer": "SHAILY",
    "emmvee photovol": "EMMVEE",
    "quality power el": "QPOWER",
    "tips music": "TIPSMUSIC",
    "thyrocare tech": "THYROCARE",
    "sandur manganese": "SANDUMA",
    "timex group": "TIMEX",
    "kennametal india": "KENNAMET",
    "sparc": "SPARC",
    "borosil renew": "BORORENEW",
    "jamna auto inds": "JAMNAAUTO",
    "goldiam intl": "GOLDIAM",
    "yash highvoltage": "YASHHV",
    "marsons": "MARSONS",
    "uniparts india": "UNIPARTS",
    "cff fluid": "CFFFLUID",
    "macpower cnc": "MACPOWER",
    "menon bearings": "MENONBE",
    "titan biotech": "TITANBIO",
    "silver touch": "SILVERTUC",
    "pngs reva diamo": "PNGSREVA",
    "infobeans tech": "INFOBEAN",
    "accent microcell": "ACCENTMIC",
    "taal tech": "TAALTECH",
    "emkay tools": "EMKAYTOOLS",
    "jindal poly inve": "JPOLYINVST",
    "arrow greentech": "ARROWGREEN",
    "sahana systems": "SAHANA",
}

# ------------------------- General helpers -------------------------
def normalize_name(value):
    if pd.isna(value):
        return ""
    text = str(value).lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    stop_words = {
        "ltd", "limited", "the", "company", "co", "corporation",
        "corp", "private", "pvt", "inc", "incorporated"
    }
    return " ".join(word for word in text.split() if word not in stop_words)


def normalized_column_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, candidates):
    lookup = {normalized_column_name(col): col for col in df.columns}
    for candidate in candidates:
        key = normalized_column_name(candidate)
        if key in lookup:
            return lookup[key]
    return None


def read_csv_safely(uploaded_file):
    uploaded_file.seek(0)
    try:
        frame = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        frame = pd.read_csv(uploaded_file, encoding="latin-1")
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame


def build_mapping(screener_df, nifty_df):
    company_col = find_column(screener_df, ["Company", "Company Name", "Name"])
    nifty_company_col = find_column(nifty_df, ["Company Name", "Company", "Name"])
    symbol_col = find_column(nifty_df, ["Symbol", "Ticker", "NSE Symbol"])

    if company_col is None:
        raise ValueError("Screener CSV must contain a Company column.")
    if nifty_company_col is None or symbol_col is None:
        raise ValueError("Nifty 500 CSV must contain Company Name and Symbol columns.")

    nifty = nifty_df[[nifty_company_col, symbol_col]].copy()
    nifty[nifty_company_col] = nifty[nifty_company_col].astype(str).str.strip()
    nifty[symbol_col] = nifty[symbol_col].astype(str).str.strip().str.upper()
    nifty = nifty[
        nifty[nifty_company_col].ne("")
        & nifty[nifty_company_col].str.lower().ne("nan")
        & nifty[symbol_col].ne("")
        & nifty[symbol_col].str.lower().ne("nan")
    ].copy()
    nifty["__key"] = nifty[nifty_company_col].map(normalize_name)

    exact_lookup = {}
    symbol_lookup = {}
    for _, item in nifty.iterrows():
        exact_lookup.setdefault(item["__key"], item)
        symbol_lookup.setdefault(item[symbol_col], item[nifty_company_col])

    alias_lookup = {normalize_name(name): symbol for name, symbol in ALIAS_TO_SYMBOL.items()}
    rows = []
    for company in screener_df[company_col].fillna("").astype(str):
        key = normalize_name(company)
        matched_name = ""
        ticker = ""
        status = "No safe match"

        exact = exact_lookup.get(key)
        if key and exact is not None:
            matched_name = str(exact[nifty_company_col])
            ticker = f"{str(exact[symbol_col]).upper()}.NS"
            status = "Exact"
        elif key in alias_lookup:
            alias_symbol = alias_lookup[key]
            # The alias is accepted only if the symbol is in this uploaded Nifty file.
            if alias_symbol in symbol_lookup:
                matched_name = str(symbol_lookup[alias_symbol])
                ticker = f"{alias_symbol}.NS"
                status = "Verified alias"
            else:
                status = "Alias not present in Nifty file"

        rows.append({
            "Company": company,
            "Nifty 500 Match": matched_name,
            "Yahoo Ticker": ticker,
            "Mapping Status": status,
            "Auto Yahoo Ticker": ticker,
        })

    return pd.DataFrame(rows), company_col


def numeric_series(df, candidates):
    col = find_column(df, candidates)
    if col is None:
        return pd.Series(np.nan, index=df.index, dtype=float), None
    values = (
        df[col].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(values, errors="coerce"), col


def fundamental_quality(df):
    roce, roce_col = numeric_series(df, ["ROCE"])
    roe, roe_col = numeric_series(df, ["ROE"])
    profit, profit_col = numeric_series(df, ["Profit growth", "Profit Growth"])
    sales, sales_col = numeric_series(df, ["Sales growth", "Sales Growth"])
    debt, debt_col = numeric_series(df, ["Debt / Eq", "Debt Eq", "Debt to Equity"])
    promoter, promoter_col = numeric_series(df, ["Prom. Hold.", "Promoter Holding", "Promoter"])

    metrics = [roce, roe, profit, sales, debt, promoter]
    pass_conditions = [
        roce >= 15,
        roe >= 15,
        profit >= 10,
        sales >= 10,
        debt <= 0.5,
        promoter >= 40,
    ]
    score = pd.Series(0, index=df.index, dtype=int)
    coverage = pd.Series(0, index=df.index, dtype=int)
    for values, passed in zip(metrics, pass_conditions):
        known = values.notna()
        coverage += known.astype(int) * 5
        score += (known & passed.fillna(False)).astype(int) * 5

    detected = [col for col in [roce_col, roe_col, profit_col, sales_col, debt_col, promoter_col] if col]
    return score, coverage, detected


def add_watchlist_entry_plan(df, entry_band_pct=3.0, watch_proximity_pct=8.0):
    """Add transparent reference-zone and watchlist fields without changing signals.

    The nearest available 50-DMA or 200-DMA is used as a reference only.
    The +/- band is a planning aid, not a buy recommendation or a stop-loss.
    """
    out = df.copy()
    price_s = pd.to_numeric(out.get("Latest Price", pd.Series(np.nan, index=out.index)), errors="coerce")
    ma50_s = pd.to_numeric(out.get("50 DMA", pd.Series(np.nan, index=out.index)), errors="coerce")
    ma200_s = pd.to_numeric(out.get("200 DMA", pd.Series(np.nan, index=out.index)), errors="coerce")
    monthly_s = pd.to_numeric(out.get("Monthly RSI (14)", pd.Series(np.nan, index=out.index)), errors="coerce")

    out["Distance to 50 DMA (%)"] = (price_s / ma50_s - 1.0) * 100.0
    out["Distance to 200 DMA (%)"] = (price_s / ma200_s - 1.0) * 100.0
    out["Monthly RSI Zone"] = np.select(
        [monthly_s.between(38, 42, inclusive="both"), monthly_s.between(34, 46, inclusive="both"), monthly_s < 34, monthly_s > 46],
        ["Inside 38–42 target", "Near 38–42 target", "Below target zone", "Above target zone"],
        default="Unavailable",
    )
    out["Monthly RSI Gap to 38–42"] = np.where(
        monthly_s.isna(), np.nan,
        np.where(monthly_s < 38, 38 - monthly_s, np.where(monthly_s > 42, monthly_s - 42, 0.0)),
    )

    refs, ref_names, lows, highs, band_gaps, band_statuses, priorities, reasons = [], [], [], [], [], [], [], []
    priority_order = {"High": 0, "Medium": 1, "Watch": 2, "Monitor": 3}

    for idx in out.index:
        price = price_s.loc[idx]
        ma50 = ma50_s.loc[idx]
        ma200 = ma200_s.loc[idx]
        d50 = out.at[idx, "Distance to 50 DMA (%)"] if "Distance to 50 DMA (%)" in out.columns else np.nan
        d200 = out.at[idx, "Distance to 200 DMA (%)"] if "Distance to 200 DMA (%)" in out.columns else np.nan
        options = []
        if pd.notna(price) and price > 0:
            if pd.notna(ma50) and ma50 > 0:
                options.append((abs(price / ma50 - 1.0), "50 DMA", float(ma50)))
            if pd.notna(ma200) and ma200 > 0:
                options.append((abs(price / ma200 - 1.0), "200 DMA", float(ma200)))
        if options:
            _, ref_name, ref_value = min(options, key=lambda item: item[0])
            low = ref_value * (1.0 - entry_band_pct / 100.0)
            high = ref_value * (1.0 + entry_band_pct / 100.0)
            if low <= price <= high:
                band_gap = 0.0
                band_status = "Inside reference band"
            elif price > high:
                band_gap = (price / high - 1.0) * 100.0
                band_status = f"Above band by {band_gap:.1f}%"
            else:
                band_gap = (low / price - 1.0) * 100.0
                band_status = f"Below band by {band_gap:.1f}%"
        else:
            ref_name, ref_value, low, high, band_gap = "Unavailable", np.nan, np.nan, np.nan, np.nan
            band_status = "Reference unavailable"
        refs.append(ref_name)
        lows.append(low)
        highs.append(high)
        band_gaps.append(band_gap)
        band_statuses.append(band_status)

        signal = str(out.at[idx, "Signal Status"]) if "Signal Status" in out.columns else "No Setup"
        setups = str(out.at[idx, "Strategy Setups"]) if "Strategy Setups" in out.columns else ""
        developing = str(out.at[idx, "Developing Setups"]) if "Developing Setups" in out.columns else ""
        monthly = monthly_s.loc[idx]
        weekly_rising = bool(out.at[idx, "Weekly RSI Rising"]) if "Weekly RSI Rising" in out.columns and pd.notna(out.at[idx, "Weekly RSI Rising"]) else False
        reasons_here = []
        if signal == "Confirmed":
            reasons_here.append(f"Confirmed setup: {setups}")
        elif signal == "Developing":
            reasons_here.append(f"Developing setup: {developing}")
        if pd.notna(monthly) and 34 <= monthly <= 46:
            reasons_here.append("Monthly RSI near the 38–42 target band")
        if pd.notna(d50) and abs(float(d50)) <= watch_proximity_pct:
            reasons_here.append(f"Price within {watch_proximity_pct:.0f}% of 50 DMA")
        if pd.notna(d200) and abs(float(d200)) <= watch_proximity_pct:
            reasons_here.append(f"Price within {watch_proximity_pct:.0f}% of 200 DMA")
        if weekly_rising:
            reasons_here.append("Weekly RSI rising")
        if not reasons_here:
            reasons_here.append("No nearby watchlist trigger")
        reasons.append("; ".join(reasons_here))

        nearest_gap = min([abs(float(x)) for x in [d50, d200] if pd.notna(x)], default=np.inf)
        if signal == "Confirmed":
            priority = "High"
        elif signal == "Developing" or nearest_gap <= 5.0 or (pd.notna(monthly) and 34 <= monthly <= 46 and weekly_rising):
            priority = "Medium"
        elif nearest_gap <= watch_proximity_pct or (pd.notna(monthly) and 34 <= monthly <= 46) or weekly_rising:
            priority = "Watch"
        else:
            priority = "Monitor"
        priorities.append(priority)

    out["Nearest MA Reference"] = refs
    out["Reference Band Low"] = lows
    out["Reference Band High"] = highs
    out["Distance to Reference Band (%)"] = band_gaps
    out["Reference Band Status"] = band_statuses
    out["Watchlist Priority"] = priorities
    out["Watchlist Reason"] = reasons
    out["Watchlist Sort"] = out["Watchlist Priority"].map(priority_order).fillna(9)
    return out

# ------------------------- Technical indicators -------------------------
def calculate_rsi(series, length=14):
    series = pd.to_numeric(series, errors="coerce").dropna()
    if len(series) < length + 1:
        return pd.Series(dtype=float)
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)
    return rsi


def extract_history(downloaded, ticker):
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()
    try:
        if isinstance(downloaded.columns, pd.MultiIndex):
            levels = [downloaded.columns.get_level_values(i) for i in range(downloaded.columns.nlevels)]
            found = False
            hist = pd.DataFrame()
            for level_no, level_values in enumerate(levels):
                if ticker in level_values:
                    hist = downloaded.xs(ticker, axis=1, level=level_no, drop_level=True)
                    found = True
                    break
            if not found:
                return pd.DataFrame()
        else:
            hist = downloaded.copy()
        hist = hist.copy()
        hist.columns = [str(col) for col in hist.columns]
        hist = hist.loc[:, ~pd.Index(hist.columns).duplicated()]
        if "Close" not in hist.columns:
            return pd.DataFrame()
        return hist.dropna(subset=["Close"]).sort_index()
    except Exception:
        return pd.DataFrame()


def _last_completed_week_end(india_today):
    """Return the latest Friday that is certainly a completed trading week.

    During Monday-Friday, the current calendar week is deliberately excluded.
    On Saturday/Sunday, the week ending on the immediately preceding Friday is
    considered complete. This avoids using a still-forming Friday candle.
    """
    weekday = india_today.weekday()  # Monday=0 ... Sunday=6
    days_back = weekday + 3 if weekday <= 4 else weekday - 4
    return india_today - timedelta(days=days_back)


def technical_metrics(hist, monthly_rsi_low, monthly_rsi_high, weekly_rsi_value):
    if hist.empty or "Close" not in hist.columns:
        return {"Data Status": "No Yahoo data"}

    hist = hist.copy().sort_index()
    close = pd.to_numeric(hist["Close"], errors="coerce").dropna()
    if close.empty:
        return {"Data Status": "No closing prices"}

    # Daily measures intentionally use the latest available daily close.
    result = {"Data Status": "OK", "Latest Price": float(close.iloc[-1])}
    result["20 DMA"] = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else np.nan
    result["50 DMA"] = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else np.nan
    result["200 DMA"] = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else np.nan
    result["52W High"] = float(close.tail(252).max()) if len(close) >= 20 else np.nan
    result["52W Low"] = float(close.tail(252).min()) if len(close) >= 20 else np.nan
    result["1D Change (%)"] = float((close.iloc[-1] / close.iloc[-2] - 1) * 100) if len(close) > 1 else np.nan

    # Use India calendar dates regardless of the hosting server's timezone.
    india_today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    last_week_end = _last_completed_week_end(india_today)
    current_month_start = india_today.replace(day=1)

    # Build weekly OHLC, then discard the current/incomplete week.
    available_ohlc = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in hist.columns]
    weekly_aggregation = {"Close": "last"}
    if "Open" in available_ohlc:
        weekly_aggregation["Open"] = "first"
    if "High" in available_ohlc:
        weekly_aggregation["High"] = "max"
    if "Low" in available_ohlc:
        weekly_aggregation["Low"] = "min"
    if "Volume" in available_ohlc:
        weekly_aggregation["Volume"] = "sum"

    weekly_all = hist[available_ohlc].resample("W-FRI").agg(weekly_aggregation).dropna(subset=["Close"])
    weekly = weekly_all.loc[[idx.date() <= last_week_end for idx in weekly_all.index]]
    weekly_close = weekly["Close"].dropna()
    weekly_rsi_series = calculate_rsi(weekly_close, 14)

    if len(weekly_rsi_series) >= 2:
        current_wrsi = float(weekly_rsi_series.iloc[-1])
        previous_wrsi = float(weekly_rsi_series.iloc[-2])
    else:
        current_wrsi = np.nan
        previous_wrsi = np.nan
    weekly_rising = bool(
        pd.notna(current_wrsi)
        and pd.notna(previous_wrsi)
        and current_wrsi > previous_wrsi
    )

    bullish_week = False
    breakout_week = False
    if len(weekly) >= 2 and "Open" in weekly.columns and "High" in weekly.columns:
        latest_week = weekly.iloc[-1]
        previous_week = weekly.iloc[-2]
        bullish_week = bool(
            pd.notna(latest_week.get("Open"))
            and latest_week["Close"] > latest_week["Open"]
            and latest_week["Close"] > previous_week["Close"]
        )
        breakout_week = bool(latest_week["Close"] > previous_week["High"])

    # Monthly RSI uses only completed calendar months. The current month is
    # intentionally excluded until its month-end has passed.
    monthly_all = close.resample(pd.offsets.MonthEnd()).last().dropna()
    monthly_close = monthly_all.loc[[idx.date() < current_month_start for idx in monthly_all.index]]
    monthly_rsi_series = calculate_rsi(monthly_close, 14)
    current_mrsi = float(monthly_rsi_series.iloc[-1]) if len(monthly_rsi_series) >= 1 else np.nan

    result["Weekly RSI (14)"] = current_wrsi
    result["Previous Weekly RSI"] = previous_wrsi
    result["Weekly RSI Rising"] = weekly_rising
    result["Monthly RSI (14)"] = current_mrsi
    result["Bullish Weekly Candle"] = bullish_week
    result["Weekly Reversal Breakout"] = breakout_week
    result["Last Completed Week"] = weekly.index[-1].date().isoformat() if not weekly.empty else "N/A"
    result["Last Completed Month"] = monthly_close.index[-1].date().isoformat() if not monthly_close.empty else "N/A"
    if pd.notna(current_wrsi) and pd.notna(previous_wrsi):
        weekly_rsi_status = "OK"
    elif pd.notna(current_wrsi):
        weekly_rsi_status = "RSI available; prior RSI needed to assess rising"
    else:
        weekly_rsi_status = f"Insufficient completed weeks ({len(weekly_close)}/15 required)"
    result["Weekly RSI Status"] = weekly_rsi_status
    result["Monthly RSI Status"] = "OK" if pd.notna(current_mrsi) else f"Insufficient completed months ({len(monthly_close)}/15 required)"

    ma20 = result["20 DMA"]
    ma50 = result["50 DMA"]
    ma200 = result["200 DMA"]
    price = result["Latest Price"]
    ma20_prior = float(close.rolling(20).mean().iloc[-2]) if len(close) >= 21 else np.nan

    if all(pd.notna(x) for x in [ma20, ma50, ma200]):
        if ma20 > ma50 > ma200:
            alignment = "Bullish (20 > 50 > 200)"
        elif ma200 > ma50 > ma20:
            alignment = "Bearish (200 > 50 > 20)"
        else:
            alignment = "Mixed"
    else:
        alignment = "Insufficient MA history"
    result["MA Alignment"] = alignment

    # A. Value Recovery: all core conditions must pass on completed monthly
    # and weekly bars. A bullish weekly candle is the final confirmation.
    ma_recovery = False
    if pd.notna(ma50):
        near_50_recovery = price >= ma50 * 0.95
        rising_20 = pd.notna(ma20) and pd.notna(ma20_prior) and ma20 > ma20_prior and price > ma20
        ma_recovery = bool(near_50_recovery or rising_20)
    value_recovery_core = bool(
        pd.notna(current_mrsi)
        and monthly_rsi_low <= current_mrsi <= monthly_rsi_high
        and pd.notna(current_wrsi)
        and current_wrsi > weekly_rsi_value
        and weekly_rising
        and ma_recovery
    )
    value_recovery = bool(value_recovery_core and bullish_week)
    value_recovery_developing = bool(value_recovery_core and not bullish_week)

    # B. Long-term Pullback: preserve the established rules. If the bullish
    # MA structure and pullback zone exist but weekly RSI has not stabilised,
    # label it Developing rather than Confirmed.
    near_50 = bool(pd.notna(ma50) and abs(price / ma50 - 1) <= 0.03)
    near_200 = bool(pd.notna(ma200) and ma200 * 0.97 <= price <= ma200 * 1.08)
    pullback_structure = bool(
        alignment == "Bullish (20 > 50 > 200)" and (near_50 or near_200)
    )
    weekly_stable = bool(
        pd.notna(current_wrsi)
        and pd.notna(previous_wrsi)
        and current_wrsi >= previous_wrsi - 2
    )
    long_term_pullback = bool(pullback_structure and weekly_stable)
    long_term_pullback_developing = bool(
        pullback_structure and not weekly_stable and pd.notna(current_wrsi) and pd.notna(previous_wrsi)
    )

    # C. Deep Value: bearish MA stack + RSI recovery + bullish completed week;
    # the close above the previous week's high is the final confirmation.
    deep_value_core = bool(
        alignment == "Bearish (200 > 50 > 20)"
        and pd.notna(current_mrsi)
        and monthly_rsi_low <= current_mrsi <= monthly_rsi_high
        and pd.notna(current_wrsi)
        and current_wrsi > 45
        and weekly_rising
        and bullish_week
    )
    deep_value = bool(deep_value_core and breakout_week)
    deep_value_developing = bool(deep_value_core and not breakout_week)

    setups = []
    if value_recovery:
        setups.append("Value Recovery")
    if long_term_pullback:
        setups.append("Long-term Pullback")
    if deep_value:
        setups.append("Deep Value (higher risk)")

    developing_setups = []
    if value_recovery_developing:
        developing_setups.append("Value Recovery")
    if long_term_pullback_developing:
        developing_setups.append("Long-term Pullback")
    if deep_value_developing:
        developing_setups.append("Deep Value")

    if setups:
        signal_status = "Confirmed"
    elif developing_setups:
        signal_status = "Developing"
    else:
        signal_status = "No Setup"

    result["Strategy Setups"] = ", ".join(setups) if setups else "No technical setup"
    result["Developing Setups"] = ", ".join(developing_setups) if developing_setups else "None"
    result["Signal Status"] = signal_status
    result["Technical Setup Found"] = bool(setups)

    # Optional 30-week stage context uses only completed weekly closes.
    if len(weekly_close) >= 35:
        sma30w = weekly_close.rolling(30).mean()
        now_sma = sma30w.iloc[-1]
        earlier_sma = sma30w.iloc[-5]
        if pd.notna(now_sma) and pd.notna(earlier_sma):
            if weekly_close.iloc[-1] > now_sma and now_sma > earlier_sma:
                stage_context = "Stage 2"
            elif weekly_close.iloc[-1] < now_sma and now_sma < earlier_sma:
                stage_context = "Stage 4"
            elif weekly_close.iloc[-1] < now_sma and now_sma >= earlier_sma:
                stage_context = "Stage 1"
            else:
                stage_context = "Stage 3"
        else:
            stage_context = "Insufficient data"
    else:
        stage_context = "Insufficient data"
    result["Optional Stage Context"] = stage_context
    return result

def download_prices(tickers):
    return yf.download(
        tickers=tickers,
        period="3y",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
        timeout=30,
    )

# ------------------------- User controls -------------------------
st.sidebar.header("System Settings")
sip_budget = st.sidebar.number_input(
    "Monthly direct-stock SIP budget (₹)", min_value=0, value=10000, step=500
)
st.sidebar.caption("Planning budget only. The dashboard does not force an investment.")
st.sidebar.subheader("Technical thresholds")
monthly_rsi_low = st.sidebar.number_input("Monthly RSI lower bound", min_value=1.0, max_value=99.0, value=38.0, step=1.0)
monthly_rsi_high = st.sidebar.number_input("Monthly RSI upper bound", min_value=1.0, max_value=99.0, value=42.0, step=1.0)
weekly_rsi_min = st.sidebar.number_input("Weekly RSI minimum — Value Recovery", min_value=1.0, max_value=99.0, value=48.0, step=1.0)
st.sidebar.subheader("Watchlist & entry planner")
entry_band_pct = st.sidebar.number_input("MA reference band (+/- %)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
watch_proximity_pct = st.sidebar.number_input("Watchlist MA proximity (%)", min_value=3.0, max_value=20.0, value=8.0, step=1.0)
st.sidebar.caption("These settings only flag proximity to moving averages. They do not change the three strategy rules.")

screener_file = st.file_uploader("1. Upload Screener.in CSV", type=["csv"], key="v3_screener")
nifty_file = st.file_uploader("2. Upload Nifty 500 constituents CSV", type=["csv"], key="v3_nifty")

if monthly_rsi_low >= monthly_rsi_high:
    st.error("Monthly RSI lower bound must be smaller than the upper bound.")
    st.stop()

if screener_file is None or nifty_file is None:
    st.markdown("### Start here")
    st.write("Upload your Screener.in export and the Nifty 500 constituents CSV. The app will map only exact or verified company matches.")
    st.stop()

# ------------------------- Load files and map tickers -------------------------
try:
    screener = read_csv_safely(screener_file).dropna(how="all").reset_index(drop=True)
    nifty = read_csv_safely(nifty_file).dropna(how="all").reset_index(drop=True)
    company_col = find_column(screener, ["Company", "Company Name", "Name"])
    if company_col is None:
        raise ValueError("Could not find the Company column in your Screener CSV.")

    # Remove blank company rows and repeated header rows before mapping.
    # Earlier builds treated blank company names as 'No safe match', inflating the count.
    screener[company_col] = screener[company_col].astype("string").str.strip()
    valid_company = (
        screener[company_col].notna()
        & screener[company_col].ne("")
        & screener[company_col].str.lower().ne("company")
    )
    screener = screener.loc[valid_company].reset_index(drop=True)
    mapping, company_col = build_mapping(screener, nifty)
except Exception as exc:
    st.error(f"CSV reading / ticker mapping error: {exc}")
    st.stop()

st.success(f"Loaded {len(screener)} Screener.in rows and {len(nifty)} Nifty 500 rows.")
st.subheader("1. Ticker mapping — safe matches only")
st.caption(
    "Exact and verified-alias matches are prefilled. Uncertain names stay blank. "
    "You may enter a ticker manually only after checking that it belongs to the same company."
)
show_mapping = mapping[["Company", "Nifty 500 Match", "Yahoo Ticker", "Mapping Status"]].copy()
edited_mapping = st.data_editor(
    show_mapping,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Company": st.column_config.TextColumn(disabled=True),
        "Nifty 500 Match": st.column_config.TextColumn(disabled=True),
        "Yahoo Ticker": st.column_config.TextColumn("Yahoo Ticker (editable)"),
        "Mapping Status": st.column_config.TextColumn(disabled=True),
    },
    disabled=["Company", "Nifty 500 Match", "Mapping Status"],
    key="v3_mapping_editor",
)

# Detect manual changes to the proposed ticker. These are user-entered overrides.
manual_tickers = []
for idx, value in enumerate(edited_mapping["Yahoo Ticker"].tolist()):
    ticker = str(value).strip().upper()
    if ticker and ticker.lower() != "nan":
        if not ticker.endswith(".NS") and not ticker.startswith("^"):
            ticker = ticker + ".NS"
        manual_tickers.append(ticker)

mapped_count = len(manual_tickers)
exact_count = int((mapping["Mapping Status"] == "Exact").sum())
alias_count = int((mapping["Mapping Status"] == "Verified alias").sum())
no_safe_count = int((mapping["Mapping Status"] == "No safe match").sum())
alias_missing_count = int((mapping["Mapping Status"] == "Alias not present in Nifty file").sum())
not_mapped_count = int(mapping["Yahoo Ticker"].eq("").sum())
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Screener companies", len(screener))
c2.metric("Exact matches", exact_count)
c3.metric("Verified aliases", alias_count)
c4.metric("No safe match", no_safe_count)
c5.metric("Alias absent from Nifty file", alias_missing_count)
st.caption(f"Tickers selected for download: {mapped_count}. Total unmatched: {not_mapped_count}. Manually entered tickers are the user's responsibility to verify.")

# Export the full mapping review so unresolved names can be checked without screenshots.
mapping_export = mapping[["Company", "Nifty 500 Match", "Yahoo Ticker", "Mapping Status"]].to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Download ticker mapping review (CSV)",
    data=mapping_export,
    file_name="value_buy_system_v3_ticker_mapping_review.csv",
    mime="text/csv",
)

# ------------------------- Run screening -------------------------
if st.button("Fetch market data and run VALUE BUY SYSTEM v3.3", type="primary", disabled=(mapped_count == 0)):
    with st.spinner("Downloading up to 3 years of daily price history from Yahoo Finance..."):
        try:
            unique_tickers = list(dict.fromkeys(manual_tickers))
            downloaded = download_prices(unique_tickers)
        except Exception as exc:
            st.error(f"Yahoo Finance download failed: {exc}")
            st.stop()

        try:
            benchmark_data = yf.download(
                tickers="^NSEI", period="3y", interval="1d", auto_adjust=True,
                progress=False, threads=False, timeout=30
            )
            if isinstance(benchmark_data.columns, pd.MultiIndex):
                benchmark_hist = benchmark_data.xs("^NSEI", axis=1, level=-1) if "^NSEI" in benchmark_data.columns.get_level_values(-1) else benchmark_data
            else:
                benchmark_hist = benchmark_data
            benchmark_close = benchmark_hist["Close"].dropna() if not benchmark_hist.empty and "Close" in benchmark_hist else pd.Series(dtype=float)
        except Exception:
            benchmark_close = pd.Series(dtype=float)

        market_rows = []
        for idx, ticker in enumerate(edited_mapping["Yahoo Ticker"].tolist()):
            ticker = str(ticker).strip().upper()
            if not ticker or ticker.lower() == "nan":
                market_rows.append({"Yahoo Ticker": "", "Data Status": "No safe ticker mapping"})
                continue
            if not ticker.endswith(".NS") and not ticker.startswith("^"):
                ticker += ".NS"
            hist = extract_history(downloaded, ticker)
            if hist.empty:
                market_rows.append({"Yahoo Ticker": ticker, "Data Status": "No Yahoo data — verify ticker"})
                continue

            metrics = technical_metrics(hist, monthly_rsi_low, monthly_rsi_high, weekly_rsi_min)
            close = hist["Close"].dropna()
            six_month_rs = np.nan
            if len(close) >= 126 and len(benchmark_close) >= 126:
                stock_return = close.iloc[-1] / close.iloc[-126] - 1
                market_return = benchmark_close.iloc[-1] / benchmark_close.iloc[-126] - 1
                six_month_rs = float((stock_return - market_return) * 100)
            metrics["6M RS vs Nifty (%)"] = six_month_rs
            metrics["Yahoo Ticker"] = ticker
            market_rows.append(metrics)

    market = pd.DataFrame(market_rows)
    result = screener.reset_index(drop=True).copy()
    # Use positional alignment so duplicate company labels cannot cross-link tickers.
    for col in market.columns:
        result[col] = market[col].values

    quality_score, quality_coverage, detected_cols = fundamental_quality(result)
    result["Quality Score / 30"] = quality_score
    result["Quality Data Coverage / 30"] = quality_coverage
    result["Fundamental Data Complete"] = quality_coverage.eq(30)

    peg, peg_col = numeric_series(result, ["PEG"])
    pe, pe_col = numeric_series(result, ["P/E", "PE"])
    result["PEG"] = peg
    result["P/E"] = pe
    result["Valuation Check"] = np.select(
        [peg.notna() & (peg > 0) & (peg <= 1.5), peg.notna() & (peg > 1.5), peg.notna() & (peg <= 0)],
        ["PEG ≤ 1.5 (screen only)", "PEG above 1.5 — review", "PEG invalid / negative"],
        default="PEG unavailable — review",
    )
    result["PEG Screen Passed"] = peg.notna() & (peg > 0) & (peg <= 1.5)

    def category(row):
        if row.get("Data Status") != "OK":
            return "Insufficient market data"
        if not bool(row.get("Technical Setup Found", False)):
            if row.get("Signal Status") == "Developing":
                return "Watchlist — setup developing"
            return "Watchlist — no technical setup"
        if row.get("Quality Score / 30", 0) < QUALITY_THRESHOLD:
            return "Setup found — quality score below 20"
        if not bool(row.get("Fundamental Data Complete", False)):
            return "Setup found — fundamental data incomplete"
        if not bool(row.get("PEG Screen Passed", False)):
            return "Setup found — valuation review"
        return "Research candidate — manual review"

    result["System Category"] = result.apply(category, axis=1)
    result = add_watchlist_entry_plan(result, entry_band_pct, watch_proximity_pct)
    st.session_state["vbs_v3_result"] = result
    st.session_state["vbs_v3_sip"] = int(sip_budget)
    st.session_state["vbs_v3_detected_cols"] = detected_cols
    st.session_state["vbs_v3_peg_col"] = peg_col
    st.session_state["vbs_v3_pe_col"] = pe_col

# ------------------------- Results -------------------------
if "vbs_v3_result" in st.session_state:
    result = st.session_state["vbs_v3_result"].copy()
    # Recalculate only the planner's reference bands when sidebar settings change;
    # the underlying technical signals and their thresholds remain unchanged.
    result = add_watchlist_entry_plan(result, entry_band_pct, watch_proximity_pct)
    st.divider()
    st.subheader("2. VALUE BUY SYSTEM v3.3 — dashboard summary")
    total = len(result)
    recovery_count = int(result["Strategy Setups"].astype(str).str.contains("Value Recovery", regex=False).sum())
    pullback_count = int(result["Strategy Setups"].astype(str).str.contains("Long-term Pullback", regex=False).sum())
    deep_count = int(result["Strategy Setups"].astype(str).str.contains("Deep Value", regex=False).sum())
    developing_count = int((result["Signal Status"] == "Developing").sum())
    candidate_count = int((result["System Category"] == "Research candidate — manual review").sum())
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Companies analysed", total)
    m2.metric("Value Recovery", recovery_count)
    m3.metric("Long-term Pullback", pullback_count)
    m4.metric("Deep Value", deep_count)
    m5.metric("Developing", developing_count)
    m6.metric("Research candidates", candidate_count)

    st.subheader("3. Screening results")
    preferred_columns = [
        "Company", "Yahoo Ticker", "Latest Price", "1D Change (%)",
        "Quality Score / 30", "Quality Data Coverage / 30", "PEG", "P/E", "Valuation Check",
        "Monthly RSI (14)", "Monthly RSI Status", "Last Completed Month",
        "Weekly RSI (14)", "Weekly RSI Status", "Last Completed Week", "Weekly RSI Rising",
        "20 DMA", "50 DMA", "200 DMA", "MA Alignment", "Bullish Weekly Candle",
        "Weekly Reversal Breakout", "Strategy Setups", "Developing Setups", "Signal Status",
        "Optional Stage Context", "6M RS vs Nifty (%)", "System Category", "Data Status",
    ]
    display_columns = [col for col in preferred_columns if col in result.columns]
    sort_columns = [col for col in ["Quality Score / 30", "6M RS vs Nifty (%)"] if col in result.columns]
    if sort_columns:
        result_view = result.sort_values(sort_columns, ascending=[False] * len(sort_columns), na_position="last")
    else:
        result_view = result
    st.dataframe(result_view[display_columns], use_container_width=True, hide_index=True)

    st.subheader("4. Value Buy Watchlist & Entry Planner")
    st.caption(
        f"The planner uses the nearest available 50-DMA or 200-DMA as a reference, with a +/- {entry_band_pct:.1f}% band. "
        f"Stocks within {watch_proximity_pct:.1f}% of either moving average, near the Monthly RSI 38–42 zone, or showing improving weekly RSI are highlighted. "
        "These are monitoring zones only—not buy signals, stop-losses or price targets."
    )
    market_watch = result[result.get("Data Status", pd.Series(index=result.index, dtype=str)).eq("OK")].copy()
    priority_counts = market_watch["Watchlist Priority"].value_counts() if not market_watch.empty else pd.Series(dtype=int)
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("High priority", int(priority_counts.get("High", 0)))
    w2.metric("Medium priority", int(priority_counts.get("Medium", 0)))
    w3.metric("Watch", int(priority_counts.get("Watch", 0)))
    w4.metric("Monitor", int(priority_counts.get("Monitor", 0)))
    watch_columns = [
        "Company", "Yahoo Ticker", "Latest Price", "Quality Score / 30", "PEG",
        "Monthly RSI (14)", "Monthly RSI Zone", "Weekly RSI (14)", "Weekly RSI Rising",
        "Nearest MA Reference", "Distance to 50 DMA (%)", "Distance to 200 DMA (%)",
        "Reference Band Low", "Reference Band High", "Distance to Reference Band (%)",
        "Reference Band Status", "Watchlist Priority", "Watchlist Reason", "System Category",
    ]
    watch_columns = [col for col in watch_columns if col in market_watch.columns]
    if not market_watch.empty:
        market_watch = market_watch.sort_values(
            ["Watchlist Sort", "Distance to Reference Band (%)", "Quality Score / 30"],
            ascending=[True, True, False], na_position="last",
        )
        st.dataframe(market_watch[watch_columns], use_container_width=True, hide_index=True)
        watch_export = market_watch[watch_columns].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download Value Buy Watchlist & Entry Planner (CSV)",
            data=watch_export,
            file_name="value_buy_v3_3_watchlist_entry_planner.csv",
            mime="text/csv",
        )
    else:
        st.info("No companies currently have usable market data for the watchlist. Check ticker mappings and Yahoo data status.")

    with st.expander("How the Watchlist & Entry Planner works"):
        st.markdown(
            "**High:** A confirmed technical setup exists; fundamental and valuation checks still apply.\n\n"
            "**Medium:** A setup is developing, price is within 5% of a 50-DMA/200-DMA, or Monthly RSI is near 38–42 while Weekly RSI is rising.\n\n"
            "**Watch:** Price is within the selected MA proximity setting, Monthly RSI is near 38–42, or Weekly RSI is rising.\n\n"
            "**Monitor:** No current watchlist trigger.\n\n"
            "The reference band is calculated around the nearer available 50-DMA or 200-DMA. It is a chart-review reference only; it is not an automatic entry, stop-loss or target."
        )

    with st.expander("Strategy rules used in this version"):
        st.markdown(
            "**Value Recovery:** Monthly RSI 38–42; weekly RSI above the selected threshold (default 48) and rising; "
            "bullish weekly candle; price recovering towards the 50-DMA or rising above a rising 20-DMA.\n\n"
            "**Long-term Pullback:** 20-DMA > 50-DMA > 200-DMA; price within 3% of the 50-DMA or in a controlled zone "
            "around the 200-DMA; weekly RSI stabilising. Monthly RSI above 40 is supportive context, not a hard filter.\n\n"
            "**Deep Value:** 200-DMA > 50-DMA > 20-DMA; Monthly RSI 38–42; weekly RSI above 45 and rising; "
            "bullish weekly candle plus a close above the prior week's high. This is a higher-risk setup.\n\n"
            "The 30-week Stage label is optional context only. RSI and weekly candle confirmation use completed periods: "
            "the current calendar week and current calendar month are excluded. A Developing label means the core structure "
            "is present but its final weekly confirmation is still missing. These are screening definitions for this dashboard, "
            "not a claim that they are the official rules of any third party."
        )

    st.subheader("5. Monthly SIP planning")
    budget = int(st.session_state.get("vbs_v3_sip", 10000))
    candidates = result[result["System Category"] == "Research candidate — manual review"].copy()
    if budget <= 0 or candidates.empty:
        st.write(
            "No stocks currently pass all technical, fundamental-coverage and PEG screening conditions, "
            "or the planning budget is zero. The system leaves the budget unallocated rather than forcing a purchase."
        )
    else:
        candidates = candidates.sort_values(["Quality Score / 30", "6M RS vs Nifty (%)"], ascending=[False, False], na_position="last")
        candidates["Illustrative Monthly Amount (₹)"] = (budget / len(candidates)).round(0).astype(int)
        difference = budget - int(candidates["Illustrative Monthly Amount (₹)"].sum())
        if difference:
            candidates.iloc[0, candidates.columns.get_loc("Illustrative Monthly Amount (₹)")] += difference
        st.caption("Equal-split illustration only. Review business quality, valuation, liquidity, entry price and risk before investing.")
        st.dataframe(
            candidates[["Company", "Yahoo Ticker", "Strategy Setups", "Quality Score / 30", "PEG", "Illustrative Monthly Amount (₹)"]],
            use_container_width=True,
            hide_index=True,
        )
        st.metric("Illustrative budget allocated", f"₹{budget:,.0f}")

    st.subheader("6. Data coverage and limitations")
    detected = st.session_state.get("vbs_v3_detected_cols", [])
    st.write("Fundamental fields detected: " + (", ".join(detected) if detected else "None recognised — check Screener CSV column headings."))
    st.warning(
        "Version 3.3 uses completed weekly and monthly candles for RSI and weekly confirmation; daily moving averages use the latest available daily close. "
        "Monthly/weekly RSI history status is shown where a newly listed stock lacks 15 completed periods. "
        "Quality Score retains six 5-point checks: ROCE, ROE, profit growth, sales growth, debt/equity and promoter holding. "
        "Missing values are shown through the coverage column and prevent a stock from becoming a research candidate. "
        "The watchlist reference band does not alter technical setup rules and is not a buy/sell instruction. "
        "PEG is only a screening indicator, not intrinsic value. Reverse DCF, intrinsic value and margin of safety are not "
        "calculated because reliable multi-year cash-flow data and explicit assumptions are not supplied by these CSV files."
    )
    export_bytes = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download VALUE BUY SYSTEM v3.3 full results (CSV)",
        data=export_bytes,
        file_name="value_buy_system_v3_3_results.csv",
        mime="text/csv",
    )
    st.caption(f"Last generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')} (app server time)")
