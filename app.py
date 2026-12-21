import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import re
import difflib
from datetime import datetime

st.set_page_config(page_title="Value Buy System | India", page_icon="📊", layout="wide")

st.title("📊 VALUE BUY SYSTEM — INDIA")
st.caption("Nifty 500 • Fundamental Quality • Valuation Checks • Weinstein Stage Analysis")

st.info(
    "Version 2 foundation. Upload your Screener.in export and Nifty 500 constituents file. "
    "Market data comes from Yahoo Finance and may be delayed or unavailable for some symbols."
)

# ------------------------- Helpers -------------------------
def clean_name(value):
    if pd.isna(value):
        return ""
    value = str(value).lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    value = re.sub(r"\b(ltd|limited|industries|industry|company|co|corporation|corp)\b", " ", value)
    return " ".join(value.split())

def find_col(df, candidates):
    normalized = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", candidate.lower())
        if key in normalized:
            return normalized[key]
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", candidate.lower())
        for normalized_key, original in normalized.items():
            if key and (key in normalized_key or normalized_key in key):
                return original
    return None

def numeric_series(df, candidates):
    col = find_col(df, candidates)
    if col is None:
        return pd.Series(np.nan, index=df.index), None
    return pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip(),
        errors="coerce"
    ), col

def make_mapping(screener_df, nifty_df):
    company_col = find_col(screener_df, ["Company", "Name", "Company Name"])
    nifty_name_col = find_col(nifty_df, ["Company Name", "Company", "Name"])
    symbol_col = find_col(nifty_df, ["Symbol", "Ticker", "Yahoo Ticker"])
    if company_col is None:
        raise ValueError("Could not find a Company/Name column in the Screener.in CSV.")
    if nifty_name_col is None or symbol_col is None:
        raise ValueError("Nifty 500 CSV must contain Company Name and Symbol columns.")

    nifty = nifty_df[[nifty_name_col, symbol_col]].copy()
    nifty["__clean"] = nifty[nifty_name_col].map(clean_name)
    nifty["__ticker"] = nifty[symbol_col].astype(str).str.strip().str.upper()
    nifty = nifty[nifty["__ticker"].ne("") & nifty["__ticker"].ne("NAN")]
    rows = []
    for company in screener_df[company_col].fillna("").astype(str):
        key = clean_name(company)
        exact = nifty[nifty["__clean"].eq(key)]
        if len(exact):
            chosen = exact.iloc[0]
            ticker = chosen["__ticker"] + ".NS"
            confidence = "Exact"
            matched_name = str(chosen[nifty_name_col])
        else:
            choices = nifty["__clean"].tolist()
            close = difflib.get_close_matches(key, choices, n=1, cutoff=0.72) if key else []
            if close:
                chosen = nifty[nifty["__clean"].eq(close[0])].iloc[0]
                ticker = chosen["__ticker"] + ".NS"
                confidence = "Review"
                matched_name = str(chosen[nifty_name_col])
            else:
                ticker = ""
                confidence = "Not matched"
                matched_name = ""
        rows.append({
            "Company": company,
            "Nifty 500 Match": matched_name,
            "Yahoo Ticker": ticker,
            "Mapping Status": confidence
        })
    return pd.DataFrame(rows), company_col

def extract_history(downloaded, ticker):
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()
    try:
        if isinstance(downloaded.columns, pd.MultiIndex):
            if ticker in downloaded.columns.get_level_values(-1):
                hist = downloaded.xs(ticker, axis=1, level=-1)
            elif ticker in downloaded.columns.get_level_values(0):
                hist = downloaded[ticker]
            else:
                return pd.DataFrame()
        else:
            hist = downloaded
        hist = hist.copy()
        hist = hist.loc[:, ~hist.columns.duplicated()]
        if "Close" not in hist.columns:
            return pd.DataFrame()
        return hist.dropna(subset=["Close"])
    except Exception:
        return pd.DataFrame()

def stage_metrics(hist):
    if hist.empty or "Close" not in hist:
        return {}
    close = hist["Close"].dropna()
    if len(close) < 210:
        return {"Stage": "Insufficient data", "Latest Price": close.iloc[-1] if len(close) else np.nan}
    weekly = close.resample("W-FRI").last().dropna()
    if len(weekly) < 35:
        return {"Stage": "Insufficient data", "Latest Price": close.iloc[-1]}
    sma30 = weekly.rolling(30).mean()
    current_sma = sma30.iloc[-1]
    prior_sma = sma30.iloc[-5] if len(sma30) >= 5 else np.nan
    price = close.iloc[-1]
    if pd.isna(current_sma) or pd.isna(prior_sma):
        stage = "Insufficient data"
    elif price > current_sma and current_sma > prior_sma:
        stage = "Stage 2"
    elif price < current_sma and current_sma < prior_sma:
        stage = "Stage 4"
    elif price < current_sma and current_sma >= prior_sma:
        stage = "Stage 1"
    else:
        stage = "Stage 3"
    daily50 = close.rolling(50).mean().iloc[-1]
    daily200 = close.rolling(200).mean().iloc[-1]
    high52 = close.tail(252).max()
    low52 = close.tail(252).min()
    return {
        "Stage": stage,
        "Latest Price": price,
        "50 DMA": daily50,
        "200 DMA": daily200,
        "52W High": high52,
        "52W Low": low52,
        "30W SMA": current_sma,
    }

def score_fundamentals(df):
    roce, roce_col = numeric_series(df, ["ROCE"])
    roe, roe_col = numeric_series(df, ["ROE"])
    profit, profit_col = numeric_series(df, ["Profit growth", "Profit Growth"])
    sales, sales_col = numeric_series(df, ["Sales growth", "Sales Growth"])
    debt, debt_col = numeric_series(df, ["Debt / Eq", "Debt Eq", "Debt to Equity"])
    promoter, promoter_col = numeric_series(df, ["Prom. Hold.", "Promoter Holding", "Promoter"])
    score = pd.Series(0, index=df.index, dtype=int)
    score += (roce >= 15).fillna(False).astype(int) * 5
    score += (roe >= 15).fillna(False).astype(int) * 5
    score += (profit >= 10).fillna(False).astype(int) * 5
    score += (sales >= 10).fillna(False).astype(int) * 5
    score += (debt <= 0.5).fillna(False).astype(int) * 5
    score += (promoter >= 40).fillna(False).astype(int) * 5
    return score, {
        "ROCE": roce, "ROE": roe, "Profit Growth": profit, "Sales Growth": sales,
        "Debt / Eq": debt, "Promoter Holding": promoter
    }, [x for x in [roce_col, roe_col, profit_col, sales_col, debt_col, promoter_col] if x]

# ------------------------- Inputs -------------------------
st.sidebar.header("System Settings")
sip_budget = st.sidebar.number_input("Monthly direct-stock SIP budget (₹)", min_value=0, value=10000, step=500)
st.sidebar.caption("This is the dashboard's planning budget, not an instruction to invest.")

screener_file = st.file_uploader("1. Upload Screener.in CSV", type=["csv"], key="screener")
nifty_file = st.file_uploader("2. Upload Nifty 500 constituents CSV", type=["csv"], key="nifty")

if not screener_file or not nifty_file:
    st.markdown("### Start here")
    st.write("Upload both CSV files to begin. The Screener.in file should contain company fundamentals; the Nifty 500 file should contain `Company Name` and `Symbol` columns.")
    st.stop()

try:
    screener = pd.read_csv(screener_file)
    nifty = pd.read_csv(nifty_file)
    screener.columns = [str(c).strip() for c in screener.columns]
    nifty.columns = [str(c).strip() for c in nifty.columns]
    screener = screener.dropna(how="all")
    if "Company" in screener.columns:
        screener = screener[screener["Company"].astype(str).str.strip().str.lower().ne("company")]
    screener = screener.reset_index(drop=True)
    mapping, company_col = make_mapping(screener, nifty)
except Exception as exc:
    st.error(f"CSV reading or mapping error: {exc}")
    st.stop()

st.success(f"Loaded {len(screener)} Screener.in rows.")
st.subheader("Ticker mapping — review before downloading market data")
st.caption("Exact matches are mapped automatically. Fuzzy suggestions are marked Review. Correct any ticker manually; leave a ticker blank if unsure.")
edited_mapping = st.data_editor(
    mapping,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Yahoo Ticker": st.column_config.TextColumn("Yahoo Ticker (editable)"),
        "Mapping Status": st.column_config.TextColumn("Mapping Status", disabled=True),
        "Nifty 500 Match": st.column_config.TextColumn("Nifty 500 Match", disabled=True),
        "Company": st.column_config.TextColumn("Company", disabled=True),
    },
    disabled=["Company", "Nifty 500 Match", "Mapping Status"],
    key="mapping_editor"
)
tickers = [str(x).strip().upper() for x in edited_mapping["Yahoo Ticker"].tolist() if str(x).strip() and str(x).strip().lower() != "nan"]
st.write(f"Tickers ready: **{len(tickers)}** of **{len(screener)}** rows")

if st.button("Fetch market data and build dashboard", type="primary", disabled=(len(tickers) == 0)):
    with st.spinner("Downloading Yahoo Finance history. This may take a minute..."):
        try:
            downloaded = yf.download(
                tickers=list(dict.fromkeys(tickers)),
                period="2y",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
                timeout=30
            )
        except Exception as exc:
            st.error(f"Yahoo Finance download failed: {exc}")
            st.stop()

        benchmark = yf.download("^NSEI", period="1y", interval="1d", auto_adjust=True, progress=False, threads=False)
        benchmark_close = benchmark["Close"].dropna() if not benchmark.empty and "Close" in benchmark else pd.Series(dtype=float)
        market_rows = []
        ticker_lookup = dict(zip(edited_mapping["Company"], edited_mapping["Yahoo Ticker"]))
        for _, row in screener.iterrows():
            company = str(row[company_col])
            ticker = str(ticker_lookup.get(company, "")).strip().upper()
            if not ticker or ticker.lower() == "nan":
                market_rows.append({"Company": company, "Yahoo Ticker": "", "Data Status": "No ticker"})
                continue
            hist = extract_history(downloaded, ticker)
            metrics = stage_metrics(hist)
            if hist.empty:
                market_rows.append({"Company": company, "Yahoo Ticker": ticker, "Data Status": "No Yahoo data"})
                continue
            close = hist["Close"].dropna()
            six_month_rs = np.nan
            if len(close) >= 126 and len(benchmark_close) >= 126:
                stock_return = close.iloc[-1] / close.iloc[-126] - 1
                market_return = benchmark_close.iloc[-1] / benchmark_close.iloc[-126] - 1
                six_month_rs = (stock_return - market_return) * 100
            market_rows.append({
                "Company": company,
                "Yahoo Ticker": ticker,
                "Data Status": "OK",
                **metrics,
                "6M RS vs Nifty (%)": six_month_rs,
                "1D Change (%)": (close.iloc[-1] / close.iloc[-2] - 1) * 100 if len(close) > 1 else np.nan
            })

    market = pd.DataFrame(market_rows)
    result = screener.copy()
    result["Company"] = result[company_col].astype(str)
    result = result.merge(market, on="Company", how="left", suffixes=("", "_market"))
    quality, quality_inputs, detected_cols = score_fundamentals(result)
    result["Quality Score / 30"] = quality

    peg, peg_col = numeric_series(result, ["PEG"])
    pe, pe_col = numeric_series(result, ["P/E", "PE"])
    result["PEG"] = peg
    result["P/E"] = pe
    result["Valuation Check"] = np.select(
        [peg.notna() & (peg > 0) & (peg <= 1.5), peg.notna() & (peg > 1.5), peg.notna() & (peg <= 0)],
        ["PEG ≤ 1.5 (screen only)", "PEG above 1.5", "PEG invalid / negative"],
        default="PEG unavailable"
    )

    def classification(row):
        if row.get("Data Status") != "OK":
            return "Insufficient market data"
        if row.get("Stage") == "Stage 4":
            return "Avoid / Stage 4"
        if row.get("Quality Score / 30", 0) >= 20 and row.get("Stage") == "Stage 2" and row.get("PEG", np.nan) > 0 and row.get("PEG", np.nan) <= 1.5:
            return "Research candidate"
        if row.get("Quality Score / 30", 0) >= 20 and row.get("Stage") in ["Stage 1", "Stage 2", "Stage 3"]:
            return "Watchlist"
        return "Needs review"
    result["System Category"] = result.apply(classification, axis=1)

    st.session_state["vbs_result"] = result
    st.session_state["vbs_sip"] = sip_budget
    st.session_state["vbs_detected_cols"] = detected_cols

if "vbs_result" in st.session_state:
    result = st.session_state["vbs_result"].copy()
    st.divider()
    st.subheader("Dashboard summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Companies", len(result))
    c2.metric("Research candidates", int((result["System Category"] == "Research candidate").sum()))
    c3.metric("Stage 2", int((result.get("Stage", pd.Series(dtype=str)) == "Stage 2").sum()))
    c4.metric("Stage 4", int((result.get("Stage", pd.Series(dtype=str)) == "Stage 4").sum()))

    st.subheader("Screening results")
    preferred = [
        "Company", "Yahoo Ticker", "Latest Price", "1D Change (%)", "Quality Score / 30",
        "PEG", "P/E", "Valuation Check", "Stage", "50 DMA", "200 DMA",
        "52W High", "52W Low", "6M RS vs Nifty (%)", "System Category", "Data Status"
    ]
    display_cols = [c for c in preferred if c in result.columns]
    st.dataframe(
        result[display_cols].sort_values(
            ["Quality Score / 30", "6M RS vs Nifty (%)"],
            ascending=[False, False],
            na_position="last"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Monthly SIP planning")
    budget = int(st.session_state.get("vbs_sip", 10000))
    candidates = result[result["System Category"] == "Research candidate"].copy()
    if len(candidates) == 0 or budget == 0:
        st.write("No stocks currently meet all dashboard research filters, or the SIP budget is zero. The system does not force an allocation; keep the amount unallocated until you review suitable candidates.")
    else:
        candidates = candidates.sort_values(["Quality Score / 30", "6M RS vs Nifty (%)"], ascending=False)
        candidates["Illustrative Monthly Amount (₹)"] = (budget / len(candidates)).round(0).astype(int)
        candidates["Illustrative Monthly Amount (₹)"] = candidates["Illustrative Monthly Amount (₹)"].astype(int)
        # Correct rounding so the displayed total equals the budget.
        diff = budget - int(candidates["Illustrative Monthly Amount (₹)"].sum())
        if diff:
            candidates.iloc[0, candidates.columns.get_loc("Illustrative Monthly Amount (₹)")] += diff
        st.caption("Equal-split illustration among dashboard research candidates only. Review fundamentals, valuation, liquidity and risk before any investment.")
        st.dataframe(candidates[["Company", "Yahoo Ticker", "Quality Score / 30", "PEG", "Stage", "Illustrative Monthly Amount (₹)"]], use_container_width=True, hide_index=True)
        st.metric("Illustrative budget allocated", f"₹{budget:,.0f}")

    st.subheader("Data coverage and limitations")
    detected = st.session_state.get("vbs_detected_cols", [])
    st.write("Fundamental fields detected: " + (", ".join(detected) if detected else "No recognised fundamental columns. Check your Screener.in CSV headings."))
    st.warning(
        "The Quality Score is a simple rule-based screening aid, not a complete fundamental analysis. "
        "PEG and P/E are screening indicators, not intrinsic value. Reverse DCF, intrinsic value and margin of safety "
        "are intentionally not calculated because a reliable multi-year free-cash-flow history and additional assumptions are required."
    )
    csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download screening results (CSV)", data=csv_bytes, file_name="value_buy_system_results.csv", mime="text/csv")
    st.caption(f"Last generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')} (local app time)")
