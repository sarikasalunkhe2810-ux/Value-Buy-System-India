import streamlit as st
import pandas as pd
import numpy as np
import re
from difflib import SequenceMatcher

st.set_page_config(page_title="Value Buy System | India", page_icon="📊", layout="wide")

st.title("📊 VALUE BUY SYSTEM — INDIA")
st.caption("Nifty 500 | Fundamental Quality | Valuation Foundation | Weinstein Stage Analysis")
st.info("Upload your Screener.in export and the Nifty 500 constituent CSV. The system will automatically map reliable company-name matches and flag uncertain names for review.")

st.sidebar.header("System Settings")
sip_budget = st.sidebar.number_input("Monthly Direct-Stock SIP Budget (₹)", min_value=0, value=10000, step=1000)
st.sidebar.write("Universe: Nifty 500")
st.sidebar.write("Technical Method: Weinstein Stage Analysis")


def clean_text(value):
    if pd.isna(value):
        return ""
    text = str(value).lower().strip()
    # Remove common legal / geographic words that frequently differ between exports.
    text = re.sub(r"\b(limited|ltd|india|the|company|co|corporation|corp)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def find_column(df, names):
    normalized = {clean_text(col): col for col in df.columns}
    for name in names:
        key = clean_text(name)
        if key in normalized:
            return normalized[key]
    return None


# Explicit aliases are used only where the shortened Screener name is recognisably
# the same company as a constituent in the uploaded Nifty 500 file.
ALIASES = {
    "divislab": "DIVISLAB",
    "billionbrains": "GROWW",
    "siemensenerind": "ENRIN",
    "gevernovatd": "GVT&D",
    "multicommexc": "MCX",
    "oraclefinserv": "OFSS",
    "navinfluointl": "NAVINFLUOR",
    "anandrathiwea": "ANANDRATHI",
    "acutaaschemical": "ACUTAAS",
    "neulandlabs": "NEULANDLAB",
    "himadrispecial": "HSCL",
    "internationalgemological": "IGIL",
    "shailyengineer": "SHAILY",
    "emmveephotovol": "EMMVEE",
}


def load_screener(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df.columns = [str(c).strip() for c in df.columns]
    company_col = find_column(df, ["Company", "Name"])
    if company_col is None:
        raise ValueError("Screener CSV must contain a Company column.")
    if company_col != "Company":
        df = df.rename(columns={company_col: "Company"})
    df = df[df["Company"].notna()].copy()
    df["Company"] = df["Company"].astype(str).str.strip()
    df = df[(df["Company"] != "") & (df["Company"].str.lower() != "company")]
    return df.drop_duplicates(subset=["Company"]).reset_index(drop=True)


def load_nifty(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df.columns = [str(c).strip() for c in df.columns]
    symbol_col = find_column(df, ["Symbol", "Ticker"])
    company_col = find_column(df, ["Company Name", "Company", "Name"])
    if symbol_col is None or company_col is None:
        raise ValueError("Nifty CSV must contain 'Symbol' and 'Company Name' columns.")
    df = df.rename(columns={symbol_col: "Symbol", company_col: "Nifty Company"})
    df = df[["Symbol", "Nifty Company"]].dropna().copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Nifty Company"] = df["Nifty Company"].astype(str).str.strip()
    df = df[(df["Symbol"] != "") & (df["Nifty Company"] != "")]
    df["_key"] = df["Nifty Company"].map(clean_text)
    return df.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)


def map_companies(screener, nifty):
    by_key = {row["_key"]: row for _, row in nifty.iterrows()}
    by_symbol = {row["Symbol"]: row for _, row in nifty.iterrows()}
    nifty_keys = list(by_key.keys())
    results = []

    for _, company_row in screener.iterrows():
        company = company_row["Company"]
        key = clean_text(company)
        chosen = None
        suggestion = None
        method = "Not found in Nifty 500"
        confidence = 0.0

        # 1) Normalized exact match.
        if key in by_key:
            chosen = by_key[key]
            method = "Normalized exact"
            confidence = 1.0

        # 2) Explicit verified alias for abbreviated Screener company names.
        if chosen is None and key in ALIASES and ALIASES[key] in by_symbol:
            chosen = by_symbol[ALIASES[key]]
            method = "Verified abbreviation"
            confidence = 0.98

        # 3) Conservative fuzzy match. Auto-accept only very high, unique matches.
        if chosen is None and key:
            scores = sorted(
                ((SequenceMatcher(None, key, candidate).ratio(), candidate) for candidate in nifty_keys),
                reverse=True
            )
            if scores:
                best_score, best_key = scores[0]
                second_score = scores[1][0] if len(scores) > 1 else 0
                if best_score >= 0.90 and (best_score - second_score) >= 0.06:
                    chosen = by_key[best_key]
                    method = "High-confidence fuzzy"
                    confidence = best_score
                elif best_score >= 0.65:
                    method = "Review suggestion"
                    confidence = best_score
                    suggestion = by_key[best_key]

        record = company_row.to_dict()
        record["Nifty Company"] = chosen["Nifty Company"] if chosen is not None else ""
        record["NSE Symbol"] = chosen["Symbol"] if chosen is not None else ""
        record["Yahoo Ticker"] = f"{chosen['Symbol']}.NS" if chosen is not None else ""
        record["Suggested Nifty Company"] = suggestion["Nifty Company"] if suggestion is not None else ""
        record["Suggested Yahoo Ticker"] = f"{suggestion['Symbol']}.NS" if suggestion is not None else ""
        record["Mapping Method"] = method
        record["Match Confidence"] = round(confidence * 100, 1) if confidence else 0.0
        record["Mapping Status"] = (
            "Auto-mapped" if method in ["Normalized exact", "Verified abbreviation", "High-confidence fuzzy"]
            else "Review required" if method == "Review suggestion"
            else "Not in Nifty 500"
        )
        results.append(record)

    return pd.DataFrame(results)


def numeric_value(row, column):
    value = row.get(column, np.nan)
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        value = value.replace(",", "").replace("%", "").strip()
    return pd.to_numeric(value, errors="coerce")


def quality_score(row):
    score = 0
    roce = numeric_value(row, "ROCE")
    roe = numeric_value(row, "ROE")
    debt = numeric_value(row, "Debt / Eq")
    profit_growth = numeric_value(row, "Profit growth")
    sales_growth = numeric_value(row, "Sales growth")
    piotroski = numeric_value(row, "Piotski Scr")

    score += 6 if pd.notna(roce) and roce >= 15 else 3 if pd.notna(roce) and roce >= 10 else 0
    score += 5 if pd.notna(roe) and roe >= 15 else 2 if pd.notna(roe) and roe >= 10 else 0
    score += 5 if pd.notna(debt) and debt <= 0.25 else 3 if pd.notna(debt) and debt <= 0.50 else 0
    score += 5 if pd.notna(profit_growth) and profit_growth >= 15 else 2 if pd.notna(profit_growth) and profit_growth > 0 else 0
    score += 4 if pd.notna(sales_growth) and sales_growth >= 10 else 2 if pd.notna(sales_growth) and sales_growth > 0 else 0
    score += 5 if pd.notna(piotroski) and piotroski >= 7 else 3 if pd.notna(piotroski) and piotroski >= 5 else 0
    return score


st.header("1. Upload Screener.in Data")
screener_file = st.file_uploader("Upload Screener.in CSV", type=["csv"], key="screener_upload")
st.header("2. Upload Nifty 500 Constituents")
nifty_file = st.file_uploader("Upload Nifty 500 CSV", type=["csv"], key="nifty_upload")

if screener_file is not None:
    try:
        screener = load_screener(screener_file)
        st.success(f"Screener data loaded: {len(screener)} companies")
        with st.expander("View Screener Data"):
            st.dataframe(screener, use_container_width=True, hide_index=True)

        if nifty_file is not None:
            nifty = load_nifty(nifty_file)
            mapped = map_companies(screener, nifty)
            st.header("3. Automatic Company-to-Yahoo Ticker Mapping")
            st.caption("Reliable matches are mapped automatically. Fuzzy suggestions are marked for review to prevent incorrect ticker assignments.")

            # Let user correct any ticker in the editable table.
            editable_cols = [c for c in ["Company", "Nifty Company", "NSE Symbol", "Yahoo Ticker", "Suggested Nifty Company", "Suggested Yahoo Ticker", "Mapping Method", "Match Confidence", "Mapping Status"] if c in mapped.columns]
            edited_map = st.data_editor(
                mapped[editable_cols],
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                column_config={
                    "Match Confidence": st.column_config.NumberColumn("Match Confidence (%)", format="%.1f"),
                    "Yahoo Ticker": st.column_config.TextColumn("Yahoo Ticker (editable)"),
                },
                key="ticker_mapping_editor"
            )

            auto_count = int(edited_map["Mapping Status"].eq("Auto-mapped").sum())
            review_count = int(edited_map["Mapping Status"].eq("Review required").sum())
            not_found_count = int(edited_map["Mapping Status"].eq("Not in Nifty 500").sum())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Companies", len(edited_map))
            c2.metric("Automatically Mapped", auto_count)
            c3.metric("Review Required", review_count)
            c4.metric("Not in Nifty 500", not_found_count)

            st.download_button(
                "Download Yahoo Ticker Mapping CSV",
                data=edited_map.to_csv(index=False).encode("utf-8-sig"),
                file_name="value_buy_automatic_ticker_mapping.csv",
                mime="text/csv"
            )

            st.header("4. Fundamental Quality Score")
            scored = mapped.copy()
            scored["Quality Score / 30"] = scored.apply(quality_score, axis=1)
            scored["Quality Category"] = np.where(
                scored["Quality Score / 30"] >= 23, "High Quality",
                np.where(scored["Quality Score / 30"] >= 15, "Moderate Quality", "Low Quality")
            )
            display_cols = [c for c in ["Company", "Yahoo Ticker", "Quality Score / 30", "Quality Category", "Mapping Status"] if c in scored.columns]
            st.dataframe(scored[display_cols].sort_values("Quality Score / 30", ascending=False), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Quality Score CSV",
                data=scored.to_csv(index=False).encode("utf-8-sig"),
                file_name="value_buy_quality_scores.csv",
                mime="text/csv"
            )

            st.header("5. Investment Budget")
            st.metric("Monthly Direct-Stock SIP Budget", f"₹{sip_budget:,.0f}")
            st.warning("This version automates company-to-NSE/Yahoo ticker mapping. Yahoo price-history validation, valuation and Weinstein Stage Analysis will be added in later steps. No buy recommendations are generated yet.")
        else:
            st.info("Now upload the Nifty 500 constituent CSV to run automatic ticker mapping.")
    except Exception as error:
        st.error(f"Unable to process the uploaded files: {error}")
else:
    st.info("Please upload your Screener.in CSV to begin.")
