
import streamlit as st
import pandas as pd
import numpy as np
import re
from io import BytesIO

st.set_page_config(
    page_title="Value Buy System | India",
    page_icon="📊",
    layout="wide"
)

st.title("📊 VALUE BUY SYSTEM — INDIA")
st.caption(
    "Nifty 500 | Fundamental Quality | Valuation Foundation | "
    "Weinstein Stage Analysis"
)

st.info(
    "Foundation version: upload your Screener.in CSV and Nifty 500 "
    "constituent file to begin company-to-ticker mapping."
)


def normalize(value):
    if pd.isna(value):
        return ""
    value = str(value).upper().strip()
    value = re.sub(r"[^A-Z0-9]", "", value)
    return value


def find_column(df, possible_names):
    columns = {normalize(col): col for col in df.columns}
    for name in possible_names:
        key = normalize(name)
        if key in columns:
            return columns[key]
    return None


def load_screener(file):
    df = pd.read_csv(file)
    df.columns = [str(c).strip() for c in df.columns]

    company_col = find_column(df, ["Company", "Name"])
    if company_col is None:
        raise ValueError("Could not find the Company column.")

    df = df.rename(columns={company_col: "Company"})
    df = df[df["Company"].notna()].copy()

    df["Company"] = df["Company"].astype(str).str.strip()
    df = df[
        (df["Company"] != "")
        & (df["Company"].str.lower() != "company")
    ]
    df = df.drop_duplicates(subset=["Company"]).reset_index(drop=True)

    return df


def load_nifty(file):
    df = pd.read_csv(file)
    df.columns = [str(c).strip() for c in df.columns]

    symbol_col = find_column(df, ["Symbol", "Ticker"])
    company_col = find_column(
        df, ["Company Name", "Company", "Name"]
    )

    if symbol_col is None or company_col is None:
        raise ValueError(
            "Nifty CSV must contain Symbol and Company Name columns."
        )

    df = df.rename(columns={
        symbol_col: "Symbol",
        company_col: "Nifty Company"
    })

    df = df[["Symbol", "Nifty Company"]].dropna().copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Nifty Company"] = df["Nifty Company"].astype(str).str.strip()

    return df.drop_duplicates().reset_index(drop=True)


def create_mapping(screener, nifty):
    nifty["match_key"] = nifty["Nifty Company"].apply(normalize)
    screener["match_key"] = screener["Company"].apply(normalize)

    mapping = screener.merge(
        nifty[["match_key", "Symbol", "Nifty Company"]],
        on="match_key",
        how="left"
    )

    mapping["Yahoo Ticker"] = mapping["Symbol"].apply(
        lambda x: str(x).strip() + ".NS"
        if pd.notna(x) and str(x).strip()
        else ""
    )

    mapping["Mapping Status"] = np.where(
        mapping["Yahoo Ticker"] != "",
        "Matched",
        "Manual Review"
    )

    return mapping.drop(columns=["match_key"])


def quality_score(row):
    score = 0

    def number(column):
        try:
            value = pd.to_numeric(row.get(column), errors="coerce")
            return value if pd.notna(value) else np.nan
        except Exception:
            return np.nan

    roce = number("ROCE")
    roe = number("ROE")
    debt = number("Debt / Eq")
    profit_growth = number("Profit growth")
    sales_growth = number("Sales growth")
    piotroski = number("Piotski Scr")

    if pd.notna(roce) and roce >= 15:
        score += 6
    elif pd.notna(roce) and roce >= 10:
        score += 3

    if pd.notna(roe) and roe >= 15:
        score += 5
    elif pd.notna(roe) and roe >= 10:
        score += 2

    if pd.notna(debt) and debt <= 0.25:
        score += 5
    elif pd.notna(debt) and debt <= 0.50:
        score += 3

    if pd.notna(profit_growth) and profit_growth >= 15:
        score += 5
    elif pd.notna(profit_growth) and profit_growth > 0:
        score += 2

    if pd.notna(sales_growth) and sales_growth >= 10:
        score += 4
    elif pd.notna(sales_growth) and sales_growth > 0:
        score += 2

    if pd.notna(piotroski) and piotroski >= 7:
        score += 5
    elif pd.notna(piotroski) and piotroski >= 5:
        score += 3

    return score


st.sidebar.header("System Settings")

sip_budget = st.sidebar.number_input(
    "Monthly Direct-Stock SIP Budget (₹)",
    min_value=0,
    value=10000,
    step=1000
)

st.sidebar.write("Universe: Nifty 500")
st.sidebar.write("Technical Method: Weinstein Stage Analysis")

st.header("1. Upload Screener.in Data")

screener_file = st.file_uploader(
    "Upload Screener.in CSV",
    type=["csv"],
    key="screener"
)

st.header("2. Upload Nifty 500 Constituents")

nifty_file = st.file_uploader(
    "Upload Nifty 500 CSV",
    type=["csv"],
    key="nifty"
)

if screener_file is not None:
    try:
        screener = load_screener(screener_file)

        st.success(
            f"Screener data loaded: {len(screener)} companies"
        )

        with st.expander("View Screener Data"):
            st.dataframe(screener, use_container_width=True)

        if nifty_file is not None:
            nifty = load_nifty(nifty_file)
            mapping = create_mapping(screener, nifty)

            st.header("3. Company-to-Yahoo Ticker Mapping")

            st.caption(
                "Review the ticker column and correct unmatched "
                "companies manually."
            )

            edited = st.data_editor(
                mapping,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="mapping_editor"
            )

            matched = (
                edited["Yahoo Ticker"]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
            ).sum()

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Companies", len(edited))
            col2.metric("Mapped Tickers", int(matched))
            col3.metric("Need Manual Review", len(edited) - int(matched))

            csv_data = edited.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Ticker Mapping CSV",
                data=csv_data,
                file_name="value_buy_ticker_mapping.csv",
                mime="text/csv"
            )

            st.header("4. Fundamental Quality Score")

            scored = edited.copy()
            scored["Quality Score / 30"] = scored.apply(
                quality_score, axis=1
            )

            scored["Quality Category"] = np.where(
                scored["Quality Score / 30"] >= 23,
                "High Quality",
                np.where(
                    scored["Quality Score / 30"] >= 15,
                    "Moderate Quality",
                    "Low Quality"
                )
            )

            st.dataframe(
                scored[
                    [
                        "Company",
                        "Yahoo Ticker",
                        "Quality Score / 30",
                        "Quality Category"
                    ]
                ].sort_values(
                    "Quality Score / 30",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Quality Score CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="value_buy_quality_scores.csv",
                mime="text/csv"
            )

            st.header("5. Investment Budget")

            st.metric(
                "Monthly Direct-Stock SIP Budget",
                f"₹{sip_budget:,.0f}"
            )

            st.warning(
                "This is the foundation version. Valuation and "
                "Weinstein Stage Analysis will be added after "
                "ticker mapping is verified. No buy recommendations "
                "are generated at this stage."
            )

        else:
            st.info(
                "Next, upload your Nifty 500 constituent CSV "
                "to map Yahoo Finance tickers."
            )

    except Exception as e:
        st.error(f"Unable to process the uploaded file: {e}")

else:
    st.info("Please upload your Screener.in CSV to begin.")
