from io import BytesIO
from datetime import date, timedelta
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import streamlit as st
import yfinance as yf


INTERVALS = {
    "Daily": {"interval": "1d", "period": "max", "suffix": "daily"},
    "Weekly": {"interval": "1wk", "period": "max", "suffix": "weekly"},
    "Monthly": {"interval": "1mo", "period": "max", "suffix": "monthly"},
}


def normalize_symbol(symbol: str) -> str:
    symbol = str(symbol).strip().upper()
    if not symbol:
        return ""
    if "." in symbol:
        return symbol
    return f"{symbol}.NS"


@st.cache_data(show_spinner=False)
def download_price_data(symbol: str, interval: str, start_date: date, end_date: date) -> pd.DataFrame:
    data = yf.download(
        tickers=symbol,
        start=start_date,
        end=end_date + timedelta(days=1),
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if data.empty:
        return data

    data = data.reset_index()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [
            "_".join(str(part) for part in column if part).strip("_")
            for column in data.columns
        ]

    return data


def dataframe_to_csv_bytes(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False).encode("utf-8")


def build_zip(files: dict[str, bytes]) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as zip_file:
        for filename, content in files.items():
            zip_file.writestr(filename, content)
    buffer.seek(0)
    return buffer.getvalue()


st.set_page_config(page_title="Nifty Yahoo Finance Downloader", layout="wide")

st.title("Nifty Yahoo Finance Downloader")
st.caption("Upload a CSV with a `Symbol` column and download daily, weekly, and monthly Yahoo Finance data.")

uploaded_file = st.file_uploader("Upload Nifty symbols CSV", type=["csv"])

st.info("Symbols like `RELIANCE` are converted to `RELIANCE.NS`. Symbols already containing a dot are used as-is.")

if uploaded_file is not None:
    try:
        symbols_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        st.stop()

    symbols_df.columns = [str(column).strip() for column in symbols_df.columns]
    symbol_column = next(
        (column for column in symbols_df.columns if column.lower() == "symbol"),
        None,
    )

    if symbol_column is None:
        st.error("The uploaded CSV must contain a column named `Symbol`.")
        st.stop()

    raw_symbols = symbols_df[symbol_column].dropna().astype(str)
    symbols = sorted({normalize_symbol(symbol) for symbol in raw_symbols if normalize_symbol(symbol)})

    if not symbols:
        st.warning("No valid symbols found in the `symbol` column.")
        st.stop()

    one_col1, one_col2, _ = st.columns([1.2, 0.8, 2])
    with one_col1:
        selected_symbol = st.selectbox("Symbol", symbols)
    with one_col2:
        selected_interval_name = st.selectbox("Timeframe", list(INTERVALS.keys()))

    today = date.today()
    range_col1, range_col2, _ = st.columns([1, 1, 2])
    with range_col1:
        start_date = st.date_input("Start date", value=today - timedelta(days=365), max_value=today)
    with range_col2:
        end_date = st.date_input("End date", value=today, max_value=today)

    if start_date > end_date:
        st.error("Start date must be before or equal to end date.")
        st.stop()

    one_col3, _ = st.columns([1, 3])
    with one_col3:
        fetch_one = st.button("Fetch selected file", type="primary")

    if fetch_one:
        selected_interval = INTERVALS[selected_interval_name]
        with st.spinner(f"Downloading {selected_interval_name.lower()} data for {selected_symbol}..."):
            selected_data = download_price_data(
                selected_symbol,
                selected_interval["interval"],
                start_date,
                end_date,
            )

        if selected_data.empty:
            st.warning(f"No data returned for {selected_symbol} ({selected_interval_name}).")
        else:
            selected_filename = f"{selected_symbol.replace('.', '_')}_{selected_interval['suffix']}.csv"
            selected_csv = dataframe_to_csv_bytes(selected_data)
            st.dataframe(selected_data.tail(20), use_container_width=True, hide_index=True)
            st.download_button(
                f"Download {selected_filename}",
                data=selected_csv,
                file_name=selected_filename,
                mime="text/csv",
                key=f"single-download-{selected_symbol}-{selected_interval_name}-{start_date}-{end_date}",
            )

    st.subheader("Download all files")
    start_download = st.button("Fetch all symbols and timeframes")

    if start_download:
        all_files: dict[str, bytes] = {}
        failures: list[str] = []
        progress = st.progress(0)
        status = st.empty()
        total_jobs = len(symbols) * len(INTERVALS)
        completed_jobs = 0

        tabs = st.tabs(list(INTERVALS.keys()))
        results: dict[str, list[tuple[str, pd.DataFrame]]] = {key: [] for key in INTERVALS}

        for symbol in symbols:
            for interval_name, config in INTERVALS.items():
                status.write(f"Downloading {interval_name.lower()} data for {symbol}...")
                data = download_price_data(symbol, config["interval"], start_date, end_date)
                completed_jobs += 1
                progress.progress(completed_jobs / total_jobs)

                if data.empty:
                    failures.append(f"{symbol} ({interval_name})")
                    continue

                filename = f"{symbol.replace('.', '_')}_{config['suffix']}.csv"
                csv_bytes = dataframe_to_csv_bytes(data)
                all_files[filename] = csv_bytes
                results[interval_name].append((symbol, data))

        status.write("Download completed.")

        if failures:
            st.warning("No data returned for: " + ", ".join(failures))

        if not all_files:
            st.error("Yahoo Finance did not return data for any selected symbol.")
            st.stop()

        st.download_button(
            "Download all files as ZIP",
            data=build_zip(all_files),
            file_name="nifty_yahoo_finance_data.zip",
            mime="application/zip",
            type="primary",
        )

        for tab, interval_name in zip(tabs, INTERVALS):
            with tab:
                interval_results = results[interval_name]
                if not interval_results:
                    st.write("No files created for this interval.")
                    continue

                for symbol, data in interval_results:
                    filename = f"{symbol.replace('.', '_')}_{INTERVALS[interval_name]['suffix']}.csv"
                    with st.expander(f"{symbol} - {len(data):,} rows", expanded=False):
                        st.dataframe(data.tail(20), use_container_width=True, hide_index=True)
                        st.download_button(
                            f"Download {filename}",
                            data=all_files[filename],
                            file_name=filename,
                            mime="text/csv",
                            key=f"download-{interval_name}-{symbol}",
                        )
