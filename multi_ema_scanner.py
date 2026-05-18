from pathlib import Path
from io import StringIO
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st
import yfinance as yf


YFINANCE_CACHE_DIR = Path(__file__).with_name('.yfinance_cache')
YFINANCE_CACHE_DIR.mkdir(exist_ok=True)
yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))
LOCAL_TICKER_CSV = Path(__file__).with_name('nifty_mid_small_tickers.csv')

NIFTY50_SYMBOLS = [
    'ADANIENT',
    'ADANIPORTS',
    'APOLLOHOSP',
    'ASIANPAINT',
    'AXISBANK',
    'BAJAJ-AUTO',
    'BAJFINANCE',
    'BAJAJFINSV',
    'BEL',
    'BHARTIARTL',
    'CIPLA',
    'COALINDIA',
    'DRREDDY',
    'EICHERMOT',
    'ETERNAL',
    'GRASIM',
    'HCLTECH',
    'HDFCBANK',
    'HDFCLIFE',
    'HINDALCO',
    'HINDUNILVR',
    'ICICIBANK',
    'INDIGO',
    'INFY',
    'ITC',
    'JIOFIN',
    'JSWSTEEL',
    'KOTAKBANK',
    'LT',
    'M&M',
    'MARUTI',
    'MAXHEALTH',
    'NESTLEIND',
    'NTPC',
    'ONGC',
    'POWERGRID',
    'RELIANCE',
    'SBILIFE',
    'SBIN',
    'SHRIRAMFIN',
    'SUNPHARMA',
    'TATACONSUM',
    'TATASTEEL',
    'TCS',
    'TECHM',
    'TITAN',
    'TMPV',
    'TRENT',
    'ULTRACEMCO',
    'WIPRO',
]

TIMEFRAME_CONFIGS = {
    'Daily': {'interval': '1d', 'period': '2y'},
    'Weekly': {'interval': '1wk', 'period': '10y'},
}

EMA_PERIODS = [10, 20, 89, 200]
INDEX_CONSTITUENT_URLS = {
    'Nifty 500': [
        'https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv',
        'https://archives.nseindia.com/content/indices/ind_nifty500list.csv',
    ],
    'Nifty Midcap 150': [
        'https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv',
        'https://archives.nseindia.com/content/indices/ind_niftymidcap150list.csv',
    ],
    'Nifty Smallcap 250': [
        'https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv',
        'https://archives.nseindia.com/content/indices/ind_niftysmallcap250list.csv',
    ],
}
YFINANCE_BATCH_SIZE = 50


def normalize_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if not ticker:
        return ''
    if '.' in ticker or ticker.startswith('^'):
        return ticker
    return f'{ticker}.NS'


def load_index_symbols(urls: list[str]) -> list[str]:
    for url in urls:
        try:
            request = Request(
                url,
                headers={
                    'User-Agent': 'Mozilla/5.0',
                    'Accept': 'text/csv,application/csv,text/plain,*/*',
                },
            )
            with urlopen(request, timeout=10) as response:
                csv_text = response.read().decode('utf-8', errors='replace')
            constituents = pd.read_csv(StringIO(csv_text))
            symbol_column = next(
                (column for column in constituents.columns if str(column).strip().lower() == 'symbol'),
                None,
            )
            if symbol_column is None:
                continue

            symbols = [
                str(symbol).strip().upper()
                for symbol in constituents[symbol_column].dropna()
                if str(symbol).strip()
            ]
            if symbols:
                return sorted(set(symbols))
        except Exception:
            continue

    return []


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_stock_universe() -> tuple[list[str], dict[str, int]]:
    if LOCAL_TICKER_CSV.exists():
        try:
            tickers_df = pd.read_csv(LOCAL_TICKER_CSV)
            symbol_column = next(
                (column for column in tickers_df.columns if str(column).strip().lower() == 'symbol'),
                None,
            )
            if symbol_column is not None:
                symbols = [
                    str(symbol).strip().upper()
                    for symbol in tickers_df[symbol_column].dropna()
                    if str(symbol).strip()
                ]
                if symbols:
                    unique_symbols = sorted(set(symbols))
                    return unique_symbols, {'Local CSV': len(unique_symbols)}
        except Exception:
            pass

    all_symbols = set()
    source_counts = {}

    for index_name, urls in INDEX_CONSTITUENT_URLS.items():
        symbols = load_index_symbols(urls)
        source_counts[index_name] = len(symbols)
        all_symbols.update(symbols)

    if not all_symbols:
        source_counts = {'Fallback Nifty 50': len(NIFTY50_SYMBOLS)}
        all_symbols.update(NIFTY50_SYMBOLS)

    return sorted(all_symbols), source_counts


@st.cache_data(ttl=60 * 60, show_spinner=False)
def fetch_ohlc_data(tickers: tuple[str, ...], interval: str, period: str) -> pd.DataFrame:
    return yf.download(
        list(tickers),
        period=period,
        interval=interval,
        group_by='ticker',
        auto_adjust=False,
        progress=False,
        threads=True,
    )


def merge_downloaded_data(downloads: list[pd.DataFrame]) -> pd.DataFrame:
    valid_downloads = [download for download in downloads if not download.empty]
    if not valid_downloads:
        return pd.DataFrame()
    return pd.concat(valid_downloads, axis=1)


def fetch_ohlc_data_in_batches(tickers: list[str], interval: str, period: str) -> pd.DataFrame:
    downloads = []
    for start in range(0, len(tickers), YFINANCE_BATCH_SIZE):
        batch = tuple(tickers[start:start + YFINANCE_BATCH_SIZE])
        downloads.append(fetch_ohlc_data(batch, interval, period))
    return merge_downloaded_data(downloads)


def get_ticker_data(raw_data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if not isinstance(raw_data.columns, pd.MultiIndex):
        return raw_data

    if ticker in raw_data.columns.get_level_values(0):
        return raw_data[ticker]

    if ticker in raw_data.columns.get_level_values(1):
        return raw_data.xs(ticker, axis=1, level=1)

    raise KeyError(f'No data returned for {ticker}')


def get_ohlc_data(ticker_data: pd.DataFrame) -> pd.DataFrame:
    required_columns = ['Open', 'High', 'Low', 'Close']
    missing_columns = [column for column in required_columns if column not in ticker_data]
    if missing_columns:
        raise KeyError(f'Missing OHLC columns: {", ".join(missing_columns)}')

    ohlc = ticker_data[required_columns].copy()
    if isinstance(ohlc.columns, pd.MultiIndex):
        ohlc.columns = ohlc.columns.get_level_values(0)

    for column in required_columns:
        ohlc[column] = pd.to_numeric(ohlc[column], errors='coerce')

    ohlc = ohlc.dropna(subset=required_columns)
    if ohlc.empty:
        raise ValueError('OHLC data is empty')

    return ohlc


def add_emas(ohlc: pd.DataFrame) -> pd.DataFrame:
    data = ohlc.copy()
    for period in EMA_PERIODS:
        data[f'EMA {period}'] = data['Close'].ewm(span=period, adjust=False, min_periods=period).mean()
    return data.dropna(subset=[f'EMA {period}' for period in EMA_PERIODS])


def calculate_ema_spread_pct(latest_row: pd.Series, ema_periods: list[int]) -> float:
    ema_values = [float(latest_row[f'EMA {period}']) for period in ema_periods]
    ema_average = sum(ema_values) / len(ema_values)
    if ema_average <= 0:
        raise ValueError('Invalid EMA average')
    return ((max(ema_values) - min(ema_values)) / ema_average) * 100


def build_timeframe_cache(tickers: list[str]) -> dict[str, dict[str, pd.DataFrame]]:
    ohlc_cache = {timeframe: {} for timeframe in TIMEFRAME_CONFIGS}

    for timeframe, config in TIMEFRAME_CONFIGS.items():
        raw_data = fetch_ohlc_data_in_batches(tickers, config['interval'], config['period'])
        for ticker in tickers:
            try:
                ohlc_cache[timeframe][ticker] = get_ohlc_data(get_ticker_data(raw_data, ticker))
            except Exception:
                continue

    return ohlc_cache


def build_scan_results(
    tickers: list[str],
    timeframe: str,
    near_pct: float,
    ohlc_cache: dict[str, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    timeframe_cache = ohlc_cache.get(timeframe, {})

    for ticker in tickers:
        try:
            ema_data = add_emas(timeframe_cache[ticker])
            if ema_data.empty:
                raise ValueError('Not enough OHLC history to calculate EMA 200')

            latest = ema_data.iloc[-1]
            ema_spread_pct = calculate_ema_spread_pct(latest, [10, 20, 89])
            emas_above_200 = (
                float(latest['EMA 10']) > float(latest['EMA 200'])
                and float(latest['EMA 20']) > float(latest['EMA 200'])
                and float(latest['EMA 89']) > float(latest['EMA 200'])
            )
            rows.append({
                'Ticker': ticker.replace('.NS', ''),
                'Yahoo Ticker': ticker,
                'Timeframe': timeframe,
                'Close': round(float(latest['Close']), 2),
                'EMA 10': round(float(latest['EMA 10']), 2),
                'EMA 20': round(float(latest['EMA 20']), 2),
                'EMA 89': round(float(latest['EMA 89']), 2),
                'EMA 200': round(float(latest['EMA 200']), 2),
                'EMA 10/20/89 Spread %': round(ema_spread_pct, 2),
                'Near EMAs': ema_spread_pct <= near_pct,
                'EMA 10/20/89 Above 200': emas_above_200,
                'Status': 'OK',
            })
        except Exception as exc:
            rows.append({
                'Ticker': ticker.replace('.NS', ''),
                'Yahoo Ticker': ticker,
                'Timeframe': timeframe,
                'Close': 'N/A',
                'EMA 10': 'N/A',
                'EMA 20': 'N/A',
                'EMA 89': 'N/A',
                'EMA 200': 'N/A',
                'EMA 10/20/89 Spread %': 'N/A',
                'Near EMAs': False,
                'EMA 10/20/89 Above 200': False,
                'Status': f'Error: {exc}',
            })

    return pd.DataFrame(rows)


def make_scan_signature(tickers: list[str], timeframe: str, near_pct: float) -> tuple:
    return tuple(tickers), timeframe, float(near_pct)


def show_ema_chart(ohlc: pd.DataFrame, ticker: str, timeframe: str) -> None:
    ema_data = add_emas(ohlc).tail(180).reset_index()
    date_column = ema_data.columns[0]
    ema_data = ema_data.rename(columns={date_column: 'Date'})

    value_columns = ['Close'] + [f'EMA {period}' for period in EMA_PERIODS]
    chart_data = ema_data.melt(
        id_vars='Date',
        value_vars=value_columns,
        var_name='Series',
        value_name='Value',
    )

    chart = alt.Chart(chart_data).mark_line().encode(
        x=alt.X('Date:T', title=None),
        y=alt.Y('Value:Q', title='Price'),
        color=alt.Color(
            'Series:N',
            scale=alt.Scale(
                domain=value_columns,
                range=['#111827', '#2563eb', '#16a34a', '#f59e0b', '#dc2626'],
            ),
        ),
        tooltip=[
            alt.Tooltip('Date:T', title='Date'),
            alt.Tooltip('Series:N'),
            alt.Tooltip('Value:Q', format='.2f'),
        ],
    ).properties(height=420, title=f'{ticker} {timeframe} Close and EMAs')

    st.altair_chart(chart, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title='EMA Cluster Scanner', layout='wide')
    st.title('EMA Cluster Scanner')
    st.write('EMA Cluster Scanner identifies stocks where EMA 10, 20, and 89 are closely clustered above EMA 200.')
    universe_symbols, source_counts = load_stock_universe()

    with st.sidebar:
        st.header('Scanner Settings')
        timeframe = st.selectbox('Timeframe', list(TIMEFRAME_CONFIGS.keys()))
        near_pct = st.slider('EMA Spread %', min_value=0.1, max_value=10.0, value=1.0, step=0.1)
        show_all_valid = st.checkbox('Show all valid stocks', value=False)

    tickers = [normalize_ticker(ticker) for ticker in universe_symbols if normalize_ticker(ticker)]
    if not tickers:
        st.warning('No ticker symbols found in the local CSV.')
        return

    loaded_sources = ', '.join(f'{name}: {count}' for name, count in source_counts.items())
    st.caption(f'Scanning {len(tickers)} unique tickers from local CSV. Loaded sources: {loaded_sources}.')

    current_signature = make_scan_signature(tickers, timeframe, near_pct)

    if st.button('Run Scanner'):
        with st.spinner('Downloading cached daily and weekly OHLC data...'):
            ohlc_cache = build_timeframe_cache(tickers)
            results = build_scan_results(tickers, timeframe, near_pct, ohlc_cache)

        st.session_state['ema_ohlc_cache'] = ohlc_cache
        st.session_state['ema_results'] = results
        st.session_state['ema_signature'] = current_signature

    if 'ema_results' not in st.session_state:
        st.info('Click Run Scanner to download cached OHLC data and scan the selected timeframe.')
        return

    if st.session_state.get('ema_signature') != current_signature:
        st.info('Scanner settings changed. Click Run Scanner to calculate fresh results for the current selection.')
        return

    results = st.session_state['ema_results']
    ohlc_cache = st.session_state.get('ema_ohlc_cache', {})
    matches = results[results['Status'].eq('OK')].copy()
    if not show_all_valid:
        matches = matches[
            matches['Near EMAs'].eq(True)
            & matches['EMA 10/20/89 Above 200'].eq(True)
        ].copy()

    st.subheader('Scanner Results')
    if matches.empty:
        st.info(
            f'No stocks found where EMA 10, 20, and 89 are within {near_pct}% '
            'and EMA 10/20/89 are above EMA 200.'
        )
        return

    st.metric('Total matching stocks', len(matches))
    display_columns = [
        'Ticker',
        'Yahoo Ticker',
        'Timeframe',
        'Close',
        'EMA 10',
        'EMA 20',
        'EMA 89',
        'EMA 200',
        'EMA 10/20/89 Spread %',
        'EMA 10/20/89 Above 200',
    ]
    display_matches = matches[display_columns].reset_index(drop=True)
    table_event = st.dataframe(
        display_matches,
        use_container_width=True,
        hide_index=True,
        on_select='rerun',
        selection_mode='single-row',
        key='ema_results_table',
    )

    selection = getattr(table_event, 'selection', {})
    selected_rows = selection.get('rows', []) if isinstance(selection, dict) else selection.rows

    if not selected_rows:
        st.info('Select a row in the table to show the Close and EMA chart.')
        return

    selected_stock = display_matches.iloc[selected_rows[0]]
    selected_ticker = selected_stock['Yahoo Ticker']
    cached_ohlc = ohlc_cache.get(timeframe, {}).get(selected_ticker)
    if cached_ohlc is None:
        st.error(f'Cached OHLC data is missing for {selected_ticker}. Run the scanner again.')
        return

    show_ema_chart(cached_ohlc, selected_stock['Ticker'], timeframe)


if __name__ == '__main__':
    main()
