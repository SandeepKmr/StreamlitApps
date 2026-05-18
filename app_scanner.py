from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yfinance as yf


YFINANCE_CACHE_DIR = Path(__file__).with_name('.yfinance_cache')
YFINANCE_CACHE_DIR.mkdir(exist_ok=True)
yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))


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
    'Daily': {'interval': '1d', 'period': '1y'},
    'Weekly': {'interval': '1wk', 'period': '5y'},
    'Monthly': {'interval': '1mo', 'period': '10y'},
}


def normalize_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if not ticker:
        return ''
    if '.' in ticker or ticker.startswith('^'):
        return ticker
    return f'{ticker}.NS'


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


@st.cache_data(ttl=60 * 60, show_spinner=False)
def fetch_data(tickers: tuple[str, ...], interval: str, period: str) -> pd.DataFrame:
    data = yf.download(
        list(tickers),
        period=period,
        interval=interval,
        group_by='ticker',
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    return data


def get_ticker_data(raw_data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if not isinstance(raw_data.columns, pd.MultiIndex):
        return raw_data

    if ticker in raw_data.columns.get_level_values(0):
        return raw_data[ticker]

    if ticker in raw_data.columns.get_level_values(1):
        return raw_data.xs(ticker, axis=1, level=1)

    raise KeyError(f'No data returned for {ticker}')


def get_close_series(ticker_data: pd.DataFrame) -> pd.Series:
    if 'Close' not in ticker_data:
        raise KeyError('Close column missing')

    close = ticker_data['Close']
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    close = pd.to_numeric(close, errors='coerce').dropna()
    if close.empty:
        raise ValueError('Close series is empty')

    return close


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


def resample_data(close: pd.Series, interval: str) -> pd.Series:
    if interval == '1mo':
        return close.resample('ME').last().dropna()
    if interval == '1y':
        return close.resample('YE').last().dropna()
    return close


def resample_ohlc_data(ohlc: pd.DataFrame, interval: str) -> pd.DataFrame:
    rule = 'ME' if interval == '1mo' else 'YE'
    return ohlc.resample(rule).agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
    }).dropna()


def calculate_range_breakout(
    ohlc: pd.DataFrame,
    lookback: int,
    max_range_pct: float,
    breakout_buffer_pct: float,
    breakout_tolerance_pct: float,
    breakout_trigger: str,
) -> dict[str, object]:
    if len(ohlc) <= lookback:
        return {
            'Range Breakout': False,
            'Range %': 'N/A',
            'Breakout Level': 'N/A',
            'Trigger Price': 'N/A',
            'Distance %': 'N/A',
        }

    consolidation = ohlc.iloc[-lookback - 1:-1]
    latest = ohlc.iloc[-1]
    range_high = float(consolidation['High'].max())
    range_low = float(consolidation['Low'].min())

    if range_low <= 0:
        return {
            'Range Breakout': False,
            'Range %': 'N/A',
            'Breakout Level': 'N/A',
            'Trigger Price': 'N/A',
            'Distance %': 'N/A',
        }

    range_pct = ((range_high - range_low) / range_low) * 100
    breakout_level = range_high * (1 + breakout_buffer_pct / 100)
    trigger_column = 'High' if breakout_trigger == 'High' else 'Close'
    trigger_price = float(latest[trigger_column])
    effective_breakout_level = breakout_level * (1 - breakout_tolerance_pct / 100)
    distance_pct = ((trigger_price - breakout_level) / breakout_level) * 100
    is_tight_range = range_pct <= max_range_pct
    is_breakout = trigger_price >= effective_breakout_level

    return {
        'Range Breakout': bool(is_tight_range and is_breakout),
        'Range %': round(range_pct, 2),
        'Breakout Level': round(breakout_level, 2),
        'Trigger Price': round(trigger_price, 2),
        'Distance %': round(distance_pct, 2),
    }


def get_timeframe_config(timeframe: str) -> tuple[str, str]:
    config = TIMEFRAME_CONFIGS[timeframe]
    return config['interval'], config['period']


def make_scan_signature(
    tickers: list[str],
    timeframe: str,
    rsi_period: int,
    breakout_lookback: int,
    max_range_pct: float,
    breakout_buffer_pct: float,
    breakout_tolerance_pct: float,
    breakout_trigger: str,
) -> tuple:
    return (
        tuple(tickers),
        timeframe,
        rsi_period,
        breakout_lookback,
        float(max_range_pct),
        float(breakout_buffer_pct),
        float(breakout_tolerance_pct),
        breakout_trigger,
    )


def prepare_timeframe_ohlc(ticker_data: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    ohlc = get_ohlc_data(ticker_data)
    if timeframe == 'Monthly':
        ohlc = resample_ohlc_data(ohlc, '1mo')
    elif timeframe == 'Yearly':
        ohlc = resample_ohlc_data(ohlc, '1y')

    return ohlc


def add_rsi_to_ohlc(ohlc: pd.DataFrame, rsi_period: int) -> pd.DataFrame:
    ohlc = ohlc.copy()
    ohlc[f'RSI ({rsi_period})'] = calculate_rsi(ohlc['Close'], period=rsi_period)
    return ohlc.dropna()


def build_history_data(ticker: str, timeframe: str, rsi_period: int) -> pd.DataFrame:
    interval, period = get_timeframe_config(timeframe)
    raw_data = fetch_data((ticker,), interval, period)
    ohlc = prepare_timeframe_ohlc(get_ticker_data(raw_data, ticker), timeframe)
    return add_rsi_to_ohlc(ohlc, rsi_period)


def show_candlestick_chart(history_df: pd.DataFrame, ticker: str, rsi_period: int) -> None:
    rsi_column = f'RSI ({rsi_period})'
    chart_data = history_df.reset_index()
    date_column = chart_data.columns[0]
    chart_data = chart_data.rename(columns={date_column: 'Date', rsi_column: 'RSI'})
    chart_data['Direction'] = chart_data.apply(
        lambda row: 'Up' if row['Close'] >= row['Open'] else 'Down',
        axis=1,
    )

    base = alt.Chart(chart_data).encode(
        x=alt.X('Date:T', title=None),
        color=alt.Color(
            'Direction:N',
            scale=alt.Scale(domain=['Up', 'Down'], range=['#16865a', '#c23b38']),
            legend=None,
        ),
    )
    wick = base.mark_rule().encode(
        y=alt.Y('Low:Q', title='Price'),
        y2='High:Q',
    )
    body = base.mark_bar(size=8).encode(
        y='Open:Q',
        y2='Close:Q',
        tooltip=[
            alt.Tooltip('Date:T', title='Date'),
            alt.Tooltip('Open:Q', format='.2f'),
            alt.Tooltip('High:Q', format='.2f'),
            alt.Tooltip('Low:Q', format='.2f'),
            alt.Tooltip('Close:Q', format='.2f'),
        ],
    )

    rsi_chart = alt.Chart(chart_data).mark_line(color='#2563eb').encode(
        x=alt.X('Date:T', title=None),
        y=alt.Y('RSI:Q', title=rsi_column, scale=alt.Scale(domain=[0, 100])),
        tooltip=[
            alt.Tooltip('Date:T', title='Date'),
            alt.Tooltip('RSI:Q', title=rsi_column, format='.2f'),
        ],
    )

    st.altair_chart((wick + body).properties(height=420, title=f'{ticker} Candlestick Chart'), use_container_width=True)
    st.altair_chart(rsi_chart.properties(height=180, title=f'{ticker} RSI'), use_container_width=True)


def build_scan_results(
    tickers: list[str],
    timeframe: str,
    threshold: float,
    rsi_period: int,
    breakout_lookback: int,
    max_range_pct: float,
    breakout_buffer_pct: float,
    breakout_tolerance_pct: float,
    breakout_trigger: str,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    interval, period = get_timeframe_config(timeframe)
    raw_data = fetch_data(tuple(tickers), interval, period)
    results = []
    ohlc_cache = {}

    for ticker in tickers:
        try:
            ticker_data = get_ticker_data(raw_data, ticker)
            ohlc = prepare_timeframe_ohlc(ticker_data, timeframe)
            ohlc_cache[ticker] = ohlc

            close = ohlc['Close']

            rsi = calculate_rsi(close, period=rsi_period).dropna()
            if rsi.empty:
                raise ValueError(f'Not enough price history to calculate RSI ({rsi_period})')

            breakout = calculate_range_breakout(
                ohlc,
                breakout_lookback,
                max_range_pct,
                breakout_buffer_pct,
                breakout_tolerance_pct,
                breakout_trigger,
            )
            last_rsi = float(rsi.iloc[-1])
            last_close = float(close.iloc[-1])
            signal = 'At/above threshold' if last_rsi >= threshold else 'Below threshold'
            results.append({
                'Ticker': ticker.replace('.NS', ''),
                'Yahoo Ticker': ticker,
                'Timeframe': timeframe,
                'Last Close': round(last_close, 2),
                f'RSI ({rsi_period})': round(last_rsi, 2),
                'Threshold': threshold,
                'Signal': signal,
                'Status': 'OK',
                **breakout,
            })
        except Exception as exc:
            results.append({
                'Ticker': ticker.replace('.NS', ''),
                'Yahoo Ticker': ticker,
                'Timeframe': timeframe,
                'Last Close': 'N/A',
                f'RSI ({rsi_period})': 'N/A',
                'Threshold': threshold,
                'Signal': 'N/A',
                'Status': f'Error: {exc}',
                'Range Breakout': False,
                'Range %': 'N/A',
                'Breakout Level': 'N/A',
                'Trigger Price': 'N/A',
                'Distance %': 'N/A',
            })

    return pd.DataFrame(results), ohlc_cache


def build_multi_timeframe_rsi_results(
    tickers: list[str],
    rsi_period: int,
    daily_threshold: float,
    weekly_threshold: float,
    monthly_threshold: float,
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    raw_data_by_timeframe = {}
    ohlc_cache = {timeframe: {} for timeframe in TIMEFRAME_CONFIGS}

    for timeframe, config in TIMEFRAME_CONFIGS.items():
        raw_data_by_timeframe[timeframe] = fetch_data(
            tuple(tickers),
            config['interval'],
            config['period'],
        )

    rows = []
    for ticker in tickers:
        row = {
            'Ticker': ticker.replace('.NS', ''),
            'Yahoo Ticker': ticker,
            'Status': 'OK',
        }

        try:
            for timeframe in TIMEFRAME_CONFIGS:
                raw_data = raw_data_by_timeframe[timeframe]
                ohlc = get_ohlc_data(get_ticker_data(raw_data, ticker))
                ohlc_cache[timeframe][ticker] = ohlc

                rsi = calculate_rsi(ohlc['Close'], period=rsi_period).dropna()
                if rsi.empty:
                    raise ValueError(f'Not enough {timeframe.lower()} history to calculate RSI ({rsi_period})')

                row[f'{timeframe} Close'] = round(float(ohlc['Close'].iloc[-1]), 2)
                row[f'{timeframe} RSI'] = round(float(rsi.iloc[-1]), 2)

            row['Matches Thresholds'] = (
                row['Daily RSI'] >= daily_threshold
                and row['Weekly RSI'] >= weekly_threshold
                and row['Monthly RSI'] >= monthly_threshold
            )
        except Exception as exc:
            row.update({
                'Daily Close': 'N/A',
                'Daily RSI': 'N/A',
                'Weekly Close': 'N/A',
                'Weekly RSI': 'N/A',
                'Monthly Close': 'N/A',
                'Monthly RSI': 'N/A',
                'Matches Thresholds': False,
                'Status': f'Error: {exc}',
            })

        rows.append(row)

    return pd.DataFrame(rows), ohlc_cache


def make_multi_scan_signature(
    tickers: list[str],
    rsi_period: int,
    daily_threshold: float,
    weekly_threshold: float,
    monthly_threshold: float,
) -> tuple:
    return (
        tuple(tickers),
        rsi_period,
        float(daily_threshold),
        float(weekly_threshold),
        float(monthly_threshold),
    )


def main() -> None:
    st.set_page_config(page_title='YFinance RSI Scanner', layout='wide')
    st.title('Nifty 50 RSI Scanner')
    st.write('Fetch daily, monthly, or yearly price data from Yahoo Finance and scan Nifty 50 stocks above an RSI threshold.')

    with st.sidebar:
        st.header('Scanner Settings')
        tickers_input = st.text_area(
            'Tickers (comma separated)',
            value=', '.join(NIFTY50_SYMBOLS),
            height=180,
            help='NSE symbols are converted to Yahoo Finance symbols by adding .NS automatically.',
        )
        timeframe = st.selectbox('Timeframe', ['Daily', 'Monthly', 'Yearly'])
        rsi_period = st.number_input('RSI Period', min_value=2, max_value=100, value=14, step=1)
        use_rsi_filter = st.checkbox('RSI threshold filter', value=False)
        rsi_threshold = st.slider('RSI Threshold', min_value=0.0, max_value=100.0, value=70.0, step=0.5)
        use_breakout_filter = st.checkbox('Range breakout after consolidation', value=False)
        breakout_lookback = st.number_input('Consolidation candles', min_value=3, max_value=60, value=20, step=1)
        max_range_pct = st.slider('Max consolidation range %', min_value=1.0, max_value=30.0, value=15.0, step=0.5)
        breakout_trigger = st.selectbox('Breakout trigger', ['High', 'Close'])
        breakout_buffer_pct = st.slider('Breakout buffer %', min_value=0.0, max_value=5.0, value=0.0, step=0.1)
        breakout_tolerance_pct = st.slider('Near breakout tolerance %', min_value=0.0, max_value=5.0, value=0.0, step=0.1)

    tickers = [normalize_ticker(ticker) for ticker in tickers_input.split(',') if normalize_ticker(ticker)]
    if not tickers:
        st.warning('Enter at least one ticker symbol.')
        return

    current_scan_signature = make_scan_signature(
        tickers,
        timeframe,
        rsi_period,
        breakout_lookback,
        max_range_pct,
        breakout_buffer_pct,
        breakout_tolerance_pct,
        breakout_trigger,
    )

    if st.button('Run Scanner'):
        with st.spinner('Downloading data and calculating RSI...'):
            results, ohlc_cache = build_scan_results(
                tickers,
                timeframe,
                rsi_threshold,
                rsi_period,
                breakout_lookback,
                max_range_pct,
                breakout_buffer_pct,
                breakout_tolerance_pct,
                breakout_trigger,
            )
        st.session_state['scanner_results'] = results
        st.session_state['scanner_ohlc_cache'] = ohlc_cache
        st.session_state['scanner_signature'] = current_scan_signature
        st.session_state['scanner_timeframe'] = timeframe
        st.session_state['scanner_rsi_period'] = rsi_period

    if 'scanner_results' in st.session_state:
        if st.session_state.get('scanner_signature') != current_scan_signature:
            st.info('Scanner settings changed. Click Run Scanner to calculate fresh results for the current selection.')
            return

        results = st.session_state['scanner_results']
        ohlc_cache = st.session_state.get('scanner_ohlc_cache', {})
        timeframe = st.session_state['scanner_timeframe']
        rsi_period = st.session_state['scanner_rsi_period']
        rsi_column = f'RSI ({rsi_period})'
        matches = results[results['Status'].eq('OK')].copy()
        if use_rsi_filter:
            matches = matches[
                pd.to_numeric(matches[rsi_column], errors='coerce').ge(rsi_threshold)
            ].copy()
        if use_breakout_filter:
            matches = matches[matches['Range Breakout'].eq(True)].copy()

        st.subheader('Scanner Results')
        if matches.empty:
            active_filters = []
            if use_rsi_filter:
                active_filters.append(f'RSI at or above {rsi_threshold}')
            if use_breakout_filter:
                active_filters.append('range breakout after consolidation')
            message = 'No stocks found'
            if active_filters:
                message = f'{message} matching {" and ".join(active_filters)}'
            message = f'{message}.'
            st.info(message)
        else:
            st.metric('Total matching stocks', len(matches))
            display_columns = [
                'Ticker',
                'Yahoo Ticker',
                'Timeframe',
                'Last Close',
                rsi_column,
            ]
            if use_breakout_filter:
                display_columns.extend(['Range %', 'Breakout Level', 'Trigger Price', 'Distance %'])
            display_matches = matches[display_columns].reset_index(drop=True)
            table_event = st.dataframe(
                display_matches,
                use_container_width=True,
                hide_index=True,
                on_select='rerun',
                selection_mode='single-row',
                key='scanner_results_table',
            )

            selection = getattr(table_event, 'selection', {})
            selected_rows = selection.get('rows', []) if isinstance(selection, dict) else selection.rows

            if selected_rows:
                selected_stock = display_matches.iloc[selected_rows[0]]
                selected_ticker = selected_stock['Yahoo Ticker']
                st.subheader(f'{selected_stock["Ticker"]} Price and RSI')

                try:
                    with st.spinner(f'Loading chart for {selected_stock["Ticker"]}...'):
                        cached_ohlc = ohlc_cache.get(selected_ticker)
                        if cached_ohlc is not None:
                            history_df = add_rsi_to_ohlc(cached_ohlc, rsi_period)
                        else:
                            history_df = build_history_data(selected_ticker, timeframe, rsi_period)
                    show_candlestick_chart(history_df, selected_stock['Ticker'], rsi_period)
                except Exception as exc:
                    st.error(f'Could not load chart for {selected_ticker}: {exc}')
            else:
                st.info('Select a row in the table to show its price and RSI chart.')


if __name__ == '__main__':
    main()
