"""Zero-shot Kronos walk-forward demo using public Bybit XAUTUSDT candles.

This is a forecast-quality experiment, not a trading strategy or investment signal.
It uses only closed candles and evaluates each forecast against later observations.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import io
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Make imports work both as a script under examples/ and as a pytest module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import Kronos, KronosPredictor, KronosTokenizer

API_URLS = [
    "https://api.bybit.eu/v5/market/kline",
    "https://api.bybit.com/v5/market/kline",
]
SYMBOL = "XAUTUSDT"
INTERVALS = {"1h": "60", "4h": "240"}
LOOKBACK = 256
PRED_LEN = 6
FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def fetch_bybit_klines(interval: str, limit: int = 800, symbol: str = SYMBOL) -> pd.DataFrame:
    """Fetch sorted, closed linear-contract candles from Bybit's public market API."""
    if interval not in INTERVALS:
        raise ValueError(f"Unsupported interval {interval!r}; choose from {tuple(INTERVALS)}")
    if not 300 <= limit <= 1000:
        raise ValueError("limit must be between 300 and 1000 candles")
    query = urlencode({
        "category": "linear", "symbol": symbol, "interval": INTERVALS[interval], "limit": limit,
    })
    payload = None
    failures = []
    for api_url in API_URLS:
        request = Request(api_url + "?" + query, headers={"User-Agent": "Kronos-WalkForward-Demo/1.0"})
        try:
            with urlopen(request, timeout=30) as response:
                candidate = json.loads(response.read().decode("utf-8"))
            if candidate.get("retCode") == 0 and candidate.get("result", {}).get("list"):
                payload = candidate
                break
            failures.append(f"{api_url}: retCode={candidate.get('retCode')} {candidate.get('retMsg')}")
        except (HTTPError, URLError, TimeoutError) as exc:
            failures.append(f"{api_url}: {exc}")
    if payload is None:
        raise RuntimeError("No Bybit public endpoint returned candles. " + " | ".join(failures))
    rows = payload.get("result", {}).get("list", [])
    if not rows:
        raise RuntimeError(f"Bybit returned no candles for {symbol} interval={interval}")

    frame = pd.DataFrame(rows, columns=[
        "start_ms", "open", "high", "low", "close", "volume", "turnover",
    ])
    frame["timestamp"] = pd.to_datetime(pd.to_numeric(frame["start_ms"]), unit="ms", utc=True)
    for column in ["open", "high", "low", "close", "volume", "turnover"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    frame = frame.rename(columns={"turnover": "amount"})
    frame = frame[FEATURES].dropna()

    interval_delta = pd.Timedelta(hours=1 if interval == "1h" else 4)
    # Bybit includes the currently-forming candle. Never use it in evaluation.
    now = pd.Timestamp.now(tz="UTC")
    frame = frame.loc[(frame.index + interval_delta) <= now]
    if len(frame) < LOOKBACK + PRED_LEN + 10:
        raise RuntimeError(f"Only {len(frame)} closed candles available; need at least {LOOKBACK + PRED_LEN + 10}")
    if not np.isfinite(frame[FEATURES].to_numpy(dtype=np.float64)).all():
        raise RuntimeError("Market data contains non-finite OHLCV values")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise RuntimeError("Market data contains non-positive prices")
    return frame


def fetch_binance_klines(interval: str, limit: int = 800, symbol: str = SYMBOL) -> pd.DataFrame:
    """Fallback to Binance USD-M futures public candles when Bybit blocks the runner."""
    query = urlencode({"symbol": symbol, "interval": interval, "limit": limit})
    failures = []
    for host in ["https://fapi.binance.com", "https://fapi1.binance.com"]:
        request = Request(host + "/fapi/v1/klines?" + query,
                          headers={"User-Agent": "Kronos-WalkForward-Demo/1.0"})
        try:
            with urlopen(request, timeout=30) as response:
                rows = json.loads(response.read().decode("utf-8"))
            if not isinstance(rows, list) or not rows:
                failures.append(f"{host}: empty or invalid response")
                continue
            frame = pd.DataFrame(rows, columns=[
                "start_ms", "open", "high", "low", "close", "volume", "close_ms",
                "amount", "trade_count", "taker_buy_volume", "taker_buy_amount", "ignore",
            ])
            frame["timestamp"] = pd.to_datetime(pd.to_numeric(frame["start_ms"]), unit="ms", utc=True)
            for column in ["open", "high", "low", "close", "volume", "amount"]:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame = frame.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
            frame = frame[FEATURES].dropna()
            delta = pd.Timedelta(hours=1 if interval == "1h" else 4)
            now = pd.Timestamp.now(tz="UTC")
            frame = frame.loc[(frame.index + delta) <= now]
            if len(frame) >= LOOKBACK + PRED_LEN + 10:
                return frame
            failures.append(f"{host}: only {len(frame)} closed candles")
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            failures.append(f"{host}: {exc}")
    raise RuntimeError("No Binance USD-M public endpoint returned candles. " + " | ".join(failures))


def fetch_binance_vision_klines(interval: str, symbol: str = SYMBOL) -> pd.DataFrame:
    """Download public monthly/daily USD-M futures kline archives (no API key)."""
    now = pd.Timestamp.now(tz="UTC")
    current_month = now.to_period("M")
    months = pd.period_range(end=current_month - 1, periods=6, freq="M")
    urls = []
    for month in months:
        name = f"{symbol}-{interval}-{month.year}-{month.month:02d}.zip"
        urls.append(f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/{interval}/{name}")
    for day in pd.date_range(current_month.start_time.tz_localize("UTC"), now.normalize() - pd.Timedelta(days=1), freq="D"):
        name = f"{symbol}-{interval}-{day:%Y-%m-%d}.zip"
        urls.append(f"https://data.binance.vision/data/futures/um/daily/klines/{symbol}/{interval}/{name}")

    frames = []
    failures = []
    for url in urls:
        try:
            request = Request(url, headers={"User-Agent": "Kronos-WalkForward-Demo/1.0"})
            with urlopen(request, timeout=30) as response:
                archive_bytes = response.read()
            with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
                if not csv_names:
                    failures.append(f"{url}: archive has no CSV")
                    continue
                with archive.open(csv_names[0]) as csv_file:
                    part = pd.read_csv(csv_file, header=None)
            if part.empty:
                continue
            part = part.iloc[:, :12]
            if part.shape[1] < 7:
                failures.append(f"{url}: unexpected kline column count {part.shape[1]}")
                continue
            part = part.rename(columns={
                0: "start_raw", 1: "open", 2: "high", 3: "low", 4: "close",
                5: "volume", 7: "amount",
            })
            timestamps = pd.to_numeric(part["start_raw"], errors="coerce")
            timestamps = timestamps.dropna()
            if timestamps.empty:
                continue
            unit = "us" if timestamps.abs().max() > 1e14 else "ms"
            part["timestamp"] = pd.to_datetime(pd.to_numeric(part["start_raw"], errors="coerce"),
                                                unit=unit, utc=True, errors="coerce")
            for column in ["open", "high", "low", "close", "volume", "amount"]:
                part[column] = pd.to_numeric(part[column], errors="coerce")
            frames.append(part[["timestamp"] + FEATURES].dropna())
        except HTTPError as exc:
            if exc.code != 404:
                failures.append(f"{url}: HTTP {exc.code}")
        except (URLError, TimeoutError, ValueError, zipfile.BadZipFile) as exc:
            failures.append(f"{url}: {exc}")

    if not frames:
        raise RuntimeError("Binance Vision archives unavailable. " + " | ".join(failures[-5:]))
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    frame = frame.drop_duplicates("timestamp").set_index("timestamp")[FEATURES].dropna()
    delta = pd.Timedelta(hours=1 if interval == "1h" else 4)
    frame = frame.loc[(frame.index + delta) <= now]
    frame = frame.tail(1000)
    if len(frame) < LOOKBACK + PRED_LEN + 10:
        raise RuntimeError(f"Binance Vision supplied only {len(frame)} closed candles for {symbol} {interval}")
    if not np.isfinite(frame.to_numpy(dtype=np.float64)).all() or (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise RuntimeError("Binance Vision candles contain invalid price/volume values")
    return frame


def forecast_one(predictor: KronosPredictor, history: pd.DataFrame, future_times: pd.DatetimeIndex,
                 pred_len: int, sample_count: int = 1) -> pd.DataFrame:
    history = history.tail(LOOKBACK)
    if len(history) != LOOKBACK or len(future_times) != pred_len:
        raise ValueError("Forecast input does not match the configured lookback/horizon")
    return predictor.predict(
        df=history[FEATURES],
        x_timestamp=pd.Series(history.index),
        y_timestamp=pd.Series(future_times),
        pred_len=pred_len,
        T=1.0,
        top_k=0,
        top_p=0.9,
        sample_count=sample_count,
        verbose=False,
    )


def metric_row(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray,
               origin_close: float) -> dict:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    origin_close = np.asarray(origin_close, dtype=np.float64)
    if origin_close.ndim == 0:
        origin_close = np.full(actual.shape, float(origin_close))
    if origin_close.shape != actual.shape:
        raise ValueError("origin_close must have one value per actual observation")
    return {
        "mae": float(np.mean(np.abs(predicted - actual))),
        "rmse": float(np.sqrt(np.mean(np.square(predicted - actual)))),
        "mape_pct": float(np.mean(np.abs((predicted - actual) / actual)) * 100.0),
        "directional_accuracy_pct": float(
            np.mean(np.sign(predicted - origin_close) == np.sign(actual - origin_close)) * 100.0
        ),
        "persistence_mae": float(np.mean(np.abs(baseline - actual))),
    }


def evaluate_interval(predictor: KronosPredictor, frame: pd.DataFrame, interval: str,
                      origins: int, pred_len: int, output_dir: Path) -> dict:
    n_rows = len(frame)
    first_origin = max(LOOKBACK - 1, n_rows - max(origins * pred_len * 2, 120) - pred_len)
    positions = np.linspace(first_origin, n_rows - pred_len - 1, num=origins, dtype=int)
    positions = np.unique(positions)
    records = []

    for number, origin_pos in enumerate(positions, start=1):
        history = frame.iloc[origin_pos - LOOKBACK + 1:origin_pos + 1]
        future = frame.iloc[origin_pos + 1:origin_pos + pred_len + 1]
        if len(history) != LOOKBACK or len(future) != pred_len:
            continue
        forecast = forecast_one(predictor, history, pd.DatetimeIndex(future.index), pred_len)
        origin_close = float(history["close"].iloc[-1])
        persistence = np.full(pred_len, origin_close, dtype=np.float64)
        ema20 = float(history["close"].ewm(span=20, adjust=False).mean().iloc[-1])
        ema_baseline = np.full(pred_len, ema20, dtype=np.float64)

        for horizon, timestamp in enumerate(future.index):
            records.append({
                "interval": interval,
                "origin_timestamp": history.index[-1].isoformat(),
                "target_timestamp": timestamp.isoformat(),
                "horizon_bars": horizon + 1,
                "origin_close": origin_close,
                "kronos_close": float(forecast["close"].iloc[horizon]),
                "actual_close": float(future["close"].iloc[horizon]),
                "persistence_close": float(persistence[horizon]),
                "ema20_close": float(ema_baseline[horizon]),
            })
        print(f"[{interval}] evaluated origin {number}/{len(positions)} at {history.index[-1]}")

    if not records:
        raise RuntimeError(f"No valid walk-forward forecasts produced for {interval}")
    result = pd.DataFrame(records)
    result.to_csv(output_dir / f"walkforward_{interval}.csv", index=False)

    actual = result["actual_close"].to_numpy()
    origin = result["origin_close"].to_numpy()
    last_history = frame.tail(LOOKBACK)
    delta = pd.Timedelta(hours=1 if interval == "1h" else 4)
    data_age_hours = max(
        0.0,
        (pd.Timestamp.now(tz="UTC") - (last_history.index[-1] + delta)).total_seconds() / 3600.0,
    )
    stale_after_hours = max(2.0, 2.0 * delta.total_seconds() / 3600.0)
    forecast_status = "HISTORICAL_ARCHIVE_ONLY" if data_age_hours > stale_after_hours else "RECENT_DATA"
    report = {
        "interval": interval,
        "symbol": SYMBOL,
        "forecast_horizon_bars": pred_len,
        "origins_evaluated": int(result["origin_timestamp"].nunique()),
        "forecast_observations": int(len(result)),
        "last_observed_candle_timestamp": frame.index[-1].isoformat(),
        "archive_data_age_hours_at_run": float(data_age_hours),
        "latest_forecast_status": forecast_status,
        "kronos": metric_row(actual, result["kronos_close"].to_numpy(),
                             result["persistence_close"].to_numpy(), origin),
        "persistence_baseline": {
            "mae": float(np.mean(np.abs(result["persistence_close"].to_numpy() - actual))),
            "rmse": float(np.sqrt(np.mean(np.square(result["persistence_close"].to_numpy() - actual)))),
        },
        "ema20_baseline": {
            "mae": float(np.mean(np.abs(result["ema20_close"].to_numpy() - actual))),
            "rmse": float(np.sqrt(np.mean(np.square(result["ema20_close"].to_numpy() - actual)))),
        },
    }

    # Plot the latest observed context and a genuinely future, not-yet-observed forecast.
    future_times = pd.date_range(last_history.index[-1] + delta, periods=pred_len, freq=delta)
    latest_forecast = forecast_one(predictor, last_history, future_times, pred_len)
    latest = pd.DataFrame({
        "timestamp": future_times,
        "forecast_origin": last_history.index[-1].isoformat(),
        "data_age_hours_at_run": data_age_hours,
        "forecast_status": forecast_status,
        "predicted_open": latest_forecast["open"].to_numpy(),
        "predicted_high": latest_forecast["high"].to_numpy(),
        "predicted_low": latest_forecast["low"].to_numpy(),
        "predicted_close": latest_forecast["close"].to_numpy(),
        "predicted_volume": latest_forecast["volume"].to_numpy(),
    })
    latest.to_csv(output_dir / f"latest_forecast_{interval}.csv", index=False)
    if forecast_status == "HISTORICAL_ARCHIVE_ONLY":
        print(f"[{interval}] latest archive candle is {data_age_hours:.1f} hours old; this forecast is historical, not live.")

    fig, ax = plt.subplots(figsize=(12, 6))
    recent = last_history.tail(100)
    ax.plot(recent.index, recent["close"], label="Observed close")
    ax.plot(latest["timestamp"], latest["predicted_close"], marker="o",
            linestyle="--", label="Kronos forecast from archive cutoff")
    ax.axvline(last_history.index[-1], linestyle=":", label="Archive forecast origin")
    suffix = " — STALE ARCHIVE" if forecast_status == "HISTORICAL_ARCHIVE_ONLY" else ""
    ax.set_title(f"Kronos zero-shot forecast — {SYMBOL} ({interval}){suffix}")
    ax.set_ylabel("USDT")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / f"forecast_{interval}.png", dpi=150)
    plt.close(fig)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", nargs="+", choices=list(INTERVALS), default=["1h", "4h"])
    parser.add_argument("--limit", type=int, default=800)
    parser.add_argument("--origins", type=int, default=20)
    parser.add_argument("--pred-len", type=int, default=PRED_LEN)
    parser.add_argument("--output-dir", default="demo-output")
    parser.add_argument("--sample-count", type=int, default=1)
    args = parser.parse_args()
    if args.origins < 2 or args.pred_len < 1 or args.pred_len > 24 or args.sample_count < 1:
        parser.error("origins must be >=2, pred-len 1..24, and sample-count >=1")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    print("Loading public pretrained Kronos-small model and base tokenizer...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").eval()
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small").eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)

    reports = []
    market_sources = {}
    for interval in args.intervals:
        print(f"Downloading {SYMBOL} {interval} closed candles from Bybit...")
        try:
            frame = fetch_bybit_klines(interval, args.limit)
            market_sources[interval] = "Bybit public V5 linear market kline API"
        except RuntimeError as bybit_error:
            print(f"Bybit endpoints unavailable ({bybit_error}); trying Binance USD-M futures public data.")
            try:
                frame = fetch_binance_klines(interval, args.limit)
                market_sources[interval] = "Binance USD-M futures public klines API"
            except RuntimeError as binance_api_error:
                print(f"Binance REST endpoints unavailable ({binance_api_error}); trying public historical archives.")
                frame = fetch_binance_vision_klines(interval)
                market_sources[interval] = "Binance Vision public USD-M futures kline archives"
        frame.to_csv(output_dir / f"market_data_{interval}.csv")
        reports.append(evaluate_interval(
            predictor, frame, interval, args.origins, args.pred_len, output_dir
        ))

    summary = {
        "experiment": "Kronos-small zero-shot walk-forward forecast evaluation",
        "symbol": SYMBOL,
        "market_data_sources_by_interval": market_sources,
        "model": "NeoQuasar/Kronos-small",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "device": "cpu",
        "lookback_bars": LOOKBACK,
        "sample_count": args.sample_count,
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "results": reports,
        "limitations": [
            "Forecast accuracy is not equivalent to trading profitability.",
            "No orders are placed; no strategy, fees, funding, spread, slippage, or market impact are simulated.",
            "The latest forecast is forward only from the last available archive candle; it may already be stale at run time.",
            "Binance Vision historical archives are delayed relative to live exchange feeds.",
            "Results cover one instrument and a recent sample, not an untouched long-term holdout.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Artifacts written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
