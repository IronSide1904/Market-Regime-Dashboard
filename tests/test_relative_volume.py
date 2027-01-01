import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from volume import calculate_relative_volume, calculate_volume_metrics


def test_current_session_is_excluded_from_average():
    volume = pd.Series([100.0] * 20 + [300.0])
    assert calculate_relative_volume(volume, 20).iloc[-1] == 3.0


def test_needs_full_window_of_previous_sessions():
    assert math.isnan(calculate_relative_volume(pd.Series([100.0] * 20), 20).iloc[-1])


def test_zero_average_is_missing_not_infinite():
    assert math.isnan(calculate_relative_volume(pd.Series([0.0] * 20 + [50.0]), 20).iloc[-1])


def test_volume_metrics_use_previous_sessions():
    frame = pd.DataFrame({"Close": [10.0] * 61, "Volume": [100.0] * 60 + [300.0]})
    latest = calculate_volume_metrics(frame).iloc[-1]
    assert latest["Relative Volume 20D"] == 3.0
    assert latest["Relative Volume 50D"] == 3.0
    assert latest["Avg Volume 20D"] == 110.0


def test_screener_uses_the_shared_calculation():
    source = (Path(__file__).resolve().parents[1] / "screener.py").read_text(encoding="utf-8")
    assert source.count("calculate_relative_volume(volume, 20)") == 2
    assert "volume / volume.rolling(20).mean()" not in source


def test_20d_column_is_20_days_for_every_preset():
    from config import TIMEFRAME_PRESETS

    frame = pd.DataFrame({"Close": [10.0] * 300, "Volume": [float(100 + i % 37) for i in range(300)]})
    expected = calculate_relative_volume(frame["Volume"], 20).iloc[-1]
    for name, preset in TIMEFRAME_PRESETS.items():
        latest = calculate_volume_metrics(frame, timeframe_config=preset).iloc[-1]
        assert latest["Relative Volume 20D"] == expected, name
        medium = calculate_relative_volume(frame["Volume"], preset["volume_medium_window"]).iloc[-1]
        assert latest["Relative Volume Medium"] == medium, name


def test_finviz_cache_expires(monkeypatch):
    import finviz_fetcher

    calls = []
    monkeypatch.setattr(finviz_fetcher, "fetch_finviz_export", lambda **kwargs: calls.append(1) or pd.DataFrame({"Ticker": ["X"]}))
    now = [3600.0 * 1000]
    monkeypatch.setattr(finviz_fetcher.time, "time", lambda: now[0])
    finviz_fetcher._cached_export_for_period.cache_clear()
    finviz_fetcher._cached_normalized_export("1", "", "X")
    finviz_fetcher._cached_normalized_export("1", "", "X")
    assert len(calls) == 1
    now[0] += finviz_fetcher.FINVIZ_CONFIG["cache_minutes"] * 60
    finviz_fetcher._cached_normalized_export("1", "", "X")
    assert len(calls) == 2
    finviz_fetcher._cached_export_for_period.cache_clear()
