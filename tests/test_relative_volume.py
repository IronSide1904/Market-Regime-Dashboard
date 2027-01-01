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
