import sys
import unittest
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SCREENER_PEER_MAP, SCREENER_THEME_GROUPS  # noqa: E402
from screener import (  # noqa: E402
    _apply_screener_filters,
    _bucket_table_columns,
    _display_columns,
    _sort_screener,
    build_relative_peer_override_options,
    build_suggested_comparison_tickers,
    build_ticker_comparison_universe,
    get_comparison_universe_for_tab,
    sync_suggested_tickers_to_ui,
    validate_bucket_uniqueness,
)


class SuggestedTickersTests(unittest.TestCase):
    def setUp(self):
        st.session_state.clear()

    def test_amd_suggestions_use_manual_peer_map_first(self):
        suggested = build_suggested_comparison_tickers(
            target_ticker="AMD",
            peer_map=SCREENER_PEER_MAP,
            theme_groups=SCREENER_THEME_GROUPS,
            benchmark="QQQ",
            market_benchmark="SPY",
        )

        self.assertEqual(suggested["source"], "manual_peer_map")
        self.assertEqual(suggested["target"], "AMD")
        self.assertEqual(
            suggested["suggested_tickers"][:10],
            ["AMD", "NVDA", "INTC", "AVGO", "MRVL", "MU", "ARM", "QCOM", "TSM", "ASML"],
        )
        self.assertIn("QQQ", suggested["suggested_tickers"])
        self.assertIn("SPY", suggested["suggested_tickers"])

    def test_sync_writes_sidebar_without_benchmarks_and_screener_with_benchmarks(self):
        suggested = build_suggested_comparison_tickers("AMD")
        sync_suggested_tickers_to_ui(suggested, overwrite_existing=True)

        self.assertIn("AMD", st.session_state["sidebar_peer_override_text"])
        self.assertNotIn("QQQ", st.session_state["sidebar_peer_override_text"])
        self.assertIn("QQQ", st.session_state["screener_edit_comparison_tickers"])
        self.assertIn("SPY", st.session_state["screener_edit_comparison_tickers"])

    def test_hut_suggestions_are_populated_with_miner_buckets(self):
        suggested = build_suggested_comparison_tickers("HUT")

        self.assertEqual(suggested["source"], "manual_peer_map")
        self.assertTrue(suggested["manual_peer_map_hit"])
        self.assertEqual(suggested["theme"], "Bitcoin Miners")
        self.assertEqual(suggested["theme_proxy"], "IBIT")
        for ticker in ["HUT", "MARA", "RIOT", "CLSK", "IREN", "COIN", "MSTR", "IBIT", "BITB", "FBTC", "QQQ", "SPY"]:
            self.assertIn(ticker, suggested["suggested_tickers"])
        self.assertGreater(len(suggested["suggested_tickers"]), 3)
        self.assertEqual(suggested["buckets"]["Target"]["tickers"], ["HUT"])
        self.assertIn("MARA", suggested["buckets"]["Direct Peers"]["tickers"])
        self.assertEqual(suggested["buckets"]["Sector Peers"]["tickers"], [])
        self.assertIn("Sector classification", suggested["buckets"]["Sector Peers"]["warning"])
        self.assertIn("MARA", suggested["buckets"]["Industry Peers"]["tickers"])
        self.assertIn("COIN", suggested["buckets"]["Theme Peers"]["tickers"])
        self.assertIn("BITB", suggested["buckets"]["Theme Peers"]["tickers"])
        self.assertNotIn("HUT", suggested["buckets"]["Direct Peers"]["tickers"])
        self.assertNotIn("HUT", suggested["buckets"]["Industry Peers"]["tickers"])
        self.assertNotIn("HUT", suggested["buckets"]["Theme Peers"]["tickers"])
        self.assertEqual(suggested["buckets"]["Benchmarks"]["tickers"], ["QQQ", "SPY"])
        self.assertFalse(validate_bucket_uniqueness(suggested))

    def test_unknown_fallback_includes_benchmarks_not_target_only(self):
        suggested = build_suggested_comparison_tickers(
            "UNKNOWNX",
            peer_map={},
            theme_groups={},
            saved_watchlists={},
            benchmark="QQQ",
            market_benchmark="SPY",
        )

        self.assertEqual(suggested["suggested_tickers"], ["UNKNOWNX", "QQQ", "SPY"])
        self.assertEqual(suggested["buckets"]["Target"]["tickers"], ["UNKNOWNX"])
        self.assertEqual(suggested["buckets"]["Benchmarks"]["tickers"], ["QQQ", "SPY"])
        self.assertTrue(suggested["warnings"])

    def test_suggested_universe_feeds_comparison_tabs_before_screener_run(self):
        suggested = build_suggested_comparison_tickers("HUT")
        sync_suggested_tickers_to_ui(suggested, overwrite_existing=True)

        universe = get_comparison_universe_for_tab("Peers / Sector / Industry / Theme", "HUT")

        self.assertTrue(universe["available"])
        self.assertEqual(universe["source_label"], "Suggested comparison universe")
        self.assertEqual(universe["theme_proxy"], "IBIT")
        self.assertIn("MARA", universe["buckets"]["Direct Peers"])
        self.assertEqual(universe["buckets"]["Sector Peers"], [])
        self.assertIn("IBIT", universe["buckets"]["Theme Peers"])
        self.assertIn("Sector classification", universe["warning_by_bucket"]["Sector Peers"])

    def test_ticker_comparison_universe_uses_distinct_bucket_lists(self):
        universe = build_ticker_comparison_universe(
            target_ticker="HUT",
            peer_map=SCREENER_PEER_MAP,
            theme_groups=SCREENER_THEME_GROUPS,
            include_benchmarks=True,
        )

        self.assertEqual(universe["buckets"]["HUT"], ["Target"])
        self.assertIn("Direct Peer", universe["buckets"]["MARA"])
        self.assertIn("Industry Peer", universe["buckets"]["MARA"])
        self.assertNotIn("Sector Peer", universe["buckets"]["MARA"])
        self.assertIn("Theme Peer", universe["buckets"]["COIN"])
        self.assertIn("Benchmark", universe["buckets"]["QQQ"])

    def test_onds_suggestions_are_populated_with_drone_theme(self):
        suggested = build_suggested_comparison_tickers("ONDS")

        self.assertEqual(suggested["source"], "manual_peer_map")
        self.assertEqual(suggested["theme"], "Drones / Defense Tech")
        self.assertIn("RCAT", suggested["buckets"]["Direct Peers"]["tickers"])
        self.assertIn("AVAV", suggested["buckets"]["Industry Peers"]["tickers"])
        self.assertIn("JOBY", suggested["buckets"]["Theme Peers"]["tickers"])
        self.assertIn("ITA", suggested["buckets"]["Theme Peers"]["tickers"])
        self.assertEqual(suggested["buckets"]["Sector Peers"]["tickers"], [])
        self.assertIn("Sector classification", suggested["buckets"]["Sector Peers"]["warning"])
        self.assertIn("QQQ", suggested["suggested_tickers"])
        self.assertIn("SPY", suggested["suggested_tickers"])
        self.assertGreater(len(suggested["suggested_tickers"]), 3)

    def test_afrm_suggestions_are_populated_with_fintech_peers(self):
        suggested = build_suggested_comparison_tickers("AFRM")

        self.assertEqual(suggested["source"], "manual_peer_map")
        self.assertEqual(suggested["theme"], "Fintech / Digital Lending")
        self.assertIn("PYPL", suggested["buckets"]["Direct Peers"]["tickers"])
        self.assertIn("XYZ", suggested["buckets"]["Direct Peers"]["tickers"])
        self.assertIn("SOFI", suggested["buckets"]["Industry Peers"]["tickers"])
        self.assertIn("FINX", suggested["buckets"]["Theme Peers"]["tickers"])
        self.assertIn("QQQ", suggested["suggested_tickers"])
        self.assertIn("SPY", suggested["suggested_tickers"])
        self.assertGreater(len(suggested["suggested_tickers"]), 3)

        options = build_relative_peer_override_options("AFRM", suggested)
        self.assertIn("PYPL", options)
        self.assertIn("XYZ", options)
        self.assertIn("FINX", options)
        self.assertNotIn("AFRM", options)
        self.assertNotIn("QQQ", options)
        self.assertNotIn("SPY", options)

    def test_relative_peer_override_options_use_richer_suggestions(self):
        suggested = build_suggested_comparison_tickers("ONDS")

        options = build_relative_peer_override_options("ONDS", suggested)

        self.assertIn("RCAT", options)
        self.assertIn("AVAV", options)
        self.assertIn("ITA", options)
        self.assertIn("XAR", options)
        self.assertNotIn("ONDS", options)
        self.assertNotIn("QQQ", options)
        self.assertNotIn("SPY", options)

    def test_sync_replaces_thin_fallback_when_better_suggestions_exist(self):
        st.session_state["screener_edit_comparison_tickers"] = "ONDS, QQQ, SPY"
        st.session_state["sidebar_peer_override_text"] = "ONDS"
        previous = build_suggested_comparison_tickers(
            "ONDS",
            peer_map={},
            theme_groups={},
            saved_watchlists={},
        )
        sync_suggested_tickers_to_ui(previous, overwrite_existing=True)
        st.session_state["screener_edit_comparison_tickers"] = "ONDS, QQQ, SPY"
        st.session_state["sidebar_peer_override_text"] = "ONDS"

        suggested = build_suggested_comparison_tickers("ONDS")
        sync_suggested_tickers_to_ui(suggested, overwrite_existing=False)

        self.assertIn("RCAT", st.session_state["screener_edit_comparison_tickers"])
        self.assertIn("AVAV", st.session_state["screener_edit_comparison_tickers"])
        self.assertIn("RCAT", st.session_state["sidebar_peer_override_text"])

    def test_sync_preserves_existing_user_edits_without_overwrite(self):
        suggested = build_suggested_comparison_tickers("AMD")
        st.session_state["sidebar_peer_override_text"] = "CUSTOM1, CUSTOM2"
        st.session_state["screener_edit_comparison_tickers"] = "CUSTOM3, CUSTOM4"

        sync_suggested_tickers_to_ui(suggested, overwrite_existing=False)

        self.assertEqual(st.session_state["sidebar_peer_override_text"], "CUSTOM1, CUSTOM2")
        self.assertEqual(st.session_state["screener_edit_comparison_tickers"], "CUSTOM3, CUSTOM4")

    def test_sort_screener_updates_visible_rank(self):
        frame = pd.DataFrame(
            {
                "Ticker": ["A", "B", "C"],
                "Rank": [1, 2, 3],
                "Momentum Trend Score": [90, 60, 70],
                "Timeframe Return": [0.05, 0.20, -0.01],
            }
        )

        sorted_frame = _sort_screener(frame, "Timeframe Return")

        self.assertEqual(sorted_frame["Ticker"].tolist(), ["B", "A", "C"])
        self.assertEqual(sorted_frame["Rank"].tolist(), [1, 2, 3])

    def test_display_columns_hide_duplicate_market_benchmark(self):
        frame = pd.DataFrame(
            {
                "Rank": [1],
                "Ticker": ["PYPL"],
                "Bucket": ["Target"],
                "Momentum Trend Score": [82],
                "Label": ["Momentum Leader"],
                "Timeframe Return": [0.10],
                "RS vs Target": [0.0],
                "RS vs Benchmark": [0.08],
                "RS vs SPY": [0.08],
                "RS vs Theme": [0.04],
                "Trend": ["Uptrend"],
                "Volume": ["Strong"],
                "Risk": ["Normal"],
            }
        )

        display = _display_columns(frame, include_target=True, benchmark="QQQ", market_benchmark="QQQ")
        bucket_display = _bucket_table_columns(frame, benchmark="QQQ", market_benchmark="QQQ")

        self.assertIn("RS vs Benchmark", display.columns)
        self.assertNotIn("RS vs SPY", display.columns)
        self.assertNotIn("RS vs SPY", bucket_display.columns)

    def test_disabled_liquidity_filters_do_not_drop_missing_values(self):
        frame = pd.DataFrame(
            {
                "Ticker": ["A"],
                "Momentum Trend Score": [50],
                "Price": [pd.NA],
                "Dollar Volume": [pd.NA],
                "Distance 50D SMA": [0.0],
                "Distance 200D SMA": [0.0],
                "RS vs Benchmark": [0.0],
                "RS vs Theme": [0.0],
                "Risk Volatility Score": [0],
                "Volume Confirmation Score": [0],
            }
        )
        controls = {
            "min_score": 0,
            "min_price": 0,
            "min_dollar_volume": 0,
            "only_above_50d": False,
            "only_above_200d": False,
            "only_outperforming_benchmark": False,
            "only_outperforming_theme": False,
            "exclude_high_volatility": False,
            "exclude_weak_volume": False,
        }

        filtered = _apply_screener_filters(frame, controls)

        self.assertEqual(filtered["Ticker"].tolist(), ["A"])


if __name__ == "__main__":
    unittest.main()
