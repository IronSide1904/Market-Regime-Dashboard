import sys
import unittest
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SCREENER_PEER_MAP, SCREENER_THEME_GROUPS  # noqa: E402
from screener import (  # noqa: E402
    build_suggested_comparison_tickers,
    sync_suggested_tickers_to_ui,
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

    def test_sync_preserves_existing_user_edits_without_overwrite(self):
        suggested = build_suggested_comparison_tickers("AMD")
        st.session_state["sidebar_peer_override_text"] = "CUSTOM1, CUSTOM2"
        st.session_state["screener_edit_comparison_tickers"] = "CUSTOM3, CUSTOM4"

        sync_suggested_tickers_to_ui(suggested, overwrite_existing=False)

        self.assertEqual(st.session_state["sidebar_peer_override_text"], "CUSTOM1, CUSTOM2")
        self.assertEqual(st.session_state["screener_edit_comparison_tickers"], "CUSTOM3, CUSTOM4")


if __name__ == "__main__":
    unittest.main()
