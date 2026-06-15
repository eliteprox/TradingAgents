"""Unit tests for trading-bot advisor layer (no live LLM calls)."""
from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_BOT_DIR = Path(__file__).resolve().parent.parent / "trading-bot"
if str(_BOT_DIR) not in sys.path:
    sys.path.insert(0, str(_BOT_DIR))

from advisor import (  # noqa: E402
    CachedLevelDecision,
    DecisionCache,
    DailyReport,
    RuleAction,
    TradeAdvisor,
    TradeDecision,
    is_report_stale,
    load_daily_report,
    price_change_pct,
    price_moved_enough,
    quick_refresh,
    rule_gate,
    save_daily_report,
)


def _sample_report(
    *,
    rating: str = "Hold",
    report_price: float = 2.0,
    generated_at: datetime | None = None,
) -> DailyReport:
    ts = generated_at or datetime.now(timezone.utc)
    return DailyReport(
        ticker="LPT-USD",
        trade_date="2026-06-14",
        generated_at=ts,
        rating=rating,
        report_price_usd=report_price,
        price_source="coingecko",
        market_report="RSI near oversold.",
        final_trade_decision=f"**Rating**: {rating}\n\nHold steady.",
    )


def _bot_config(**overrides):
    defaults = dict(
        ADVISOR_ENABLED=True,
        DAILY_REPORT_PATH="cache/daily_report.json",
        ADVISOR_PRICE_MOVE_PCT=3.0,
        ADVISOR_BLOCK_RATINGS=("Sell", "Underweight"),
        ADVISOR_STALE_HOURS=36,
        ADVISOR_DECISION_TTL_MIN=60,
        ADVISOR_QUICK_MODEL="claude-sonnet-4-6",
        GRID_LOWER_USD=1.50,
        GRID_UPPER_USD=2.10,
        PAPER_TRADING=True,
        __file__=str(_BOT_DIR / "config.py"),
        build_strategy_brief=lambda: "grid bot brief",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestPriceHelpers(unittest.TestCase):
    def test_price_moved_enough(self):
        self.assertTrue(price_moved_enough(2.06, 2.0, 3.0))
        self.assertFalse(price_moved_enough(2.04, 2.0, 3.0))

    def test_price_change_pct(self):
        self.assertAlmostEqual(price_change_pct(1.94, 2.0), -3.0)


class TestRuleGate(unittest.TestCase):
    def test_blocks_underweight(self):
        report = _sample_report(rating="Underweight")
        result = rule_gate(
            report,
            1.85,
            grid_lower=1.50,
            grid_upper=2.10,
            block_ratings=("Sell", "Underweight"),
            price_move_pct=3.0,
        )
        self.assertEqual(result.action, RuleAction.BLOCK)

    def test_allows_hold_in_range(self):
        report = _sample_report(rating="Hold", report_price=2.0)
        result = rule_gate(
            report,
            1.98,
            grid_lower=1.50,
            grid_upper=2.10,
            block_ratings=("Sell", "Underweight"),
            price_move_pct=3.0,
        )
        self.assertEqual(result.action, RuleAction.ALLOW)

    def test_escalates_on_large_drop(self):
        report = _sample_report(rating="Hold", report_price=2.0)
        result = rule_gate(
            report,
            1.90,
            grid_lower=1.50,
            grid_upper=2.10,
            block_ratings=("Sell", "Underweight"),
            price_move_pct=3.0,
        )
        self.assertEqual(result.action, RuleAction.ESCALATE)

    def test_blocks_outside_grid(self):
        report = _sample_report(rating="Buy")
        result = rule_gate(
            report,
            2.50,
            grid_lower=1.50,
            grid_upper=2.10,
            block_ratings=("Sell", "Underweight"),
            price_move_pct=3.0,
        )
        self.assertEqual(result.action, RuleAction.BLOCK)


class TestDecisionCache(unittest.TestCase):
    def test_reuses_within_ttl(self):
        report = _sample_report()
        cache = DecisionCache(ttl_minutes=60, price_move_pct=3.0)
        cache.put(1.80, TradeDecision.SKIP, report, 1.85, "blocked")
        hit = cache.get(1.80, report, 1.85)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.decision, TradeDecision.SKIP)

    def test_invalidates_on_price_move(self):
        report = _sample_report()
        cache = DecisionCache(ttl_minutes=60, price_move_pct=3.0)
        cache.put(1.80, TradeDecision.SKIP, report, 1.85, "blocked")
        self.assertIsNone(cache.get(1.80, report, 1.75))

    def test_clear_level(self):
        report = _sample_report()
        cache = DecisionCache(ttl_minutes=60, price_move_pct=3.0)
        cache.put(1.80, TradeDecision.PROCEED, report, 1.85, "ok")
        cache.clear_level(1.80)
        self.assertIsNone(cache.get(1.80, report, 1.85))


class TestReportIO(unittest.TestCase):
    def test_save_and_load(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "daily_report.json"
            payload = {
                "ticker": "LPT-USD",
                "trade_date": "2026-06-14",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "rating": "Hold",
                "report_price_usd": 1.85,
                "price_source": "coingecko",
                "market_report": "test",
                "final_trade_decision": "**Rating**: Hold",
            }
            save_daily_report(target, payload)
            report = load_daily_report(target)
            self.assertEqual(report.ticker, "LPT-USD")
            self.assertEqual(report.rating, "Hold")


class TestStaleReport(unittest.TestCase):
    def test_stale_when_old(self):
        old = datetime.now(timezone.utc) - timedelta(hours=40)
        report = _sample_report(generated_at=old)
        self.assertTrue(is_report_stale(report, 36))

    def test_fresh_when_recent(self):
        report = _sample_report()
        self.assertFalse(is_report_stale(report, 36))


class TestQuickRefresh(unittest.TestCase):
    def test_parses_proceed(self):
        class FakeResponse:
            content = "PROCEED\nReason: Grid level aligns with support."

        class FakeLLM:
            def invoke(self, _prompt):
                return FakeResponse()

        def factory(**_kwargs):
            return SimpleNamespace(get_llm=lambda: FakeLLM())

        report = _sample_report()
        result = quick_refresh(
            report,
            1.85,
            "grid summary",
            "strategy",
            quick_model="claude-sonnet-4-6",
            llm_factory=factory,
        )
        self.assertEqual(result.decision, TradeDecision.PROCEED)

    def test_fail_safe_live_skips(self):
        def factory(**_kwargs):
            raise RuntimeError("api down")

        report = _sample_report()
        result = quick_refresh(
            report,
            1.85,
            "grid summary",
            "strategy",
            quick_model="claude-sonnet-4-6",
            paper_trading=False,
            llm_factory=factory,
        )
        self.assertEqual(result.decision, TradeDecision.SKIP)


class TestTradeAdvisor(unittest.TestCase):
    def test_blocks_when_report_missing(self):
        advisor = TradeAdvisor(_bot_config())
        decision, reason = advisor.evaluate_buy(1.80, 1.85, "summary")
        self.assertEqual(decision, TradeDecision.SKIP)
        self.assertIn("missing", reason)

    def test_uses_cache_on_retrigger(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _bot_config(DAILY_REPORT_PATH="daily_report.json", __file__=tmp + "/config.py")
            Path(tmp, "config.py").write_text("# stub", encoding="utf-8")
            report_path = Path(tmp) / "daily_report.json"
            payload = {
                "ticker": "LPT-USD",
                "trade_date": "2026-06-14",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "rating": "Hold",
                "report_price_usd": 2.0,
                "price_source": "coingecko",
                "market_report": "ok",
                "final_trade_decision": "**Rating**: Hold",
            }
            save_daily_report(report_path, payload)

            advisor = TradeAdvisor(cfg)
            with mock.patch("advisor.quick_refresh") as quick:
                d1, _ = advisor.evaluate_buy(1.80, 1.98, "summary")
                d2, _ = advisor.evaluate_buy(1.80, 1.98, "summary")
                quick.assert_not_called()
            self.assertEqual(d1, TradeDecision.PROCEED)
            self.assertEqual(d2, TradeDecision.PROCEED)

    def test_escalate_calls_llm_once_then_caches(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _bot_config(DAILY_REPORT_PATH="daily_report.json", __file__=tmp + "/config.py")
            Path(tmp, "config.py").write_text("# stub", encoding="utf-8")
            report_path = Path(tmp) / "daily_report.json"
            payload = {
                "ticker": "LPT-USD",
                "trade_date": "2026-06-14",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "rating": "Hold",
                "report_price_usd": 2.0,
                "price_source": "coingecko",
                "market_report": "ok",
                "final_trade_decision": "**Rating**: Hold",
            }
            save_daily_report(report_path, payload)

            from advisor import RefreshResult

            advisor = TradeAdvisor(cfg)
            with mock.patch(
                "advisor.quick_refresh",
                return_value=RefreshResult(TradeDecision.SKIP, "too risky", from_llm=True),
            ) as quick:
                d1, _ = advisor.evaluate_buy(1.80, 1.90, "summary")
                d2, _ = advisor.evaluate_buy(1.80, 1.90, "summary")
                self.assertEqual(quick.call_count, 1)
            self.assertEqual(d1, TradeDecision.SKIP)
            self.assertEqual(d2, TradeDecision.SKIP)


class TestStrategyContext(unittest.TestCase):
    def test_appended_to_instrument_context(self):
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        graph = TradingAgentsGraph(config=DEFAULT_CONFIG.copy())
        with mock.patch.object(
            graph,
            "resolve_instrument_context",
            return_value="base context",
        ), mock.patch.object(
            graph.propagator,
            "create_initial_state",
            return_value={},
        ) as create_state, mock.patch.object(
            graph,
            "graph",
        ) as mock_graph:
            mock_graph.invoke.return_value = {
                "final_trade_decision": "**Rating**: Hold",
                "company_of_interest": "LPT-USD",
                "trade_date": "2026-06-14",
                "market_report": "",
                "sentiment_report": "",
                "news_report": "",
                "fundamentals_report": "",
                "investment_debate_state": {
                    "bull_history": "",
                    "bear_history": "",
                    "history": "",
                    "current_response": "",
                    "judge_decision": "",
                },
                "trader_investment_plan": "",
                "risk_debate_state": {
                    "aggressive_history": "",
                    "conservative_history": "",
                    "neutral_history": "",
                    "history": "",
                    "judge_decision": "",
                },
                "investment_plan": "",
            }
            with mock.patch.object(graph.memory_log, "get_past_context", return_value=""), \
                 mock.patch.object(graph.memory_log, "store_decision"), \
                 mock.patch.object(graph, "_log_state"):
                graph._run_graph(
                    "LPT-USD",
                    "2026-06-14",
                    asset_type="crypto",
                    strategy_context="grid bot on Arbitrum",
                )

        _, kwargs = create_state.call_args
        ctx = kwargs.get("instrument_context") or create_state.call_args[1].get("instrument_context")
        if ctx is None:
            ctx = create_state.call_args.kwargs["instrument_context"]
        self.assertIn("base context", ctx)
        self.assertIn("grid bot on Arbitrum", ctx)


if __name__ == "__main__":
    unittest.main()
