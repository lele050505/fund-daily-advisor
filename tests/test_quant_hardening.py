"""量化加固单元测试：利空极性排雷、缺失行情禁送分、数据健康熔断与硬风控底线覆写。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.etf_benchmark import BenchmarkETFMetric, collect_benchmark_etf_flows, evaluate_entry_signals
from src.gemini_advisor import apply_fee_protection_guard, enforce_python_alert_floor
from src.market_flow import compute_data_health
from src.portfolio import PortfolioReport, PositionSummary


def test_negative_news_polarity_blocks_entry():
    """命中制裁/出口管制/暴雷等利空快讯时，热点加分应归零且触发利空拦截。"""
    scale_by_day = {
        "20261126": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.0e9]}),
        "20261127": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.1e9]}),
        "20261130": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.2e9]}),
        "20261201": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.3e9]}),
    }
    bench = collect_benchmark_etf_flows(
        ref_date=date(2026, 12, 2),
        scale_provider=lambda d: scale_by_day[d] if d in scale_by_day else (_ for _ in ()).throw(ValueError("x")),
        hist_provider=lambda _s: pd.DataFrame({"close": [1.97, 1.98, 2.00], "amount": [1e8, 1e8, 1e8]}),
    )
    bad_news = {
        "items": [
            {"source": "财联社", "title": "半导体芯片板块遭遇出口管制升级，部分企业业绩暴雷", "summary": ""}
        ]
    }
    gate = evaluate_entry_signals(bench, bad_news)
    assert gate["triggered"] is False
    assert len(gate["negative_blocked"]) == 1
    assert gate["negative_blocked"][0]["score_breakdown"]["news"] == 0
    assert "利空极性排雷拦截" in gate["summary_text"]


def test_unknown_price_metric_never_gets_free_position_points():
    """行情缺失导致 pct 全为 None 时，chase_risk_level 必须为 UNKNOWN 且不得送出 30 分。"""
    scale_by_day = {
        "20261126": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.0e9]}),
        "20261127": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.1e9]}),
        "20261130": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.2e9]}),
        "20261201": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.3e9]}),
    }
    bench = collect_benchmark_etf_flows(
        ref_date=date(2026, 12, 2),
        scale_provider=lambda d: scale_by_day[d] if d in scale_by_day else (_ for _ in ()).throw(ValueError("x")),
        hist_provider=lambda _s: pd.DataFrame(),
    )
    semi = bench["by_code"]["512480"]
    assert semi.chase_risk_level == "UNKNOWN"

    good_news = {
        "items": [
            {"source": "财联社", "title": "半导体国产替代订单创新高", "summary": ""},
            {"source": "东财", "title": "存储芯片价格持续回暖", "summary": ""},
        ]
    }
    gate = evaluate_entry_signals(bench, good_news)
    assert gate["triggered"] is False
    assert gate["top_score"] < 80
    assert len(gate["overbought_blocked"]) == 1


def test_data_health_gate_blocks_entry_when_degraded():
    """当关键数据源健康度低于 50% 时，必须触发数据残缺熔断并禁止开仓。"""
    health = compute_data_health(
        market_data={"benchmark_etf": {"ok": True}, "etf": {"ok": False}, "sector_today": {"ok": False}},
        news_data={"count": 2},
    )
    assert health["ok"] is False
    assert health["score_pct"] == 25

    metric = BenchmarkETFMetric(
        code="512480",
        name="半导体ETF",
        category="行业",
        share_date="2026-12-01",
        latest_close=2.0,
        pct_1d=1.0,
        pct_3d=2.0,
        pct_5d=3.0,
        pct_20d=5.0,
        net_inflow_1d_yi=2.0,
        net_inflow_3d_yi=6.0,
        net_inflow_5d_yi=8.0,
        consecutive_inflow_days=3,
        volume_ratio=1.1,
        signal_tag="聪明钱连续建仓",
        chase_risk_level="HEALTHY",
        expectation_gap_tag="✅位置健康(具预期差)",
    )
    gate = evaluate_entry_signals(
        {"by_code": {"512480": metric}},
        {"items": [{"source": "财联社", "title": "芯片行业景气度回升，半导体设备大单落地", "summary": ""}, {"source": "东财", "title": "半导体晶圆厂产能满载", "summary": ""}]},
        data_health=health,
    )
    assert gate["triggered"] is False
    assert gate["decision"] == "观望（数据残缺熔断）"
    assert "触发数据残缺熔断" in gate["summary_text"]


def test_fee_guard_catches_multiline_and_synonym_sell():
    """7 天红线守卫应拦截换行分段或“落袋为安/减仓”等委婉卖出表达。"""
    pos = PositionSummary(
        fund_code="012414",
        fund_name="招商中证白酒指数(LOF)C",
        fund_type="指数基金",
        fund_company="招商基金",
        shares=2000.0,
        cost_amount=2000.0,
        avg_cost_nav=1.0,
        latest_nav=1.0,
        latest_nav_date="2026-12-02",
        current_price=1.0,
        price_source="最新确认净值",
        estimate_pct=None,
        market_value=2000.0,
        pnl_amount=0.0,
        pnl_pct=0.0,
        min_hold_days=2,
        fee_guard_status="LOCKED_7D",
        unlock_date="2026-12-07",
        penalty_fee_yuan=30.0,
    )
    report = PortfolioReport(
        as_of_date="2026-12-02",
        total_cost=2000.0,
        total_market_value=2000.0,
        total_pnl=0.0,
        total_pnl_pct=0.0,
        total_pending_amount=0.0,
        positions=[pos],
        summary_text="持仓",
    )
    sneaky_md = "### 招商中证白酒指数(LOF)C(012414)\n明日早盘趁反弹先落袋为安，减仓一半锁定收益。"
    guarded = apply_fee_protection_guard(sneaky_md, report)
    assert "触发硬编码熔断" in guarded
    assert "2026-12-07" in guarded


def test_enforce_python_alert_floor_overrides_green_on_trailing_stop():
    """即使模型 JSON 返回 GREEN，若持仓触发移动止盈，Python 必须强制升格为 ORANGE。"""
    pos = PositionSummary(
        fund_code="007301",
        fund_name="半导体联接C",
        fund_type="指数基金",
        fund_company="国联安基金",
        shares=1000.0,
        cost_amount=1000.0,
        avg_cost_nav=1.0,
        latest_nav=1.15,
        latest_nav_date="2026-12-02",
        current_price=1.15,
        price_source="最新确认净值",
        estimate_pct=None,
        market_value=1150.0,
        pnl_amount=150.0,
        pnl_pct=15.0,
        peak_return_pct=20.0,
        drawdown_from_peak_pct=5.0,
        trailing_stop_triggered=True,
    )
    report = PortfolioReport(
        as_of_date="2026-12-02",
        total_cost=1000.0,
        total_market_value=1150.0,
        total_pnl=150.0,
        total_pnl_pct=15.0,
        total_pending_amount=0.0,
        positions=[pos],
        summary_text="持仓",
    )
    lvl, urgent_cnt = enforce_python_alert_floor(
        {"highest_alert_level": "GREEN", "urgent_actions_count": 0},
        report,
        data_health={"ok": True},
    )
    assert lvl == "ORANGE"
    assert urgent_cnt >= 1
