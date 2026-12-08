"""量化加固单元测试：利空极性排雷、缺失行情禁送分、数据健康熔断与硬风控底线覆写。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.etf_benchmark import BenchmarkETFMetric, collect_benchmark_etf_flows, evaluate_entry_signals
from src.gemini_advisor import apply_fee_protection_guard, enforce_python_alert_floor
from src.market_flow import compute_data_health
from src.portfolio import PortfolioReport, PositionSummary, calculate_portfolio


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


def test_confirmed_nav_overrides_intraday_estimate_in_portfolio(tmp_path: Path):
    """今日确认净值已公布时，晚间核算必须优先使用真实净值而非盘中估值。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n"
        "005827,易方达蓝筹精选混合,2026-11-20,0,1000,0.0,buy\n",
        encoding="utf-8",
    )
    nav_df = pd.DataFrame(
        {
            "nav_date": ["2026-11-20", "2026-12-02"],
            "nav": [1.0000, 1.1200],
        }
    )
    fake_rt = {"fund_code": "005827", "gsz": 1.0500, "gszzl": -5.0, "gztime": "2026-12-02 15:00", "dwjz": 1.10, "jzrq": "2026-12-01"}

    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=lambda _c: nav_df,
        realtime_provider=lambda _c: fake_rt,
    )
    pos = report.positions[0]
    assert pos.price_source == "最新确认净值"
    assert pos.current_price == 1.12
    assert pos.pnl_pct == 12.0


def test_real_peak_return_not_distorted_by_averaging_down(tmp_path: Path):
    """先高位买再低位补仓时，真实组合峰值收益率按逐日持仓重算，不会误触发移动止盈。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "\n".join(
            [
                "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action",
                # 11-20 @1.08 买 1080元 -> 1000份；此时哪怕 11-20 是高位，组合当时峰值=0%
                "007301,测试半导体联接C,2026-11-20,0,1080,0.0,buy",
                # 11-25 @0.90 补仓 900元 -> 1000份；平均成本被拉低到 0.99，总成本1980，总份额2000
                "007301,测试半导体联接C,2026-11-25,0,900,0.0,buy",
            ]
        ),
        encoding="utf-8",
    )
    # 11-20=1.08, 11-25=0.90, 12-02=1.00 -> 当前总市值2000, 真实盈利+1.01%; 旧算法误用 1.08/0.99-1=+9.09%(且若曾1.10则直接>=10%误报止盈)
    nav_df = pd.DataFrame(
        {
            "nav_date": ["2026-11-20", "2026-11-25", "2026-12-02"],
            "nav": [1.1000, 0.9000, 1.0000],
        }
    )
    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=lambda _c: nav_df,
        realtime_provider=lambda _c: None,
    )
    pos = report.positions[0]
    assert pos.peak_return_pct < 10.0
    assert pos.trailing_stop_triggered is False


def test_cash_fund_exempt_from_7d_penalty_lock(tmp_path: Path):
    """货币基金持有不足 7 天不应触发 LOCKED_7D 或 1.5% 惩罚性赎回费。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n"
        "000198,天弘余额宝货币A,2026-11-30,0,5000,0.0,buy\n",
        encoding="utf-8",
    )
    nav_df = pd.DataFrame({"nav_date": ["2026-11-30", "2026-12-02"], "nav": [1.0, 1.0001]})
    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=lambda _c: nav_df,
        realtime_provider=lambda _c: None,
    )
    pos = report.positions[0]
    assert pos.fee_guard_status == "UNLOCKED"
    assert pos.penalty_fee_yuan == 0.0
    assert pos.short_hold_warning is False
    assert "免惩罚费" in pos.estimated_redemption_fee


def test_post_close_ledger_eliminates_lookahead_and_supports_sz_etf(tmp_path: Path):
    """post_close 账本应以次日收盘为成交基准、+0.10%扣费不判盈利，且 159xxx 自动走 sz 前缀。"""
    from src.prediction_ledger import backfill_ledger, record_prediction, _load_rows

    ledger_path = tmp_path / "ledger.csv"
    record_prediction(
        ledger_path,
        pred_date="2026-12-01",
        run_mode="post_close",
        market_regime="轮动态",
        alert_level="GREEN",
        signal_type="BUY",
        target_name="创业板ETF",
        target_etf_code="159915",
        ai_score=84,
    )
    seen_symbols: list[str] = []

    def fake_hist(sym: str) -> pd.DataFrame:
        seen_symbols.append(sym)
        return pd.DataFrame(
            {
                "date": ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"],
                # 若错用 12-01(1.00) 为基准则 T+3 会算出 +10.00% 虚高盈利；实际 12-02 才成交(2.000)，12-07 为 2.002 (+0.10%)
                "close": [1.000, 2.000, 2.001, 2.001, 2.002],
            }
        )

    backfill_ledger(ledger_path, hist_provider=fake_hist)
    assert seen_symbols == ["sz159915"]
    rows = _load_rows(ledger_path)
    assert rows[0]["base_close"] == "2.0000"
    assert rows[0]["ret_3d_pct"] == "+0.10"
    assert rows[0]["outcome"] == "微幅平盘(扣费打平)"
    assert rows[0]["status"] == "SETTLED"


def test_call_gemini_with_fallback_shared_by_evolution(monkeypatch):
    """公共 call_gemini_with_fallback 在 503 下应自动重试并平滑降级至 gemini-3.5-flash-lite。"""
    from types import SimpleNamespace
    from src import gemini_advisor

    calls: list[str] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append(model)
            if model in {"gemini-3.8-flash"}:
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(text="降级生成成功")

    monkeypatch.setattr(gemini_advisor.time, "sleep", lambda _s: None)
    text, used_model = gemini_advisor.call_gemini_with_fallback(
        api_key="fake-key",
        model="gemini-3.8-flash",
        prompt="test",
        system_instruction="sys",
        client_factory=lambda api_key: SimpleNamespace(models=FakeModels()),
    )
    assert calls == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert used_model == "gemini-3.5-flash-lite"
    assert text == "降级生成成功"


def test_clause_scoped_polarity_and_negation_exemption():
    """并列快讯不连坐误杀、澄清否定短语豁免、且“人力资源”不误匹配有色金属ETF。"""
    from src.etf_benchmark import _classify_news_polarity, map_fund_to_benchmark_etf

    # 1. 并列句：煤炭大跌不应误杀同条快讯中的半导体大涨
    mixed = "今日煤炭板块大跌2%；半导体设备订单大涨超预期。"
    assert _classify_news_polarity(mixed, hit_keywords=["半导体"]) == "POSITIVE_OR_NEUTRAL"

    # 2. 澄清/否定豁免：“解除制裁”不应被当成负面利空
    relief = "海外正式解除制裁，芯片供应链恢复正常。"
    assert _classify_news_polarity(relief, hit_keywords=["芯片"]) == "POSITIVE_OR_NEUTRAL"

    # 3. 泛词剔除：“人力资源”不应误映射到 512400 有色金属ETF
    code, _ = map_fund_to_benchmark_etf("某人力资源服务主题混合")
    assert code != "512400"


def test_partial_7d_blocks_full_liquidation():
    """PARTIAL_7D 仅部分份额满 7 天时，模型建议“全部清仓”必须触发硬编码拦截。"""
    pos = PositionSummary(
        fund_code="007301",
        fund_name="国联安中证全指半导体ETF联接C",
        fund_type="场外联接",
        fund_company="国联安",
        shares=2000.0,
        cost_amount=2000.0,
        avg_cost_nav=1.0,
        latest_nav=1.0,
        latest_nav_date="2026-12-08",
        current_price=1.0,
        price_source="最新确认净值",
        estimate_pct=None,
        market_value=2000.0,
        pnl_amount=0.0,
        pnl_pct=0.0,
        min_hold_days=2,
        max_hold_days=12,
        free_redeem_ratio=40.0,
        fee_guard_status="PARTIAL_7D",
        unlock_date="2026-12-13",
        penalty_fee_yuan=18.0,
    )
    report = PortfolioReport(
        as_of_date="2026-12-08",
        total_cost=2000.0,
        total_market_value=2000.0,
        total_pnl=0.0,
        total_pnl_pct=0.0,
        total_pending_amount=0.0,
        positions=[pos],
        summary_text="持仓",
    )
    bad_md = "| 国联安中证全指半导体ETF联接C(007301) | 2天 | +0.00 | 0% | 橙色 | 40% | 建议全部清仓 | 注意风险 |"
    guarded = apply_fee_protection_guard(bad_md, report)
    assert "拦截部分锁仓越界清仓" in guarded
    assert "2026-12-13" in guarded


def test_resolve_wait_target_code_maps_candidate_etf():
    """WAIT 模式下若候选为“恒生科技ETF”，应反查映射为 513130 而非硬编码 510300。"""
    from src.main import _resolve_wait_target_code

    assert _resolve_wait_target_code("恒生科技ETF", None) == "513130"
    assert _resolve_wait_target_code("黄金ETF", None) == "518880"
    assert _resolve_wait_target_code("无", None) == "510300"


def test_call_gemini_with_fallback_enforces_wall_budget_and_http_options(monkeypatch):
    """验证客户端工厂接收到带 timeout 的 http_options，且超过总耗时预算时立即熔断。"""
    from types import SimpleNamespace
    import pytest
    from src import gemini_advisor

    captured_opts: list[object] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            raise RuntimeError("503 UNAVAILABLE")

    def spy_factory(*, api_key, http_options=None):
        captured_opts.append(http_options)
        return SimpleNamespace(models=FakeModels())

    # 模拟时间瞬间超过 max_wall_seconds=10.0，验证快速抛出 TimeoutError
    ticks = iter([0.0, 0.5, 15.0])
    monkeypatch.setattr(gemini_advisor.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(gemini_advisor.time, "sleep", lambda _s: None)

    with pytest.raises(TimeoutError):
        gemini_advisor.call_gemini_with_fallback(
            api_key="fake-key",
            model="gemini-3.8-flash",
            prompt="test",
            system_instruction="sys",
            client_factory=spy_factory,
            max_wall_seconds=10.0,
        )

    assert len(captured_opts) == 1
    assert getattr(captured_opts[0], "timeout", None) == gemini_advisor.REQUEST_TIMEOUT_MS


