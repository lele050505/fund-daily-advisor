"""持仓盈亏精算、企业微信字节分段与主流程端到端单元测试。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from src.etf_benchmark import collect_benchmark_etf_flows, evaluate_entry_signals, map_fund_to_benchmark_etf
from src.gemini_advisor import apply_fee_protection_guard, build_advisor_prompt, parse_report_json
from src.main import run_pipeline
from src.portfolio import calculate_portfolio, resolve_confirm_nav
from src.wecom_notifier import notify_all, send_pushplus_markdown, send_wecom_markdown, split_markdown_by_bytes


def _sample_nav_df() -> pd.DataFrame:
    """构造测试用历史净值表。"""
    return pd.DataFrame(
        {
            "nav_date": ["2026-11-20", "2026-11-23", "2026-11-25", "2026-11-27", "2026-11-30"],
            "nav": [1.0000, 1.0500, 1.1000, 1.2000, 1.2500],
        }
    )


def test_resolve_confirm_nav_before_and_after_15():
    """验证 15:00 前后确认净值日期规则。"""
    nav_df = _sample_nav_df()

    # 15:00 前下单 -> 当日净值确认
    d0, n0 = resolve_confirm_nav(nav_df, "2026-11-23", after_15=0)
    assert d0 == "2026-11-23"
    assert n0 == 1.05

    # 15:00 后下单 -> 顺延下一交易日净值确认
    d1, n1 = resolve_confirm_nav(nav_df, "2026-11-23", after_15=1)
    assert d1 == "2026-11-25"
    assert n1 == 1.10

    # 周末下单（11-21 周六） -> 顺延到 11-23 周一确认
    d2, n2 = resolve_confirm_nav(nav_df, "2026-11-21", after_15=0)
    assert d2 == "2026-11-23"
    assert n2 == 1.05


def test_portfolio_multi_buy_sell_and_short_hold_warning(tmp_path: Path):
    """验证多笔买入合并、卖出扣减、在途资金与7天惩罚性赎回费警示。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "\n".join(
            [
                "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action",
                # 005827: 11-20 15:00前买入 1000（净值1.0，费率0） -> 1000份
                "005827,测试基金A,2026-11-20,0,1000,0.0,buy",
                # 005827: 11-27 15:00后买入 1250（顺延到11-30净值1.25） -> 1000份，总成本2250，总份额2000
                "005827,测试基金A,2026-11-27,1,1250,0.0,buy",
                # 012414: 11-20买入2000（净值1.0 -> 2000份），11-23卖出1050（净值1.05 -> 减1000份，剩余1000份成本1000）
                "012414,测试基金B,2026-11-20,0,2000,0.0,buy",
                "012414,测试基金B,2026-11-23,0,1050,0.0,sell",
                # 012414: 12-02刚下单500元，尚未出净值（在途待确认）
                "012414,测试基金B,2026-12-02,0,500,0.0,buy",
            ]
        ),
        encoding="utf-8",
    )

    nav_df = _sample_nav_df()

    def fake_nav(code: str) -> pd.DataFrame:
        return nav_df

    def fake_realtime(code: str):
        if code == "005827":
            return {
                "fund_code": "005827",
                "name": "测试基金A",
                "gsz": 1.30,
                "gszzl": 4.0,
                "gztime": "2026-12-02 14:15",
                "dwjz": 1.25,
                "jzrq": "2026-11-30",
            }
        return None  # 012414 模拟估值接口失败，降级使用最新确认净值 1.25

    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=fake_nav,
        realtime_provider=fake_realtime,
    )

    assert len(report.positions) == 2
    pos_a = next(p for p in report.positions if p.fund_code == "005827")
    pos_b = next(p for p in report.positions if p.fund_code == "012414")

    # 基金 A：2000份 * 1.30 盘中估值 = 2600.00，成本 2250.00，盈亏 +350.00
    # 最近确认买入在 11-30，到 12-02 仅 2 天，应触发不足 7 天预警
    assert pos_a.shares == 2000.0
    assert pos_a.cost_amount == 2250.0
    assert pos_a.market_value == 2600.0
    assert pos_a.pnl_amount == 350.0
    assert pos_a.price_source == "盘中估值"
    assert pos_a.hold_days == 2
    assert pos_a.short_hold_warning is True
    assert pos_a.fund_type == "场外A类"
    assert "1.50%" in pos_a.estimated_redemption_fee

    # 基金 B：1000份 * 1.25 确认净值 = 1250.00，成本 1000.00，盈亏 +250.00
    # 最近确认买入在 11-20，到 12-02 已持有 12 天，不触发 7 天预警，且有 500 元在途
    assert pos_b.shares == 1000.0
    assert pos_b.cost_amount == 1000.0
    assert pos_b.market_value == 1250.0
    assert pos_b.pnl_amount == 250.0
    assert pos_b.price_source == "最新确认净值"
    assert pos_b.hold_days == 12
    assert pos_b.short_hold_warning is False
    assert pos_b.pending_amount == 500.0

    # 验证 C 类满 7 天费率及提示词模板结构
    prompt_text = build_advisor_prompt(
        as_of_date="2026-12-02",
        market_summary="测试资金流",
        news_summary="测试热点",
        portfolio_report=report,
        as_of_datetime="2026-12-02 14:25",
    )
    assert "2026-12-02 14:25" in prompt_text
    assert "## 第一部分：人类可读实战战报" in prompt_text
    assert "### 1. 今日市场定调与昨日纠偏" in prompt_text
    assert "### 2. 持仓盈亏全景与风险雷达处置表" in prompt_text
    assert "### 3. 今日高胜率新机会推荐（仅列出得分 ≥ 80 分标的）" in prompt_text
    assert "## 第二部分：自动化系统解析数据" in prompt_text

    # 组合汇总
    assert report.total_cost == 3250.0
    assert report.total_market_value == 3850.0
    assert report.total_pnl == 600.0
    assert report.total_pending_amount == 500.0


def test_wecom_split_markdown_by_bytes():
    """验证企业微信 Markdown 按 UTF-8 字节严格分段与超长单行切分。"""
    short_msg = "## 今日简报\n一切正常"
    assert split_markdown_by_bytes(short_msg, max_bytes=3600) == [short_msg]

    # 构造约 7500 字节的中文多段落文本
    section = "## 模块标题\n" + ("这是一段用于测试中文UTF8字节长度切分的基金分析内容。\n" * 30)
    long_msg = "\n".join([section, section, section])
    parts = split_markdown_by_bytes(long_msg, max_bytes=3000)
    assert len(parts) >= 3
    for idx, part in enumerate(parts, start=1):
        assert part.startswith(f"**[{idx}/{len(parts)}]**")
        assert len(part.encode("utf-8")) <= 4096

    # 构造无换行的超长单行中文
    giant_line = "基金" * 2000  # 12000 字节
    giant_parts = split_markdown_by_bytes(giant_line, max_bytes=3000)
    assert len(giant_parts) >= 4
    for part in giant_parts:
        assert len(part.encode("utf-8")) <= 4096


def test_wecom_send_mock():
    """验证企业微信 Webhook 推送封装解析响应状态。"""
    fake_resp = MagicMock()
    fake_resp.json.return_value = {"errcode": 0, "errmsg": "ok"}
    fake_resp.raise_for_status.return_value = None

    ok, details = send_wecom_markdown(
        "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=test",
        "## 测试推送\n内容",
        post_func=lambda *args, **kwargs: fake_resp,
    )
    assert ok is True
    assert len(details) == 1


def test_pushplus_and_notify_all_mock():
    """验证 PushPlus 个人微信直推封装与 notify_all 多通道分发。"""
    fake_pp_resp = MagicMock()
    fake_pp_resp.json.return_value = {"code": 200, "msg": "请求成功"}
    fake_pp_resp.raise_for_status.return_value = None

    ok_pp, details_pp = send_pushplus_markdown(
        "fake-pushplus-token",
        "每日基金简报",
        "## 今日建议\n观望",
        post_func=lambda *args, **kwargs: fake_pp_resp,
    )
    assert ok_pp is True
    assert "推送成功" in details_pp[0]

    # 测试 notify_all 同时分发 PushPlus 与企业微信（或单独 PushPlus）
    def fake_multi(url, json=None, timeout=10):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if "pushplus" in url:
            resp.json.return_value = {"code": 200, "msg": "ok"}
        else:
            resp.json.return_value = {"errcode": 0, "errmsg": "ok"}
        return resp

    ok_all, details_all = notify_all(
        "每日简报",
        "正文内容",
        pushplus_token="fake-token",
        wecom_webhook_url="",
        post_func=fake_multi,
    )
    assert ok_all is True
    assert len(details_all) == 1
    assert "PushPlus" in details_all[0]


def test_end_to_end_pipeline_dry_run(tmp_path: Path, monkeypatch):
    """Mock 外部数据源跑通主流程，验证本地报告生成。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n005827,示例基金,2026-11-20,0,1000,0,buy\n",
        encoding="utf-8",
    )

    monkeypatch.setattr("src.main.collect_market_flow", lambda ref_date=None: {"summary_text": "模拟资金流", "benchmark_etf": {}})
    monkeypatch.setattr("src.main.collect_global_news", lambda: {"summary_text": "模拟全球新闻"})
    monkeypatch.setattr(
        "src.main.calculate_portfolio",
        lambda path, as_of_date=None, etf_benchmarks=None: calculate_portfolio(
            path,
            as_of_date=as_of_date,
            nav_provider=lambda _code: _sample_nav_df(),
            realtime_provider=lambda _code: None,
            etf_benchmarks=etf_benchmarks,
        ),
    )

    reports_dir = tmp_path / "reports"
    monkeypatch.setattr("src.config.DEFAULT_REPORTS_DIR", reports_dir)

    code_pre = run_pipeline(
        holdings_path=str(csv_file),
        dry_run=True,
        skip_llm=True,
        as_of_date=date(2026, 12, 2),
        run_mode="pre_close",
    )
    assert code_pre == 0
    saved_pre = reports_dir / "2026-12-02_pre_close.md"
    assert saved_pre.exists()
    content = saved_pre.read_text(encoding="utf-8")
    assert "005827" in content
    assert "模拟资金流" in content

    code_post = run_pipeline(
        holdings_path=str(csv_file),
        dry_run=True,
        skip_llm=True,
        as_of_date=date(2026, 12, 2),
        run_mode="post_close",
    )
    assert code_post == 0
    assert (reports_dir / "2026-12-02_post_close.md").exists()


def test_map_fund_to_benchmark_etf():
    """验证支付宝场外基金智能映射及显式 track_etf 覆盖逻辑。"""
    assert map_fund_to_benchmark_etf("国联安中证全指半导体产品与设备ETF联接C") == ("512480", "半导体ETF")
    assert map_fund_to_benchmark_etf("招商中证白酒指数(LOF)C") == ("512690", "酒ETF")
    assert map_fund_to_benchmark_etf("华泰柏瑞红利低波ETF联接C") == ("512890", "红利低波ETF")
    assert map_fund_to_benchmark_etf("易方达蓝筹精选混合") == ("510300", "沪深300ETF")
    # 显式指定 track_etf 时优先生效
    assert map_fund_to_benchmark_etf("某灵活配置混合", explicit_etf_code="518880") == ("518880", "黄金ETF")


def test_collect_benchmark_etf_flows_and_portfolio_binding(tmp_path: Path):
    """验证标杆 ETF 连续净流入打标以及持仓摘要联动映射。"""
    # 构造连续 4 个有效交易日（份额每日增加 1 亿份，收盘价 2.0 元 -> 每日净流入 +2 亿元）
    scale_by_day = {
        "20261126": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.0e9, 5.0e9]}),
        "20261127": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.1e9, 5.0e9]}),
        "20261130": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.2e9, 4.9e9]}),
        "20261201": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.3e9, 4.8e9]}),
    }

    def fake_scale(date_str: str) -> pd.DataFrame:
        if date_str not in scale_by_day:
            raise ValueError("非交易日")
        return scale_by_day[date_str]

    def fake_hist(symbol: str) -> pd.DataFrame:
        if symbol == "sh510300":
            return pd.DataFrame(
                {
                    "close": [2.04, 2.03, 2.02, 2.01, 2.00],
                    "amount": [1e8, 1e8, 1e8, 1e8, 1e8],
                }
            )
        return pd.DataFrame(
            {
                "close": [1.80, 1.85, 1.90, 1.95, 2.00],
                "amount": [1e8, 1e8, 1e8, 1e8, 1.5e8],
            }
        )

    bench = collect_benchmark_etf_flows(
        ref_date=date(2026, 12, 2),
        scale_provider=fake_scale,
        hist_provider=fake_hist,
    )
    assert bench["ok"] is True
    semi = bench["by_code"]["512480"]
    assert semi.consecutive_inflow_days == 3
    assert semi.net_inflow_1d_yi == 2.0
    assert semi.net_inflow_5d_yi == 6.0
    assert semi.signal_tag == "聪明钱连续建仓"

    hs300 = bench["by_code"]["510300"]
    assert hs300.signal_tag == "资金持续撤离"

    # 验证组合计算自动挂接标杆 ETF 资金面
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action,track_etf\n"
        "007301,国联安半导体ETF联接C,2026-11-20,0,1000,0,buy,\n",
        encoding="utf-8",
    )
    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=lambda _c: _sample_nav_df(),
        realtime_provider=lambda _c: None,
        etf_benchmarks=bench,
    )
    assert report.positions[0].mapped_etf_code == "512480"
    assert "聪明钱连续建仓" in report.summary_text
    assert "| 基金名称(代码) | 类别/公司 | 最近买入日 |" in report.summary_text


def test_fifo_partial_7days_redemption_fee(tmp_path: Path):
    """验证分批买入且部分满7天、部分不满7天时的 FIFO 精算与费率提示。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "\n".join(
            [
                "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action",
                # 11-20 买入 1000元 @1.0 -> 1000份（到12-02满12天）
                "007301,测试半导体联接C,2026-11-20,0,1000,0.0,buy",
                # 11-30 买入 1250元 @1.25 -> 1000份（到12-02仅2天）
                "007301,测试半导体联接C,2026-11-30,0,1250,0.0,buy",
            ]
        ),
        encoding="utf-8",
    )
    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=lambda _c: _sample_nav_df(),
        realtime_provider=lambda _c: None,
    )
    pos = report.positions[0]
    assert pos.shares == 2000.0
    assert pos.cost_amount == 2250.0
    assert pos.avg_cost_nav == 1.125
    assert pos.min_hold_days == 2
    assert pos.max_hold_days == 12
    assert pos.free_redeem_ratio == 50.0
    assert pos.fee_guard_status == "PARTIAL_7D"
    assert pos.unlock_date == "2026-12-07"
    assert pos.penalty_fee_yuan == round(1000.0 * 1.25 * 0.015, 2)
    assert "前50%份额满7天0.00%" in pos.estimated_redemption_fee


def test_hardcoded_fee_protection_guard_blocks_violation(tmp_path: Path):
    """验证 Python 硬编码费率守卫能准确识别并熔断对未满7天基金的违规转出建议。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n"
        "012414,招商中证白酒指数(LOF)C,2026-11-30,0,2000,0.0,buy\n",
        encoding="utf-8",
    )
    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=lambda _c: _sample_nav_df(),
        realtime_provider=lambda _c: None,
    )
    pos = report.positions[0]
    assert pos.fee_guard_status == "LOCKED_7D"
    assert pos.unlock_date == "2026-12-07"
    assert pos.penalty_fee_yuan == 30.0  # 2000 * 0.015

    # 模拟模型违规输出了对 012414 建议“转出”的表格行
    fake_llm_md = (
        "| 招商中证白酒指数(LOF)C(012414) | 2天 | +0.00 | 1.50% | 转出 | 70% | 建议今日全部赎回转出 |"
    )
    guarded = apply_fee_protection_guard(fake_llm_md, report)
    assert "触发硬编码熔断" in guarded
    assert "2026-12-07" in guarded
    assert "30.00 元" in guarded


def test_entry_threshold_gate_intersection_and_wait(tmp_path: Path):
    """验证开仓阈值门禁：连续>=3日流入且命中热点才触发买入，否则观望。"""
    scale_by_day = {
        "20261126": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.0e9, 5.0e9]}),
        "20261127": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.1e9, 5.1e9]}),
        "20261130": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.2e9, 5.0e9]}),
        "20261201": pd.DataFrame({"基金代码": ["512480", "510300"], "基金份额": [1.3e9, 5.1e9]}),
    }
    bench = collect_benchmark_etf_flows(
        ref_date=date(2026, 12, 2),
        scale_provider=lambda d: scale_by_day[d] if d in scale_by_day else (_ for _ in ()).throw(ValueError("x")),
        hist_provider=lambda _s: pd.DataFrame({"close": [1.97, 1.98, 2.00], "amount": [1e8, 1e8, 1e8]}),
    )

    # 1. 仅新闻提到“黄金”，但黄金未连续流入；半导体连续3日流入但新闻未提 -> 必须“观望（允许空仓）”
    news_miss = {"items": [{"source": "财联社", "title": "现货黄金大涨2%", "summary": ""}]}
    gate_miss = evaluate_entry_signals(bench, news_miss)
    assert gate_miss["triggered"] is False
    assert "观望" in gate_miss["decision"]

    # 2. 新闻命中“芯片/半导体” + 半导体连续3日净流入 + 位置健康 -> 90分>=80分，触发交集买入信号
    news_hit = {"items": [{"source": "财联社", "title": "国产存储芯片扩产加速", "summary": ""}]}
    gate_hit = evaluate_entry_signals(bench, news_hit)
    assert gate_hit["triggered"] is True
    assert gate_hit["decision"] == "触发新买入信号"
    assert gate_hit["signals"][0]["code"] == "512480"
    assert gate_hit["signals"][0]["score"] >= 80

    # 3. 门禁未触发时，后置守卫强制锁定“观望（允许空仓）”
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n", encoding="utf-8")
    empty_report = calculate_portfolio(csv_file, as_of_date=date(2026, 12, 2))
    guarded = apply_fee_protection_guard("## 3. 今日最佳可购买新方案\n观望", empty_report, entry_gate=gate_miss)
    assert "80分硬门槛拦截：观望（允许空仓" in guarded


def test_overbought_precheck_blocks_chasing():
    """验证预期差与涨跌幅前置核查：即使连续3日流入且命中热点，但短期暴涨透支时仍拦截观望。"""
    scale_by_day = {
        "20261126": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.0e9]}),
        "20261127": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.1e9]}),
        "20261130": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.2e9]}),
        "20261201": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.3e9]}),
    }
    # 模拟近期已连续暴涨：近1日 +4.0%，近5日 +15.0% -> 触发 OVERBOUGHT
    bench_hot = collect_benchmark_etf_flows(
        ref_date=date(2026, 12, 2),
        scale_provider=lambda d: scale_by_day[d] if d in scale_by_day else (_ for _ in ()).throw(ValueError("x")),
        hist_provider=lambda _s: pd.DataFrame(
            {"close": [1.80, 1.82, 1.85, 1.90, 2.00, 2.08], "amount": [1e8] * 6}
        ),
    )
    semi = bench_hot["by_code"]["512480"]
    assert semi.chase_risk_level == "OVERBOUGHT"
    assert "高位透支" in semi.expectation_gap_tag

    news_hit = {"items": [{"source": "财联社", "title": "半导体国产替代迎重大利好", "summary": ""}]}
    gate = evaluate_entry_signals(bench_hot, news_hit)
    assert gate["triggered"] is False
    assert "观望" in gate["decision"]
    assert len(gate["overbought_blocked"]) == 1
    assert "涨跌幅前置核查拦截" in gate["summary_text"]


def test_80_point_hard_threshold_allows_empty_position():
    """验证 80 分硬门槛：虽满足连续3日流入+1条热点且未暴涨，但位置偏高导致仅75分(<80)时允许空仓观望。"""
    scale_by_day = {
        "20261126": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.0e9]}),
        "20261127": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.1e9]}),
        "20261130": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.2e9]}),
        "20261201": pd.DataFrame({"基金代码": ["512480"], "基金份额": [1.3e9]}),
    }
    # 1.95 -> 2.00 (+2.56%) 属于 ELEVATED (15分)，+1条新闻(20分) + 资金(40分) = 75分 < 80分
    bench_elevated = collect_benchmark_etf_flows(
        ref_date=date(2026, 12, 2),
        scale_provider=lambda d: scale_by_day[d] if d in scale_by_day else (_ for _ in ()).throw(ValueError("x")),
        hist_provider=lambda _s: pd.DataFrame({"close": [1.90, 1.95, 2.00], "amount": [1e8] * 3}),
    )
    news_one = {"items": [{"source": "财联社", "title": "半导体行业会议召开", "summary": ""}]}
    gate = evaluate_entry_signals(bench_elevated, news_one)
    assert gate["triggered"] is False
    assert gate["decision"] == "观望（允许空仓）"
    assert gate["top_score"] == 75
    assert len(gate["score_blocked"]) == 1
    assert "80分硬门槛拦截" in gate["summary_text"]


def test_red_blue_adversarial_prompt_and_guard(tmp_path: Path):
    """验证红蓝对抗反方论证提示词与后置缺失预警守卫。"""
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n", encoding="utf-8")
    empty_report = calculate_portfolio(csv_file, as_of_date=date(2026, 12, 2))

    # 1. 放行门禁时，Prompt 必须包含红方立论/蓝方反驳/对抗裁决要求
    gate_pass = {
        "triggered": True,
        "decision": "触发新买入信号",
        "summary_text": "开仓门禁已放行：医药ETF(512010) 85分",
    }
    prompt_txt = build_advisor_prompt(
        as_of_date="2026-12-02",
        market_summary="资金流",
        news_summary="新闻",
        portfolio_report=empty_report,
        entry_gate=gate_pass,
    )
    assert "红方立论" in prompt_txt
    assert "蓝方反驳" in prompt_txt
    assert "对抗裁决" in prompt_txt

    # 2. 若 AI 输出只唱多买入而缺失蓝方反驳，后置守卫触发“反方论证缺失预警”
    one_sided_md = "## 3. 今日最佳可购买新方案\n强烈建议买入医药ETF，逻辑无懈可击。"
    warned = apply_fee_protection_guard(one_sided_md, empty_report, entry_gate=gate_pass)
    assert "反方论证缺失预警" in warned

    # 3. 若 AI 输出完整包含红蓝对抗论证，则不触发缺失预警
    balanced_md = (
        "## 3. 今日最佳可购买新方案\n"
        "- 🔴 红方立论：连续3日流入。\n"
        "- 🔵 蓝方反驳：需警惕反垄断监管新闻带来的短期情绪冲击与估值证伪风险。\n"
        "- ⚖️ 对抗裁决：轻仓试探。"
    )
    clean = apply_fee_protection_guard(balanced_md, empty_report, entry_gate=gate_pass)
    assert "反方论证缺失预警" not in clean


def test_conditional_prediction_prompt_and_absolute_guard(tmp_path: Path):
    """验证条件触发式预测提示词与后置绝对预测词拦截守卫。"""
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n", encoding="utf-8")
    empty_report = calculate_portfolio(csv_file, as_of_date=date(2026, 12, 2))

    # 1. Prompt 必须要求条件触发式剧本推演与回撤防守线
    prompt_txt = build_advisor_prompt(
        as_of_date="2026-12-02",
        market_summary="资金流",
        news_summary="新闻",
        portfolio_report=empty_report,
    )
    assert "条件触发式推演" in prompt_txt
    assert "回撤" in prompt_txt
    assert "否则" in prompt_txt

    # 2. 若 AI 输出出现“必涨/稳赚”等绝对预测词，后置守卫自动告警
    abs_md = "## 1. 全球热点与资金共振研判\n明日半导体必涨，可以放心满仓稳赚。"
    warned = apply_fee_protection_guard(abs_md, empty_report)
    assert "绝对预测风险提示（控回撤）" in warned
    assert "必涨" in warned

    # 3. 规范使用条件触发式表述时不触发误报
    cond_md = "## 1. 全球热点与资金共振研判\n若14:45前板块延续放量净流入则轻仓跟进，否则观望控制回撤。"
    clean = apply_fee_protection_guard(cond_md, empty_report)
    assert "绝对预测风险提示" not in clean


def test_fof_dynamic_trailing_stop_and_json_parser(tmp_path: Path):
    """验证 FOF 动态移动止盈（最高收益>=10%且回撤>=3.5%）、基金公司识别与双轨 JSON 解析。"""
    csv_file = tmp_path / "holdings.csv"
    csv_file.write_text(
        "fund_code,fund_name,buy_date,after_15,amount,fee_rate,action\n"
        "007301,国联安半导体ETF联接C,2026-11-20,0,1000,0.0,buy\n",
        encoding="utf-8",
    )
    # 买入净值 1.00 -> 持有期最高净值冲到 1.20 (+20%)，随后回落到最新净值 1.12 (+12%，回撤 8% >= 3.5%)
    nav_peak_drawdown = pd.DataFrame(
        {
            "nav_date": ["2026-11-20", "2026-11-25", "2026-11-30"],
            "nav": [1.0000, 1.2000, 1.1200],
        }
    )
    report = calculate_portfolio(
        csv_file,
        as_of_date=date(2026, 12, 2),
        nav_provider=lambda _c: nav_peak_drawdown,
        realtime_provider=lambda _c: None,
    )
    pos = report.positions[0]
    assert pos.fund_company == "国联安"
    assert pos.peak_return_pct == 20.0
    assert pos.drawdown_from_peak_pct == 8.0
    assert pos.trailing_stop_triggered is True
    assert "触发移动止盈" in report.summary_text

    guarded = apply_fee_protection_guard("## 战报\n维持持有。", report)
    assert "动态移动止盈触发" in guarded

    # 验证第二部分自动化 JSON 解析
    sample_report = """## 第一部分：人类可读实战战报
内容...
## 第二部分：自动化系统解析数据
```json
{
  "date": "2026-12-02",
  "market_regime": "轮动态",
  "max_position_pct": 60,
  "highest_alert_level": "ORANGE",
  "urgent_actions_count": 1,
  "top_buy_candidate": {"name": "无", "score": 0, "win_probability": "0%"}
}
```"""
    parsed = parse_report_json(sample_report)
    assert parsed is not None
    assert parsed["market_regime"] == "轮动态"
    assert parsed["highest_alert_level"] == "ORANGE"
    assert parsed["urgent_actions_count"] == 1
