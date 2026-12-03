"""“预测-实际结果”自动回填账本单元测试。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.prediction_ledger import (
    backfill_ledger,
    format_weekly_ledger_markdown,
    format_yesterday_deviation,
    record_prediction,
)


def test_record_and_incremental_backfill_t1_to_t3(tmp_path: Path):
    """验证账本幂等写入、T+1 部分回填(PENDING) 及 T+3 闭环结算(SETTLED)。"""
    ledger_path = tmp_path / "prediction_ledger.csv"

    # 1. 记录三笔不同类型的历史预测（含一次同日重跑覆盖）
    record_prediction(
        ledger_path,
        pred_date="2026-11-30",
        run_mode="pre_close",
        market_regime="轮动态",
        alert_level="GREEN",
        signal_type="BUY",
        target_name="医药ETF",
        target_etf_code="512010",
        ai_score=85,
    )
    record_prediction(
        ledger_path,
        pred_date="2026-12-01",
        run_mode="post_close",
        market_regime="防守态",
        alert_level="ORANGE",
        signal_type="ALERT",
        target_name="半导体ETF",
        target_etf_code="512480",
        ai_score=45,
    )
    record_prediction(
        ledger_path,
        pred_date="2026-12-02",
        run_mode="pre_close",
        market_regime="轮动态",
        alert_level="GREEN",
        signal_type="WAIT",
        target_name="无",
        target_etf_code="510300",
        ai_score=65,
    )

    # 第一阶段：行情仅更新到 2026-12-01（11-30 的 BUY 只有 T+1，应保持 PENDING）
    def hist_day1(sym: str) -> pd.DataFrame:
        if sym == "sh512010":
            return pd.DataFrame({"date": ["2026-11-30", "2026-12-01"], "close": [1.00, 1.02]})
        return pd.DataFrame({"date": ["2026-11-30", "2026-12-01"], "close": [2.00, 1.98]})

    updated1 = backfill_ledger(ledger_path, hist_provider=hist_day1)
    assert updated1 == 1  # 11-30(pre_close) 更新 T+1；12-01(post_close) 需等待次日收盘方可成交

    dev_text = format_yesterday_deviation(ledger_path, "2026-12-02")
    assert dev_text is not None
    assert "实际T+1涨跌=+2.00%" in dev_text or "2026-12-01" in dev_text

    # 第二阶段：行情更新到 2026-12-07（11-30 与 12-01 post_close 均满成交后 T+3 应变为 SETTLED）
    def hist_day4(sym: str) -> pd.DataFrame:
        if sym == "sh512010":
            return pd.DataFrame(
                {
                    "date": ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"],
                    "close": [1.00, 1.02, 1.04, 1.08, 1.10],  # T+1 +2%, T+3 +8% -> 买入盈利
                }
            )
        if sym == "sh512480":
            return pd.DataFrame(
                {
                    "date": ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"],
                    "close": [2.00, 1.96, 1.94, 1.90, 1.85],  # post_close 按12-02收盘1.96成交，T+3(12-07) -5.61% -> 成功避险
                }
            )
        return pd.DataFrame(
            {
                "date": ["2026-12-02", "2026-12-03", "2026-12-04"],
                "close": [4.00, 4.02, 4.01],  # T+1 +0.5% -> 观望合理
            }
        )

    updated2 = backfill_ledger(ledger_path, hist_provider=hist_day4)
    assert updated2 == 3

    # 再次回填应无变化（已完成 SETTLED 的行不重复触发变动）
    updated3 = backfill_ledger(ledger_path, hist_provider=hist_day4)
    assert updated3 == 0

    weekly_md = format_weekly_ledger_markdown(ledger_path, end_date=date(2026, 12, 6), days=7)
    assert weekly_md is not None
    assert "100.0% (1/1)" in weekly_md
    assert "成功避险 1 次" in weekly_md
    assert "买入盈利(SETTLED)" in weekly_md
    assert "成功避险(SETTLED)" in weekly_md
    assert "观望合理(PENDING)" in weekly_md
