"""每月一次“架构级大体检”单元测试。"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from src.monthly_audit import (
    audit_codebase_and_prompt_health,
    build_monthly_ledger_analytics,
    run_monthly_audit,
)
from src.prediction_ledger import LEDGER_COLUMNS


def _write_ledger(path: Path, rows: list[dict[str, str]]) -> None:
    """写入测试用账本 CSV。"""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in LEDGER_COLUMNS})


def test_build_monthly_ledger_analytics_and_health_check(tmp_path: Path):
    """验证 30 天分市场状态胜率统计与提示词膨胀检测。"""
    ledger_path = tmp_path / "prediction_ledger.csv"
    _write_ledger(
        ledger_path,
        [
            {
                "date": "2026-11-15",
                "run_mode": "pre_close",
                "market_regime": "轮动态",
                "alert_level": "GREEN",
                "signal_type": "BUY",
                "target_name": "医药ETF",
                "target_etf_code": "512010",
                "ai_score": "85",
                "ret_3d_pct": "+4.20",
                "outcome": "买入盈利",
                "status": "SETTLED",
            },
            {
                "date": "2026-11-20",
                "run_mode": "post_close",
                "market_regime": "防守态",
                "alert_level": "ORANGE",
                "signal_type": "ALERT",
                "target_name": "半导体ETF",
                "target_etf_code": "512480",
                "ai_score": "40",
                "ret_3d_pct": "-3.50",
                "outcome": "成功避险",
                "status": "SETTLED",
            },
            {
                "date": "2026-11-25",
                "run_mode": "pre_close",
                "market_regime": "轮动态",
                "alert_level": "GREEN",
                "signal_type": "WAIT",
                "target_name": "无",
                "target_etf_code": "510300",
                "ai_score": "65",
                "ret_3d_pct": "+0.50",
                "outcome": "观望合理",
                "status": "SETTLED",
            },
        ],
    )

    analytics = build_monthly_ledger_analytics(ledger_path, end_date=date(2026, 12, 1), days=30)
    assert "共 3 条记录" in analytics
    assert "空仓观望率 `33.3%`" in analytics
    assert "100.0% (1/1)" in analytics
    assert "成功避险 1 次" in analytics
    assert "| 轮动态 | 2 | 2 | 100.0% | +2.35% |" in analytics

    # 验证提示词字数膨胀告警（超过 2500 字触发亮黄灯）
    bloated_prompt = tmp_path / "master_prompt.md"
    bloated_prompt.write_text("# Role\n" + ("冗余条款内容。" * 450), encoding="utf-8")
    health_md = audit_codebase_and_prompt_health(prompt_path=bloated_prompt)
    assert "亮黄灯" in health_md


def test_run_monthly_audit_skip_llm_and_refactor_pr_isolation(tmp_path: Path, monkeypatch):
    """验证月度体检干跑归档及重构版 Prompt 仅写候选文件、不直接覆盖生产代码。"""
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr("src.config.DEFAULT_REPORTS_DIR", reports_dir)

    prod_prompt = tmp_path / "master_prompt.md"
    prod_prompt.write_text("# Role\n原生产主提示词", encoding="utf-8")
    refactor_file = tmp_path / "master_prompt_monthly_refactor.md"

    # 1. --skip-llm 模式下生成快照版月报
    code1 = run_monthly_audit(
        dry_run=True,
        skip_llm=True,
        as_of_date=date(2026, 12, 1),
        ledger_path=tmp_path / "missing_ledger.csv",
        refactor_path=refactor_file,
        prompt_path=prod_prompt,
    )
    assert code1 == 0
    saved = reports_dir / "monthly_audit_2026-12.md"
    assert saved.exists()
    assert "首月架构基线体检" in saved.read_text(encoding="utf-8")

    # 2. 开启 LLM（Mock）输出第 4 节精简重构版时，仅写入 refactor_file，绝不修改 prod_prompt
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    clean_prompt = "# Role\n精简重构后的公募FOF架构指令。\n## Stage 1：纠偏\n" + ("精简条文。" * 60)
    fake_resp = SimpleNamespace(
        text=(
            "## 1. 30天策略效能与市场状态适应度体检\n良好。\n"
            "## 2. 提示词膨胀与规则冲突诊断\n建议瘦身。\n"
            "## 3. 数据源健康度与下月 P0 架构演进路线图\n引入北向备源。\n"
            f"## 4. 月度精简重构版 Master Prompt（可选）\n```markdown\n{clean_prompt}\n```\n"
        )
    )

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = SimpleNamespace(generate_content=lambda **kwargs: fake_resp)

    monkeypatch.setattr("src.monthly_audit.genai.Client", FakeClient)

    code2 = run_monthly_audit(
        dry_run=True,
        skip_llm=False,
        as_of_date=date(2026, 12, 1),
        ledger_path=tmp_path / "missing_ledger.csv",
        refactor_path=refactor_file,
        prompt_path=prod_prompt,
    )
    assert code2 == 0
    assert refactor_file.exists()
    assert "精简重构后的公募FOF架构指令" in refactor_file.read_text(encoding="utf-8")
    assert prod_prompt.read_text(encoding="utf-8") == "# Role\n原生产主提示词"
    assert "Pull Request" in saved.read_text(encoding="utf-8")
