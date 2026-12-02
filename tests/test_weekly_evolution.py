"""每周日 20:00 量化系统体检与 AI 提示词自我进化单元测试。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from src.weekly_evolution import (
    build_evolution_prompt,
    build_performance_table,
    extract_vnext_prompt,
    load_weekly_decisions,
    run_weekly_evolution,
)


def test_load_weekly_decisions_and_performance_table(tmp_path: Path):
    """验证周度决策流水读取与后续 3 个交易日实际涨跌幅对照表生成。"""
    history_file = tmp_path / "decision_history.jsonl"
    records = [
        {
            "date": "2026-11-30",
            "run_mode": "pre_close",
            "entry_gate_decision": "触发新买入信号",
            "top_score": 85,
            "entry_signals": [{"code": "512010", "name": "医药ETF", "score": 85}],
            "parsed": {
                "market_regime": "轮动态",
                "highest_alert_level": "GREEN",
                "top_buy_candidate": {"name": "医药ETF", "score": 85},
            },
        },
        {
            "date": "2026-12-01",
            "run_mode": "post_close",
            "entry_gate_decision": "观望（允许空仓）",
            "top_score": 60,
            "entry_signals": [],
            "parsed": {
                "market_regime": "防守态",
                "highest_alert_level": "ORANGE",
                "top_buy_candidate": {"name": "无", "score": 0},
            },
        },
        # 超出 7 天窗口的旧记录应被过滤
        {
            "date": "2026-11-10",
            "run_mode": "pre_close",
            "entry_gate_decision": "观望",
            "top_score": 50,
            "entry_signals": [],
        },
    ]
    history_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")

    loaded = load_weekly_decisions(history_file, end_date=date(2026, 12, 6), days=7)
    assert len(loaded) == 2
    assert loaded[0]["date"] == "2026-11-30"

    def fake_hist(symbol: str) -> pd.DataFrame:
        if symbol == "sh512010":
            # 11-30 收盘 1.00 -> 3 个交易日后 12-03 收盘 1.06 (+6.00%)
            return pd.DataFrame(
                {
                    "date": ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"],
                    "close": [1.00, 1.02, 1.04, 1.06],
                }
            )
        # 沪深300基准：12-01 收盘 4.00 -> 12-03 收盘 3.80 (-5.00%)，证明 ORANGE 预警成功避险
        return pd.DataFrame(
            {
                "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
                "close": [4.00, 3.90, 3.80],
            }
        )

    table = build_performance_table(loaded, hist_provider=fake_hist)
    assert "医药ETF(512010)" in table
    assert "+6.00%" in table
    assert "盈利/正向" in table
    assert "成功避险" in table


def test_build_evolution_prompt_and_extract_vnext():
    """验证 4-Step 进化提示词注入及安全提取 vNext 代码块（防止提取损坏占位符）。"""
    evo_prompt = build_evolution_prompt(
        week_range="2026-11-30 至 2026-12-06",
        perf_table="| 日期 | ... |",
        current_master_prompt="# Role\n当前提示词正文",
    )
    assert "2026-11-30 至 2026-12-06" in evo_prompt
    assert "当前提示词正文" in evo_prompt
    assert "买入及格线=80分" in evo_prompt

    # 构造带第 3 步 python 代码段 + 第 4 步 markdown vNext 的完整报告
    vnext_body = "# Role\n你是进化后的公募FOF总监。\n## Stage 1：昨日纠偏\n" + ("规范条文。" * 60)
    fake_report = f"""## 1. 本周系统体检报告
胜率 75%。
## 2. 规则与参数变更清单（Changelog）
80分 -> 82分
## 3. Python 抓数/风控脚本升级代码段
```python
def new_feature():
    return True
```
## 4. 下周正式版 Master Prompt 全文
```markdown
{vnext_body}
```
"""
    extracted = extract_vnext_prompt(fake_report)
    assert extracted is not None
    assert "# Role" in extracted
    assert "def new_feature" not in extracted

    # 若包含未替换的占位符 {{...}}，拒绝提取以免损坏线上 Prompt
    broken_report = fake_report.replace("规范条文。", "{{损坏占位符}}")
    assert extract_vnext_prompt(broken_report) is None


def test_run_weekly_evolution_dry_run_skip_llm(tmp_path: Path, monkeypatch):
    """验证周度进化脚本在空流水与 --dry-run --skip-llm 下稳健归档。"""
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr("src.config.DEFAULT_REPORTS_DIR", reports_dir)

    code = run_weekly_evolution(
        dry_run=True,
        skip_llm=True,
        as_of_date=date(2026, 12, 6),
        history_path=tmp_path / "missing.jsonl",
        ledger_path=tmp_path / "missing_ledger.csv",
    )
    assert code == 0
    saved = reports_dir / "weekly_evolution_2026-12-06.md"
    assert saved.exists()
    assert "首周基线初始化" in saved.read_text(encoding="utf-8")


def test_weekly_evolution_never_overwrites_prod_prompt(tmp_path: Path, monkeypatch):
    """验证周度进化提取到 vNext 后仅写候选文件供 PR 使用，绝不直接覆盖生产 master_prompt.md。"""
    from types import SimpleNamespace

    reports_dir = tmp_path / "reports"
    vnext_file = tmp_path / "master_prompt_vnext.md"
    prod_prompt_file = tmp_path / "master_prompt.md"
    prod_prompt_file.write_text("# Role\n生产原版提示词", encoding="utf-8")

    monkeypatch.setattr("src.config.DEFAULT_REPORTS_DIR", reports_dir)
    monkeypatch.setattr("src.weekly_evolution.MASTER_PROMPT_PATH", prod_prompt_file, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    vnext_content = "# Role\n进化后新提示词 vNext。\n## Stage 1：昨日纠偏\n" + ("安全规则。" * 60)
    fake_llm_resp = SimpleNamespace(
        text=(
            "## 1. 本周系统体检报告\n正常。\n"
            "## 2. 规则与参数变更清单（Changelog）\n无。\n"
            "## 3. Python 抓数/风控脚本升级代码段\n```python\npass\n```\n"
            f"## 4. 下周正式版 Master Prompt 全文\n```markdown\n{vnext_content}\n```\n"
        )
    )

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = SimpleNamespace(generate_content=lambda **kwargs: fake_llm_resp)

    monkeypatch.setattr("src.weekly_evolution.genai.Client", FakeClient)

    code = run_weekly_evolution(
        dry_run=True,
        skip_llm=False,
        as_of_date=date(2026, 12, 6),
        history_path=tmp_path / "missing.jsonl",
        ledger_path=tmp_path / "missing_ledger.csv",
        vnext_path=vnext_file,
    )
    assert code == 0
    assert vnext_file.exists()
    assert "进化后新提示词 vNext" in vnext_file.read_text(encoding="utf-8")
    # 生产提示词文件必须原封不动，等待 PR Review 后 Merge 生效
    assert prod_prompt_file.read_text(encoding="utf-8") == "# Role\n生产原版提示词"
    assert "Pull Request" in (reports_dir / "weekly_evolution_2026-12-06.md").read_text(encoding="utf-8")
