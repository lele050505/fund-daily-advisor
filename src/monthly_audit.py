"""每月 1 日 20:00 自动运行的“架构级大体检”模块。

聚焦过去 30 天策略分层胜率、提示词膨胀与冲突诊断、数据源与模块技术债审计，
并通过独立分支发起 Pull Request 提交重构提案，绝不直接覆盖生产代码。
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from src.config import PROJECT_ROOT, load_config
from src.gemini_advisor import MASTER_PROMPT_PATH, call_gemini_with_fallback, load_master_prompt
from src.prediction_ledger import DEFAULT_LEDGER_PATH, _load_rows, backfill_ledger
from src.wecom_notifier import notify_all
from src.weekly_evolution import CURRENT_THRESHOLDS_SUMMARY, extract_vnext_prompt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

CN_TZ = timezone(timedelta(hours=8))
DEFAULT_MONTHLY_REFACTOR_PATH = PROJECT_ROOT / "prompts" / "master_prompt_monthly_refactor.md"
PROMPT_BLOAT_CHAR_THRESHOLD = 2500

MONTHLY_AUDIT_SYSTEM_INSTRUCTION = """# Role
你是一名管理百亿规模基金投研平台的首席量化系统架构师。你的任务是在每月 1 日对整套 AI 基金投研系统进行一次全局“架构级大体检”，剔除周度迭代累积的冗余补丁、识别核心阈值漂移与数据源脆弱点，并制定下月 P0 级工程重构路线图。

# Mandatory Monthly Audit Dimensions
1. **30天策略效能与市场状态适应度**：评估过去 30 天不同市场状态（进攻态/轮动态/防守态/冰点恐慌态）的真实胜率与平均 T+3 收益，诊断空仓/观望率是否过低（过度交易）或过高（错失主升浪），检查 80 分门槛及移动止盈参数是否发生参数漂移。
2. **提示词膨胀与规则冲突诊断**：审查当前 Master Prompt 是否因多轮周度打补丁出现字数膨胀（>2500字亮黄灯）、规则自相矛盾或执行优先级模糊，提出精简合并（De-bloating）方案。
3. **数据源与代码健康度审计**：结合模块行数统计与接口依赖，指出最脆弱的 1~2 个数据源或模块耦合风险（如单一爬虫接口限流风险），给出高 ROI 的架构级重构方案。
4. **数据边界铁律**：严禁在重构版 `Master Prompt` 中新增上游 Python 脚本未采集的指标（如 20 日均量倍数、ETF 实时溢价率、主动基金重仓股加权偏差）；所有阈值必须与 `CURRENT_THRESHOLDS_SUMMARY` 严格一致。

# Output Format（严格按以下四部分输出）
## 1. 30天策略效能与市场状态适应度体检
（信号分布、分市场态胜率点评、高危预警避险 vs 误报评估、核心阈值校准结论）

## 2. 提示词膨胀与规则冲突诊断
（字数与结构健康度评估、冗余/冲突条款清单及精简原则）

## 3. 数据源健康度与下月 P0 架构演进路线图
（仅列 1~2 个最高 ROI 的工程重构项，含目标文件路径与关键 Python 改造思路）

## 4. 月度精简重构版 Master Prompt（可选）
（若诊断出明显膨胀或规则冲突，请输出精简合并后的完整 `Master Prompt` 并包裹在独立 ```markdown 代码块中；若当前提示词结构健康，则直接写：“本月主提示词结构健康，无需重构。”）
"""


def build_monthly_ledger_analytics(
    ledger_path: Path,
    end_date: date,
    days: int = 30,
) -> str:
    """聚合过去 30 天预测账本的分状态胜率、空仓率、预警准确率与阈值分布。"""
    rows = _load_rows(ledger_path)
    if not rows:
        return "过去 30 天预测账本暂无历史数据（属于首月架构基线体检，请重点审查当前代码结构与 Master Prompt 膨胀/规则耦合风险）。"

    start_str = (end_date - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    month_rows = [r for r in rows if start_str <= r["date"] <= end_str]
    if not month_rows:
        return f"区间 {start_str} 至 {end_str} 暂无账本记录（首月运行基线）。"

    total = len(month_rows)
    buy_rows = [r for r in month_rows if r["signal_type"] == "BUY"]
    alert_rows = [r for r in month_rows if r["signal_type"] == "ALERT"]
    wait_rows = [r for r in month_rows if r["signal_type"] == "WAIT"]
    wait_ratio = len(wait_rows) / total * 100.0

    # 分市场状态统计（使用已回填 T+3 或 T+1 收益）
    regime_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "rets": [], "wins": 0})
    for r in month_rows:
        regime = r.get("market_regime") or "未知"
        regime_stats[regime]["count"] += 1
        ret_str = r.get("ret_3d_pct") or r.get("ret_1d_pct")
        if ret_str:
            try:
                val = float(ret_str)
                regime_stats[regime]["rets"].append(val)
                if r.get("outcome") in {"买入盈利", "成功避险", "观望合理"}:
                    regime_stats[regime]["wins"] += 1
            except ValueError:
                pass

    buy_settled = [r for r in buy_rows if r.get("ret_3d_pct") or r.get("ret_1d_pct")]
    buy_wins = [r for r in buy_settled if r.get("outcome") == "买入盈利"]
    buy_rets = [float(r.get("ret_3d_pct") or r.get("ret_1d_pct")) for r in buy_settled]
    buy_win_str = f"{len(buy_wins)/len(buy_settled)*100:.1f}% ({len(buy_wins)}/{len(buy_settled)})" if buy_settled else "暂无已结算BUY"
    buy_avg_str = f"{sum(buy_rets)/len(buy_rets):+.2f}%" if buy_rets else "N/A"

    alert_settled = [r for r in alert_rows if r.get("ret_3d_pct") or r.get("ret_1d_pct")]
    alert_hits = [r for r in alert_settled if r.get("outcome") == "成功避险"]
    alert_false = [r for r in alert_settled if r.get("outcome") == "误报卖飞"]
    alert_str = (
        f"成功避险 {len(alert_hits)} 次 / 误报卖飞 {len(alert_false)} 次 (共 {len(alert_settled)} 次)"
        if alert_settled
        else "暂无已结算ALERT"
    )

    lines = [
        f"### 过去 {days} 天策略统计（{start_str} 至 {end_str}，共 {total} 条记录）",
        f"- **信号分布**：BUY={len(buy_rows)} 次 | ALERT={len(alert_rows)} 次 | WAIT(空仓观望)={len(wait_rows)} 次（空仓观望率 `{wait_ratio:.1f}%`）",
        f"- **≥80分买入表现**：胜率 `{buy_win_str}`，平均后验收益 `{buy_avg_str}`",
        f"- **高危预警表现**：`{alert_str}`",
        "\n#### 分市场状态表现明细",
        "| 市场状态 | 出现次数 | 已回填样本 | 判定胜率 | 平均T+3/T+1涨跌(%) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for regime, st in sorted(regime_stats.items(), key=lambda x: x[1]["count"], reverse=True):
        n_ret = len(st["rets"])
        wr = f"{st['wins']/n_ret*100:.1f}%" if n_ret > 0 else "N/A"
        avg_r = f"{sum(st['rets'])/n_ret:+.2f}%" if n_ret > 0 else "N/A"
        lines.append(f"| {regime} | {st['count']} | {n_ret} | {wr} | {avg_r} |")

    return "\n".join(lines)


def audit_codebase_and_prompt_health(
    project_root: Path = PROJECT_ROOT,
    prompt_path: Path = MASTER_PROMPT_PATH,
) -> str:
    """扫描 Master Prompt 字数膨胀情况与 src/ 代码模块体积健康度。"""
    if prompt_path.exists():
        prompt_text = prompt_path.read_text(encoding="utf-8")
    else:
        prompt_text = load_master_prompt()

    char_count = len(prompt_text)
    line_count = len(prompt_text.splitlines())
    heading_count = sum(1 for ln in prompt_text.splitlines() if ln.strip().startswith("#"))
    bloat_flag = (
        f"⚠️ 亮黄灯（已超过 {PROMPT_BLOAT_CHAR_THRESHOLD} 字阈值，建议月度精简瘦身）"
        if char_count > PROMPT_BLOAT_CHAR_THRESHOLD
        else "✅ 健康（未过度膨胀）"
    )

    src_dir = project_root / "src"
    test_dir = project_root / "tests"
    module_stats: list[tuple[str, int]] = []
    if src_dir.exists():
        for py_file in sorted(src_dir.glob("*.py")):
            if py_file.name == "__init__.py":
                continue
            loc = len(py_file.read_text(encoding="utf-8").splitlines())
            module_stats.append((py_file.name, loc))

    test_files_count = len(list(test_dir.glob("test_*.py"))) if test_dir.exists() else 0

    lines = [
        "### 提示词与代码架构健康度快照",
        f"- **Master Prompt 体积**：`{char_count}` 字符 / `{line_count}` 行 / `{heading_count}` 个标题层级 → 状态：{bloat_flag}",
        f"- **当前核心参数阈值**：{CURRENT_THRESHOLDS_SUMMARY}",
        f"- **测试文件数**：`{test_files_count}` 个 (`tests/test_*.py`)",
        "- **核心模块行数 (`src/`)**：" + (
            " | ".join(f"`{name}` ({loc}行)" for name, loc in module_stats) if module_stats else "无"
        ),
    ]
    return "\n".join(lines)


def build_monthly_audit_prompt(
    month_label: str,
    ledger_analytics: str,
    health_snapshot: str,
    current_master_prompt: str,
) -> str:
    """组装月度架构级大体检 Prompt。"""
    return f"""# Monthly Architecture Audit Context（{month_label}）

{ledger_analytics}

{health_snapshot}

### 当前生产版 Master Prompt 全文
```markdown
{current_master_prompt}
```

请严格按照 `# Mandatory Monthly Audit Dimensions` 与 `# Output Format` 输出本月架构级大体检报告。"""


def run_monthly_audit(
    dry_run: bool | None = None,
    skip_llm: bool = False,
    as_of_date: date | None = None,
    ledger_path: Path | None = None,
    refactor_path: Path | None = None,
    prompt_path: Path | None = None,
    project_root: Path | None = None,
) -> int:
    """执行每月 1 日 20:00 架构级大体检并生成月度报告（重构版 Prompt 仅写候选文件走 PR）。"""
    config = load_config(dry_run=dry_run)
    today = as_of_date or datetime.now(CN_TZ).date()
    month_label = today.strftime("%Y-%m")

    ledger_file = ledger_path or DEFAULT_LEDGER_PATH
    backfill_ledger(ledger_file)
    ledger_analytics = build_monthly_ledger_analytics(ledger_file, today, days=30)

    root_dir = project_root or PROJECT_ROOT
    prod_prompt_file = prompt_path or MASTER_PROMPT_PATH
    health_snapshot = audit_codebase_and_prompt_health(root_dir, prod_prompt_file)
    current_prompt = (
        prod_prompt_file.read_text(encoding="utf-8").strip()
        if prod_prompt_file.exists()
        else load_master_prompt()
    )

    if skip_llm or not config.gemini_api_key:
        reason = "已开启 --skip-llm" if skip_llm else "未配置 GEMINI_API_KEY"
        report_md = (
            f"# 月度量化系统架构级大体检报告（{month_label}）\n\n"
            f"> 说明：当前为纯数据与健康度快照版（原因：{reason}）。\n\n"
            f"{ledger_analytics}\n\n{health_snapshot}\n"
        )
    else:
        prompt = build_monthly_audit_prompt(month_label, ledger_analytics, health_snapshot, current_prompt)
        try:
            text, used_model = call_gemini_with_fallback(
                api_key=config.gemini_api_key,
                model=config.gemini_model,
                prompt=prompt,
                system_instruction=MONTHLY_AUDIT_SYSTEM_INSTRUCTION,
                temperature=0.3,
                client_factory=genai.Client,
            )
            logger.info("月度架构大体检报告生成成功（实际模型: %s）", used_model)
            report_md = f"# 月度量化系统架构级大体检报告（{month_label}）\n\n{text}"

            refactored = extract_vnext_prompt(report_md)
            if refactored:
                target_refactor = refactor_path or DEFAULT_MONTHLY_REFACTOR_PATH
                target_refactor.parent.mkdir(parents=True, exist_ok=True)
                target_refactor.write_text(refactored + "\n", encoding="utf-8")
                logger.info("已提取月度精简重构版 Master Prompt 至 %s（将通过 Pull Request 审阅合入）", target_refactor)
                report_md += (
                    "\n---\n👉 **PR 重构提示**：月度精简重构版 `Master Prompt` 已保存至 "
                    "`prompts/master_prompt_monthly_refactor.md`，将通过自动 Pull Request 审阅合入（绝不直接覆盖生产代码）。\n"
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("月度架构大体检模型调用失败，回退快照报告: %s", exc)
            report_md = (
                f"# 月度量化系统架构级大体检报告（{month_label}）\n\n"
                f"> 说明：模型调用失败（{exc}）。\n\n"
                f"{ledger_analytics}\n\n{health_snapshot}\n"
            )

    config.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = config.reports_dir / f"monthly_audit_{month_label}.md"
    report_path.write_text(report_md, encoding="utf-8")
    logger.info("月度架构大体检报告已归档至: %s", report_path)

    if config.dry_run:
        logger.info("DRY_RUN=true，跳过消息推送，以下为月报预览：\n%s", report_md)
        return 0

    if not config.pushplus_token and not config.wecom_webhook_url:
        logger.warning("未配置 PUSHPLUS_TOKEN 或 WECOM_WEBHOOK_URL，跳过消息推送。")
        return 0

    ok, details = notify_all(
        f"月度基金系统架构大体检 ({month_label})",
        report_md,
        pushplus_token=config.pushplus_token,
        wecom_webhook_url=config.wecom_webhook_url,
    )
    for msg in details:
        logger.info("推送结果: %s", msg)
    return 0 if ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="每月 1 日 20:00 基金投研系统架构级大体检")
    parser.add_argument("--dry-run", action="store_true", help="试运行模式，不推送企业微信")
    parser.add_argument("--skip-llm", action="store_true", help="跳过 Gemini 模型调用")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI 入口。"""
    args = parse_args(argv)
    return run_monthly_audit(
        dry_run=True if args.dry_run else None,
        skip_llm=args.skip_llm,
    )


if __name__ == "__main__":
    sys.exit(main())
