"""每周日 20:00 自动运行的量化系统体检与 AI 提示词自我进化模块。"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import akshare as ak
import pandas as pd
from google import genai
from google.genai import types

from src.config import PROJECT_ROOT, load_config
from src.etf_benchmark import BENCHMARK_ETF_MAP, map_fund_to_benchmark_etf
from src.gemini_advisor import call_gemini_with_fallback, load_master_prompt
from src.prediction_ledger import DEFAULT_LEDGER_PATH, backfill_ledger, format_weekly_ledger_markdown
from src.wecom_notifier import notify_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

CN_TZ = timezone(timedelta(hours=8))
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "data" / "decision_history.jsonl"
DEFAULT_VNEXT_PATH = PROJECT_ROOT / "prompts" / "master_prompt_vnext.md"

HistProvider = Callable[[str], pd.DataFrame]

# 当前系统核心参数阈值快照（与上游 Python 代码单一数据源严格对齐，供进化审计对比微调幅度 ±15%）
CURRENT_THRESHOLDS_SUMMARY = (
    "买入及格线=80分（资金40+正向热点30+位置安全30），"
    "移动止盈触发阈值=持有期真实组合最高收益>=10%且回撤>=3.5%，"
    "短期涨幅透支拦截阈值=1日>=3.0%或5日>=8.0%或20日>=18.0%，"
    "资金连续净流入天数>=3天，7天惩罚性赎回费红线=1.5%（货币基金豁免）"
)

EVOLUTION_SYSTEM_INSTRUCTION = """# Role
你是一名顶级量化系统架构师兼 AI 提示词进化工程师。你的任务是审计我过去一周的基金投研系统运行日志，找出预测失误与风控漏报的根本原因，并直接输出下一周的【提示词升级补丁】与【Python 代码优化方案】。

# Mandatory 4-Step Evolution Pipeline（必须严格按以下 4 步执行自我进化）

## 第一步：本周胜率与归因审计（严禁自我辩护）
1. 计算本周【综合得分 ≥ 80 分买入建议】的实际胜率与平均收益率。
2. 计算本周【橙色/红色风险预警】的准确率（有多少次成功躲过下跌，有多少次属于“假摔误报”导致卖飞）。
3. 揪出本周表现最差的 2 次判断，定性归因（例如：“过度采信单日突发新闻，忽略了板块前5日已高估”、“止盈回撤阈值在震荡市过于敏感导致频繁洗盘”）。

## 第二步：提示词定向手术（Prompt Surgery）
针对第一步找出的盲区，对当前 Master Prompt 进行精准修改：
- **增删条款**：明确写出【新增哪条过滤规则】、【修改哪项打分权重】或【删除哪条冗余限制】。
- **防过拟合铁律**：单次周度迭代对核心阈值（如及格分数线、回撤比例）的微调幅度不得超过 ±15%，严禁因为某一周的极端行情而彻底推翻底层逻辑。
- **数据边界铁律**：严禁在生成的 `Master Prompt` 中新增上游 Python 脚本未采集的指标（如 20 日均量倍数、ETF 实时溢价率、主动基金重仓股加权偏差）；所有量化阈值必须与 `CURRENT_THRESHOLDS_SUMMARY` 严格一致。

## 第三步：数据维度与代码工程升级提案
站在量化工程角度，指出当前系统最缺失的 **1 个外部数据特征** 或 **1 个 Python 逻辑漏洞**（例如：“建议在抓数脚本中增加北向资金/融券余额变化”或“场外联接基金估值偏差过大时应改用指数实时涨跌幅替代”），并直接写出可直接合入仓库的 Python 函数代码。

## 第四步：输出可直接覆盖生效的【下周完全体指令 vNext】
不要只给零散建议，必须将修改后的所有新规则无缝融合进原提示词中，输出一份完整、无占位符损坏、可直接替换旧版文件的 `Master Prompt (vNext)`。

# Output Format（严格按以下结构输出）
## 1. 本周系统体检报告
（胜率统计 + 2大核心失误复盘）

## 2. 规则与参数变更清单（Changelog）
（以 `旧规则 -> 新规则` 对比列出）

## 3. Python 抓数/风控脚本升级代码段
（附带修改文件路径与说明，使用 ```python 代码块）

## 4. 下周正式版 Master Prompt 全文
（必须包裹在独立的 ```markdown 代码块中，方便脚本自动提取覆盖，且必须完整包含 `# Role` 与各 Stage 规则）
"""


def load_weekly_decisions(
    history_path: Path,
    end_date: date,
    days: int = 7,
) -> list[dict[str, Any]]:
    """读取过去 days 天内的每日决策流水记录。"""
    if not history_path.exists():
        return []

    start_str = (end_date - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    dedup: dict[tuple[str, str], dict[str, Any]] = {}

    for line in history_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
            rec_date = str(rec.get("date", "")).strip()
            rec_mode = str(rec.get("run_mode", "pre_close")).strip()
            if start_str <= rec_date <= end_str:
                dedup[(rec_date, rec_mode)] = rec
        except Exception:  # noqa: BLE001
            continue

    return [dedup[k] for k in sorted(dedup.keys())]


def _calc_forward_3d_return(
    etf_code: str,
    signal_date: str,
    hist_cache: dict[str, pd.DataFrame],
    hist_provider: HistProvider,
) -> str:
    """根据新浪日线行情计算推荐/预警日期后第 3 个交易日的实际涨跌幅。"""
    spec = BENCHMARK_ETF_MAP.get(etf_code)
    if not spec:
        return "N/A(未映射ETF)"

    if spec.sina_symbol not in hist_cache:
        try:
            hist_cache[spec.sina_symbol] = hist_provider(spec.sina_symbol)
        except Exception:  # noqa: BLE001
            hist_cache[spec.sina_symbol] = pd.DataFrame()

    df = hist_cache[spec.sina_symbol]
    if df is None or df.empty or "date" not in df.columns or "close" not in df.columns:
        return "N/A(无行情)"

    work = df.copy()
    work["_d"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    work["_c"] = pd.to_numeric(work["close"], errors="coerce")
    work = work.dropna(subset=["_d", "_c"]).sort_values("_d").reset_index(drop=True)

    base_rows = work[work["_d"] <= signal_date]
    after_rows = work[work["_d"] > signal_date]
    if base_rows.empty or after_rows.empty:
        return "待观察(后续交易日不足)"

    base_close = float(base_rows.iloc[-1]["_c"])
    if base_close <= 0:
        return "N/A"

    target_idx = min(2, len(after_rows) - 1)
    future_close = float(after_rows.iloc[target_idx]["_c"])
    pct = (future_close / base_close - 1.0) * 100.0
    days_cnt = target_idx + 1
    suffix = "" if days_cnt == 3 else f"({days_cnt}日)"
    return f"{pct:+.2f}%{suffix}"


def build_performance_table(
    records: list[dict[str, Any]],
    hist_provider: HistProvider | None = None,
) -> str:
    """将一周决策记录与实际后验涨跌幅组装成 Markdown 对照表。"""
    if not records:
        return "本周暂无历史运行决策记录（属于首周基线初始化，请重点审计当前 Master Prompt 与阈值逻辑的盲区并给出稳健优化提案）。"

    provider = hist_provider or (lambda sym: ak.fund_etf_hist_sina(symbol=sym))
    hist_cache: dict[str, pd.DataFrame] = {}

    lines = [
        "| 日期 | 预测方向/预警级别 | 推荐/预警标的 | AI当时打分 | 后续3个交易日实际涨跌幅(%) | 盈亏/验证结果 |",
        "| :--- | :--- | :--- | ---: | ---: | :--- |",
    ]

    for rec in records:
        rec_date = str(rec.get("date", ""))
        parsed = rec.get("parsed") or {}
        regime = parsed.get("market_regime") or rec.get("entry_gate_decision", "观望")
        alert_lvl = parsed.get("highest_alert_level", "GREEN")

        top_cand = parsed.get("top_buy_candidate") or {}
        cand_name = str(top_cand.get("name", "")).strip()
        cand_score = int(top_cand.get("score") or rec.get("top_score") or 0)

        signals = rec.get("entry_signals") or []
        if signals:
            target_code = str(signals[0].get("code", ""))
            target_name = f"{signals[0].get('name', cand_name)}({target_code})"
            cand_score = int(signals[0].get("score") or cand_score)
        elif cand_name and cand_name != "无":
            mapped_code, _ = map_fund_to_benchmark_etf(cand_name)
            target_code = mapped_code
            target_name = f"{cand_name}->{mapped_code}"
        else:
            target_code = "510300"
            target_name = "无(以沪深300ETF 510300作大盘基准)"

        actual_ret = _calc_forward_3d_return(target_code, rec_date, hist_cache, provider)
        if cand_score >= 80 and signals:
            outcome = "达标信号待复核" if "%" not in actual_ret else ("盈利/正向" if actual_ret.startswith("+") else "亏损/反向")
        elif alert_lvl in {"ORANGE", "RED"}:
            outcome = "预警待复核" if "%" not in actual_ret else ("成功避险" if actual_ret.startswith("-") else "踏空/偏早预警")
        else:
            outcome = "空仓观望"

        lines.append(
            f"| {rec_date} | {regime} / {alert_lvl} | {target_name} | {cand_score} | {actual_ret} | {outcome} |"
        )
    return "\n".join(lines)


def build_evolution_prompt(
    week_range: str,
    perf_table: str,
    current_master_prompt: str,
    current_thresholds: str = CURRENT_THRESHOLDS_SUMMARY,
) -> str:
    """组装发送给周度进化工程师模型的完整 Prompt。"""
    return f"""# Input Data（本周系统运行自动汇总）
1. **本周运行周期**：{week_range}
2. **本周 AI 预测与实际市场结果对照表**：
{perf_table}

3. **当前正在使用的日常投研主提示词（Current Master Prompt）**：
```markdown
{current_master_prompt}
```

4. **当前脚本核心参数阈值**：
{current_thresholds}

请严格按照 `# Mandatory 4-Step Evolution Pipeline` 与 `# Output Format` 输出本周系统体检报告、变更清单、Python 升级代码段以及下周正式版 Master Prompt 全文。"""


def extract_vnext_prompt(report_md: str) -> str | None:
    """从进化报告第 4 部分安全提取独立的 Master Prompt (vNext) 文本。"""
    if not report_md:
        return None

    # 优先定位第 4 节之后的代码块
    sec4_match = re.search(r"##\s*4\..*", report_md, flags=re.DOTALL)
    search_scope = sec4_match.group(0) if sec4_match else report_md

    blocks = re.findall(r"```(?:markdown|md|text)?\s*\n(.*?)```", search_scope, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(blocks):
        candidate = block.strip()
        # 完整度校验：必须包含 Role 且不含损坏占位符
        if ("# Role" in candidate or "Stage" in candidate) and "{{" not in candidate and len(candidate) >= 200:
            return candidate
    return None


def run_weekly_evolution(
    dry_run: bool | None = None,
    skip_llm: bool = False,
    as_of_date: date | None = None,
    history_path: Path | None = None,
    hist_provider: HistProvider | None = None,
    ledger_path: Path | None = None,
    vnext_path: Path | None = None,
) -> int:
    """执行每周日 20:00 自动进化审计流程（仅生成候选 vNext，供 PR 审阅合入，不直接覆盖生产提示词）。"""
    config = load_config(dry_run=dry_run)
    today = as_of_date or datetime.now(CN_TZ).date()
    today_str = today.strftime("%Y-%m-%d")
    week_start = (today - timedelta(days=6)).strftime("%Y-%m-%d")
    week_range = f"{week_start} 至 {today_str}"

    ledger_file = ledger_path or DEFAULT_LEDGER_PATH
    backfill_ledger(ledger_file, hist_provider=hist_provider)
    ledger_table = format_weekly_ledger_markdown(ledger_file, today, days=7)

    if ledger_table:
        perf_table = ledger_table
    else:
        hist_file = history_path or DEFAULT_HISTORY_PATH
        records = load_weekly_decisions(hist_file, today, days=7)
        perf_table = build_performance_table(records, hist_provider=hist_provider)
    current_prompt = load_master_prompt()

    if skip_llm or not config.gemini_api_key:
        reason = "已开启 --skip-llm" if skip_llm else "未配置 GEMINI_API_KEY"
        report_md = (
            f"# 每周量化投研系统体检与进化简报（{week_range}）\n\n"
            f"> 说明：当前为纯数据汇总兜底版（原因：{reason}）。\n\n"
            f"## 1. 本周预测与实际结果对照表\n{perf_table}\n\n"
            f"## 2. 当前核心参数阈值\n{CURRENT_THRESHOLDS_SUMMARY}\n"
        )
    else:
        prompt = build_evolution_prompt(week_range, perf_table, current_prompt)
        try:
            text, used_model = call_gemini_with_fallback(
                api_key=config.gemini_api_key,
                model=config.gemini_model,
                prompt=prompt,
                system_instruction=EVOLUTION_SYSTEM_INSTRUCTION,
                temperature=0.3,
                client_factory=genai.Client,
            )
            logger.info("周度进化报告生成成功（实际模型: %s）", used_model)
            report_md = f"# 每周量化投研系统体检与进化报告（{week_range}）\n\n{text}"

            vnext = extract_vnext_prompt(report_md)
            if vnext:
                target_vnext = vnext_path or DEFAULT_VNEXT_PATH
                target_vnext.parent.mkdir(parents=True, exist_ok=True)
                target_vnext.write_text(vnext + "\n", encoding="utf-8")
                logger.info("已提取下周候选 Master Prompt 至 %s（将通过 Pull Request 审阅合入）", target_vnext)
                report_md += (
                    "\n---\n👉 **PR 进化提示**：下周候选 `Master Prompt` 已保存至 "
                    "`prompts/master_prompt_vnext.md`，将通过自动 Pull Request 提交审阅（绝不直接覆盖生产代码）。\n"
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("周度进化模型调用失败，回退数据报告: %s", exc)
            report_md = (
                f"# 每周量化投研系统体检报告（{week_range}）\n\n"
                f"> 说明：模型调用失败（{exc}）。\n\n"
                f"## 1. 本周预测与实际结果对照表\n{perf_table}\n"
            )

    config.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = config.reports_dir / f"weekly_evolution_{today_str}.md"
    report_path.write_text(report_md, encoding="utf-8")
    logger.info("周度进化报告已归档至: %s", report_path)

    if config.dry_run:
        logger.info("DRY_RUN=true，跳过消息推送，以下为周报预览：\n%s", report_md)
        return 0

    if not config.pushplus_token and not config.wecom_webhook_url:
        logger.warning("未配置 PUSHPLUS_TOKEN 或 WECOM_WEBHOOK_URL，跳过消息推送。")
        return 0

    ok, details = notify_all(
        f"每周量化系统体检与进化 ({today_str})",
        report_md,
        pushplus_token=config.pushplus_token,
        wecom_webhook_url=config.wecom_webhook_url,
    )
    for msg in details:
        logger.info("推送结果: %s", msg)
    return 0 if ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="每周日 20:00 量化投研系统体检与提示词进化")
    parser.add_argument("--dry-run", action="store_true", help="试运行模式，不推送企业微信")
    parser.add_argument("--skip-llm", action="store_true", help="跳过 Gemini 模型调用")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI 入口。"""
    args = parse_args(argv)
    return run_weekly_evolution(
        dry_run=True if args.dry_run else None,
        skip_llm=args.skip_llm,
    )


if __name__ == "__main__":
    sys.exit(main())
