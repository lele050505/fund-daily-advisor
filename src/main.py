"""每日支付宝基金投研与盈亏决策主入口。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.config import load_config
from src.etf_benchmark import evaluate_entry_signals, map_fund_to_benchmark_etf
from src.gemini_advisor import enforce_python_alert_floor, generate_daily_advice, parse_report_json
from src.global_news import collect_global_news
from src.market_flow import collect_market_flow, compute_data_health
from src.portfolio import calculate_portfolio
from src.prediction_ledger import backfill_ledger, format_yesterday_deviation, record_prediction
from src.wecom_notifier import notify_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 北京时间 UTC+8
CN_TZ = timezone(timedelta(hours=8))


def get_beijing_now() -> datetime:
    """获取当前北京时间，避免 GitHub Actions UTC 时区偏差。"""
    return datetime.now(CN_TZ)


def get_beijing_today() -> date:
    """获取当前北京时间日期。"""
    return get_beijing_now().date()


def resolve_run_mode(mode: str, now_cn: datetime) -> str:
    """解析运行模式：auto 按北京时间 15:00 前后自动区分盘中决策与晚间复盘。"""
    cleaned = (mode or "auto").strip().lower()
    if cleaned in {"pre_close", "post_close"}:
        return cleaned
    return "pre_close" if now_cn.hour < 15 else "post_close"


def load_yesterday_review(
    reports_dir: Path,
    today_str: str,
    ledger_path: Path | None = None,
) -> str:
    """读取昨日预测与实际涨跌偏差（优先从自动回填账本读取，否则回退 last_state.json）。"""
    if ledger_path is not None:
        ledger_review = format_yesterday_deviation(ledger_path, today_str)
        if ledger_review:
            return ledger_review

    state_path = reports_dir / "last_state.json"
    if not state_path.exists():
        return "无（首日运行）"
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        prev_date = str(data.get("date", "")).strip()
        if not prev_date or prev_date == today_str:
            return "无（今日首次运行或同日复跑）"
        regime = data.get("market_regime", "未知")
        max_pos = data.get("max_position_pct", "N/A")
        top_cand = data.get("top_buy_candidate") or {}
        cand_name = top_cand.get("name", "无")
        cand_score = top_cand.get("score", 0)
        return (
            f"上一交易日({prev_date})市场定调: {regime}(仓位上限 {max_pos}%), "
            f"最高评分候选: {cand_name}({cand_score}分), 请结合今日实际涨跌进行偏差纠偏。"
        )
    except Exception:  # noqa: BLE001
        return "无"


def save_latest_state(reports_dir: Path, state: dict[str, Any]) -> None:
    """持久化结构化决策 JSON 供次日 Stage 1 自我纠偏使用。"""
    reports_dir.mkdir(parents=True, exist_ok=True)
    state_path = reports_dir / "last_state.json"
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def append_decision_history(history_path: Path, record: dict[str, Any]) -> None:
    """将每日决策快照追加到 JSONL 流水，供每周日进化审计脚本回溯胜率。"""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _resolve_wait_target_code(candidate_name: str, benchmark_etf: dict[str, Any] | None) -> str:
    """根据候选名称从标杆池或关键词映射中反查真实 ETF 代码，无法识别时再回退 510300。"""
    name = (candidate_name or "").strip()
    if not name or name == "无":
        return "510300"
    by_code = (benchmark_etf or {}).get("by_code") or {}
    for code, metric in by_code.items():
        if metric.name in name or name in metric.name:
            return code
    mapped_code, _ = map_fund_to_benchmark_etf(name)
    return mapped_code


def save_report(reports_dir: Path, report_date: date, content: str, run_mode: str = "pre_close") -> Path:
    """将每日生成的报告按时间节点模式归档到 reports/YYYY-MM-DD_<mode>.md。"""
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / f"{report_date.strftime('%Y-%m-%d')}_{run_mode}.md"
    output_path.write_text(content, encoding="utf-8")
    return output_path


def run_pipeline(
    holdings_path: str | None = None,
    dry_run: bool | None = None,
    skip_llm: bool = False,
    as_of_date: date | None = None,
    run_mode: str = "auto",
) -> int:
    """执行完整每日投研与推送管线，返回退出码（0 成功，1 推送失败）。"""
    config = load_config(holdings_path=holdings_path, dry_run=dry_run)
    now_cn = get_beijing_now()
    today = as_of_date or now_cn.date()
    today_str = today.strftime("%Y-%m-%d")
    as_of_datetime_str = f"{today_str} {now_cn.strftime('%H:%M')}"
    resolved_mode = resolve_run_mode(run_mode, now_cn)

    is_weekend = today.weekday() >= 5
    if is_weekend:
        logger.info("今日 %s 为周末非交易日，按 [%s] 模式生成复盘报告。", today_str, resolved_mode)
    else:
        logger.info("开始执行 %s [%s] 每日基金投研任务...", today_str, resolved_mode)

    logger.info("1/4 采集全市场标杆 ETF 资金风向标与基金排行...")
    market_data = collect_market_flow(ref_date=today)

    logger.info("2/4 采集全球实时财经热点...")
    news_data = collect_global_news()

    data_health = compute_data_health(market_data, news_data)
    logger.info("数据源健康度检查: %s", data_health["summary"])
    market_data = {
        **market_data,
        "summary_text": f"{data_health['summary']}\n\n{market_data.get('summary_text', '')}".strip(),
    }

    entry_gate = evaluate_entry_signals(
        market_data.get("benchmark_etf"),
        news_data,
        data_health=data_health,
    )
    logger.info("开仓阈值门禁判定: %s", entry_gate["decision"])

    logger.info("3/4 精算个人支付宝持仓盈亏并映射赛道 ETF（读取 %s）...", config.holdings_path)
    portfolio_report = calculate_portfolio(
        config.holdings_path,
        as_of_date=today,
        etf_benchmarks=market_data.get("benchmark_etf"),
    )

    ledger_path = config.holdings_path.parent / "prediction_ledger.csv"
    backfill_ledger(ledger_path)

    logger.info("4/4 生成投研与调仓建议（模型: %s, skip_llm=%s）...", config.gemini_model, skip_llm)
    yesterday_review = load_yesterday_review(config.reports_dir, today_str, ledger_path=ledger_path)
    report_md = generate_daily_advice(
        api_key=config.gemini_api_key,
        model=config.gemini_model,
        as_of_date=today_str,
        market_data=market_data,
        news_data=news_data,
        portfolio_report=portfolio_report,
        skip_llm=skip_llm,
        as_of_datetime=as_of_datetime_str,
        run_mode=resolved_mode,
        entry_gate=entry_gate,
        yesterday_review=yesterday_review,
    )

    saved_path = save_report(config.reports_dir, today, report_md, run_mode=resolved_mode)
    logger.info("每日简报已归档至: %s", saved_path)

    parsed_state = parse_report_json(report_md)
    alert_lvl, urgent_cnt = enforce_python_alert_floor(
        parsed_state,
        portfolio_report,
        data_health=data_health,
    )
    push_content = report_md
    history_record: dict[str, Any] = {
        "date": today_str,
        "run_mode": resolved_mode,
        "entry_gate_decision": entry_gate.get("decision"),
        "top_score": entry_gate.get("top_score", 0),
        "data_health_score": data_health.get("score_pct", 100),
        "entry_signals": [
            {"code": s.get("code"), "name": s.get("name"), "score": s.get("score")}
            for s in (entry_gate.get("signals") or [])
        ],
    }
    if parsed_state:
        save_latest_state(config.reports_dir, parsed_state)
        history_record["parsed"] = parsed_state
    if alert_lvl in {"ORANGE", "RED"} or urgent_cnt > 0:
        regime_note = str((parsed_state or {}).get("market_regime") or entry_gate.get("decision") or "风控触发")
        push_content = (
            f"> 🚨 **【高危风控/紧急操作强提醒】** 预警等级：`{alert_lvl}` | "
            f"紧急动作数：`{urgent_cnt}` | 市场状态：`{regime_note}`\n\n"
            + report_md
        )
    append_decision_history(config.holdings_path.parent / "decision_history.jsonl", history_record)

    # 同步写入“预测-实际结果”自动回填账本
    regime_str = str((parsed_state or {}).get("market_regime") or entry_gate.get("decision") or "未知")
    signals = entry_gate.get("signals") or []
    if signals:
        sig_type = "BUY"
        target_name = str(signals[0].get("name", ""))
        target_code = str(signals[0].get("code", "510300"))
        score_val = int(signals[0].get("score") or entry_gate.get("top_score") or 80)
    elif alert_lvl in {"ORANGE", "RED"}:
        sig_type = "ALERT"
        focus_pos = next((p for p in portfolio_report.positions if p.trailing_stop_triggered), None) or (
            portfolio_report.positions[0] if portfolio_report.positions else None
        )
        target_name = focus_pos.fund_name if focus_pos else "沪深300基准"
        target_code = focus_pos.mapped_etf_code if (focus_pos and focus_pos.mapped_etf_code) else "510300"
        score_val = int(entry_gate.get("top_score") or 0)
    else:
        sig_type = "WAIT"
        cand = (parsed_state or {}).get("top_buy_candidate") or {}
        target_name = str(cand.get("name") or "无")
        target_code = _resolve_wait_target_code(target_name, market_data.get("benchmark_etf"))
        score_val = int(entry_gate.get("top_score") or 0)

    record_prediction(
        ledger_path,
        pred_date=today_str,
        run_mode=resolved_mode,
        market_regime=regime_str,
        alert_level=alert_lvl,
        signal_type=sig_type,
        target_name=target_name,
        target_etf_code=target_code,
        ai_score=score_val,
    )

    if config.dry_run:
        logger.info("DRY_RUN=true，跳过消息推送，以下为报告预览：\n%s", push_content)
        return 0

    if not config.pushplus_token and not config.wecom_webhook_url:
        logger.warning("未配置 PUSHPLUS_TOKEN 或 WECOM_WEBHOOK_URL，跳过消息推送。报告已保存在 %s。", saved_path)
        return 0

    mode_label = "晚间复盘" if resolved_mode == "post_close" else "盘中决策"
    alert_prefix = "🚨 " if (alert_lvl in {"ORANGE", "RED"} or urgent_cnt > 0) else ""
    title = f"{alert_prefix}每日基金投研[{mode_label}] ({today_str})"
    ok, details = notify_all(
        title,
        push_content,
        pushplus_token=config.pushplus_token,
        wecom_webhook_url=config.wecom_webhook_url,
    )
    for msg in details:
        logger.info("推送结果: %s", msg)

    if not ok:
        logger.error("消息推送存在失败记录。")
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="每日支付宝基金投研与盈亏决策助手")
    parser.add_argument(
        "--holdings",
        type=str,
        default=None,
        help="自定义持仓 CSV 文件路径（默认 data/holdings.csv）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="试运行模式：仅打印并保存本地报告，不推送企业微信",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="跳过 Gemini API 调用，仅输出采集数据与持仓盈亏汇总",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "pre_close", "post_close"],
        default="auto",
        help="运行时间节点模式：auto（15点前盘中决策/15点后晚间复盘）、pre_close、post_close",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI 入口。"""
    args = parse_args(argv)
    return run_pipeline(
        holdings_path=args.holdings,
        dry_run=True if args.dry_run else None,
        skip_llm=args.skip_llm,
        run_mode=args.mode,
    )


if __name__ == "__main__":
    sys.exit(main())
