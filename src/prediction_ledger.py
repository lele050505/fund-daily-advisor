"""“预测-实际结果”自动回填账本模块。

将每日 AI 决策与风控预警持久化至 data/prediction_ledger.csv，
在次日及周末自动回溯 T+1 / T+3 实际涨跌幅并判定胜负，供 Stage 1 纠偏与周度进化使用。
"""

from __future__ import annotations

import csv
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

import akshare as ak
import pandas as pd

from src.config import PROJECT_ROOT
from src.etf_benchmark import BENCHMARK_ETF_MAP

logger = logging.getLogger(__name__)

DEFAULT_LEDGER_PATH = PROJECT_ROOT / "data" / "prediction_ledger.csv"

LEDGER_COLUMNS: list[str] = [
    "date",
    "run_mode",
    "market_regime",
    "alert_level",
    "signal_type",
    "target_name",
    "target_etf_code",
    "ai_score",
    "base_close",
    "ret_1d_pct",
    "ret_3d_pct",
    "outcome",
    "status",
]

HistProvider = Callable[[str], pd.DataFrame]


def _load_rows(ledger_path: Path) -> list[dict[str, str]]:
    """读取账本 CSV 所有记录，全部保留字符串避免前导零丢失。"""
    if not ledger_path.exists():
        return []
    with ledger_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, str]] = []
        for row in reader:
            normalized = {col: str(row.get(col, "") or "").strip() for col in LEDGER_COLUMNS}
            if normalized["date"]:
                rows.append(normalized)
        return rows


def _save_rows(ledger_path: Path, rows: list[dict[str, str]]) -> None:
    """按日期与运行模式排序后写回账本 CSV。"""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (r["date"], r["run_mode"]))
    with ledger_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        writer.writeheader()
        for row in ordered:
            writer.writerow({col: row.get(col, "") for col in LEDGER_COLUMNS})


def record_prediction(
    ledger_path: Path,
    *,
    pred_date: str,
    run_mode: str,
    market_regime: str,
    alert_level: str,
    signal_type: str,
    target_name: str,
    target_etf_code: str,
    ai_score: int,
) -> None:
    """幂等写入或更新当日预测记录（按 date + run_mode 去重）。"""
    rows = _load_rows(ledger_path)
    clean_code = str(target_etf_code or "510300").strip().zfill(6)
    new_row = {
        "date": pred_date,
        "run_mode": run_mode,
        "market_regime": market_regime or "未知",
        "alert_level": (alert_level or "GREEN").upper(),
        "signal_type": (signal_type or "WAIT").upper(),
        "target_name": target_name or "无",
        "target_etf_code": clean_code,
        "ai_score": str(int(ai_score or 0)),
        "base_close": "",
        "ret_1d_pct": "",
        "ret_3d_pct": "",
        "outcome": "待回填",
        "status": "PENDING",
    }

    updated = False
    for idx, existing in enumerate(rows):
        if existing["date"] == pred_date and existing["run_mode"] == run_mode:
            # 同一天同模式重跑时更新预测字段，重置回填状态
            rows[idx] = new_row
            updated = True
            break
    if not updated:
        rows.append(new_row)

    _save_rows(ledger_path, rows)


# 场外基金最小摩擦成本门槛（%）：BUY 信号需跑赢申赎成本才算真实盈利
MIN_NET_PROFIT_PCT = 0.25


def _infer_sina_etf_symbol(code: str) -> str:
    """根据 6 位 ETF 代码前缀自动推断上交所(sh)或深交所(sz)新浪代码。"""
    clean = str(code or "510300").strip().zfill(6)
    spec = BENCHMARK_ETF_MAP.get(clean)
    if spec:
        return spec.sina_symbol
    if clean.startswith(("15", "16", "18")):
        return f"sz{clean}"
    return f"sh{clean}"


def _judge_outcome(signal_type: str, ret_1d: float | None, ret_3d: float | None) -> str:
    """扣减交易摩擦成本后的客观胜负判定，防止微涨亏手续费虚增胜率。"""
    ref_ret = ret_3d if ret_3d is not None else ret_1d
    if ref_ret is None:
        return "待回填"

    sig = signal_type.upper()
    if sig == "BUY":
        if ref_ret >= MIN_NET_PROFIT_PCT:
            return "买入盈利"
        if ref_ret > -MIN_NET_PROFIT_PCT:
            return "微幅平盘(扣费打平)"
        return "买入亏损"
    if sig == "ALERT":
        if ref_ret < 0:
            return "成功避险"
        if ref_ret >= 1.0:
            return "误报卖飞"
        return "震荡观察"
    # WAIT
    return "观望合理" if ref_ret <= 1.5 else "观望踏空"


def _compute_forward_metrics(
    df: pd.DataFrame,
    pred_date: str,
    run_mode: str = "pre_close",
) -> tuple[float | None, float | None, float | None]:
    """区分盘中/盘后成交基准日，消除 post_close 前视偏差：
    - pre_close (14:25)：按 pred_date 当日收盘成交，评估其后 T+1 / T+3 收益；
    - post_close (21:00)：最早按 pred_date 后首个交易日收盘成交，评估成交后的 T+1 / T+3 收益。
    """
    if df is None or df.empty or "date" not in df.columns or "close" not in df.columns:
        return None, None, None

    work = df.copy()
    work["_d"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    work["_c"] = pd.to_numeric(work["close"], errors="coerce")
    work = work.dropna(subset=["_d", "_c"]).sort_values("_d").reset_index(drop=True)

    if run_mode == "post_close":
        exec_rows = work[work["_d"] > pred_date]
        if exec_rows.empty:
            return None, None, None
        base_date = str(exec_rows.iloc[0]["_d"])
        base_close = float(exec_rows.iloc[0]["_c"])
        after_rows = work[work["_d"] > base_date]
    else:
        base_rows = work[work["_d"] <= pred_date]
        reached_rows = work[work["_d"] >= pred_date]
        if base_rows.empty or reached_rows.empty:
            return None, None, None
        base_close = float(base_rows.iloc[-1]["_c"])
        after_rows = work[work["_d"] > pred_date]

    if base_close <= 0:
        return None, None, None

    ret_1d: float | None = None
    ret_3d: float | None = None
    if len(after_rows) >= 1:
        c1 = float(after_rows.iloc[0]["_c"])
        ret_1d = round((c1 / base_close - 1.0) * 100.0, 2)
    if len(after_rows) >= 3:
        c3 = float(after_rows.iloc[2]["_c"])
        ret_3d = round((c3 / base_close - 1.0) * 100.0, 2)

    return round(base_close, 4), ret_1d, ret_3d


def backfill_ledger(
    ledger_path: Path,
    hist_provider: HistProvider | None = None,
) -> int:
    """自动扫描未闭环(PENDING)记录，回填 T+1/T+3 实际涨跌幅并判定胜负，返回更新行数。"""
    rows = _load_rows(ledger_path)
    if not rows:
        return 0

    provider = hist_provider or (lambda sym: ak.fund_etf_hist_sina(symbol=sym))
    hist_cache: dict[str, pd.DataFrame] = {}
    changed_count = 0

    for row in rows:
        if row["status"] == "SETTLED":
            continue

        code = str(row["target_etf_code"] or "510300").zfill(6)
        sina_symbol = _infer_sina_etf_symbol(code)

        if sina_symbol not in hist_cache:
            try:
                hist_cache[sina_symbol] = provider(sina_symbol)
            except Exception as exc:  # noqa: BLE001
                logger.warning("回填账本获取 ETF %s 行情失败: %s", code, exc)
                hist_cache[sina_symbol] = pd.DataFrame()

        base_close, ret_1d, ret_3d = _compute_forward_metrics(
            hist_cache[sina_symbol],
            row["date"],
            run_mode=row.get("run_mode", "pre_close"),
        )
        if base_close is None:
            continue

        new_base = f"{base_close:.4f}"
        new_1d = f"{ret_1d:+.2f}" if ret_1d is not None else ""
        new_3d = f"{ret_3d:+.2f}" if ret_3d is not None else ""
        new_outcome = _judge_outcome(row["signal_type"], ret_1d, ret_3d)
        new_status = "SETTLED" if ret_3d is not None else "PENDING"

        if (
            row["base_close"] != new_base
            or row["ret_1d_pct"] != new_1d
            or row["ret_3d_pct"] != new_3d
            or row["outcome"] != new_outcome
            or row["status"] != new_status
        ):
            row["base_close"] = new_base
            row["ret_1d_pct"] = new_1d
            row["ret_3d_pct"] = new_3d
            row["outcome"] = new_outcome
            row["status"] = new_status
            changed_count += 1

    if changed_count > 0:
        _save_rows(ledger_path, rows)
        logger.info("预测账本已自动回填更新 %d 条历史记录: %s", changed_count, ledger_path)
    return changed_count


def format_yesterday_deviation(ledger_path: Path, today_str: str) -> str | None:
    """获取最近一个历史交易日的预测与已回填实际结果，供 Stage 1 自我纠偏。"""
    rows = _load_rows(ledger_path)
    prev_rows = [r for r in rows if r["date"] < today_str]
    if not prev_rows:
        return None

    last = prev_rows[-1]
    r1 = f"{last['ret_1d_pct']}%" if last["ret_1d_pct"] else "待公布"
    r3 = f"{last['ret_3d_pct']}%" if last["ret_3d_pct"] else "待满3日"
    return (
        f"最近记录({last['date']} [{last['run_mode']}]): 市场定调={last['market_regime']}, "
        f"预警={last['alert_level']}, 信号={last['signal_type']}, 标的={last['target_name']}({last['target_etf_code']}), "
        f"当时打分={last['ai_score']}分 | 实际T+1涨跌={r1}, T+3涨跌={r3}, 账本判定={last['outcome']}。"
    )


def format_weekly_ledger_markdown(
    ledger_path: Path,
    end_date: date,
    days: int = 7,
) -> str | None:
    """将过去 days 天已回填的预测账本汇总为周度胜率统计与对照表。"""
    rows = _load_rows(ledger_path)
    if not rows:
        return None

    start_str = (end_date - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    week_rows = [r for r in rows if start_str <= r["date"] <= end_str]
    if not week_rows:
        return None

    buy_rows = [r for r in week_rows if r["signal_type"] == "BUY" and (r["ret_3d_pct"] or r["ret_1d_pct"])]
    buy_wins = [r for r in buy_rows if r["outcome"] == "买入盈利"]
    buy_rets = [float(r["ret_3d_pct"] or r["ret_1d_pct"]) for r in buy_rows]
    buy_win_rate = f"{len(buy_wins) / len(buy_rows) * 100:.1f}% ({len(buy_wins)}/{len(buy_rows)})" if buy_rows else "本周无BUY信号"
    avg_buy_ret = f"{sum(buy_rets) / len(buy_rets):+.2f}%" if buy_rets else "N/A"

    alert_rows = [r for r in week_rows if r["signal_type"] == "ALERT" and (r["ret_3d_pct"] or r["ret_1d_pct"])]
    alert_hits = [r for r in alert_rows if r["outcome"] == "成功避险"]
    alert_false = [r for r in alert_rows if r["outcome"] == "误报卖飞"]
    alert_stat = (
        f"成功避险 {len(alert_hits)} 次 / 误报卖飞 {len(alert_false)} 次 (共 {len(alert_rows)} 次)"
        if alert_rows
        else "本周无高危预警"
    )

    lines = [
        f"**账本统计汇总**：≥80分买入胜率 = `{buy_win_rate}`，平均收益 = `{avg_buy_ret}` | 橙/红风险预警 = `{alert_stat}`\n",
        "| 日期 | 模式 | 市场定调/预警 | 信号与标的 | AI打分 | T+1涨跌(%) | 后续3日实际涨跌(%) | 账本判定(状态) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in week_rows:
        r1 = f"{r['ret_1d_pct']}%" if r["ret_1d_pct"] else "待回填"
        r3 = f"{r['ret_3d_pct']}%" if r["ret_3d_pct"] else "待满3日"
        lines.append(
            f"| {r['date']} | {r['run_mode']} | {r['market_regime']}/{r['alert_level']} | "
            f"[{r['signal_type']}] {r['target_name']}({r['target_etf_code']}) | {r['ai_score']} | "
            f"{r1} | {r3} | {r['outcome']}({r['status']}) |"
        )
    return "\n".join(lines)
