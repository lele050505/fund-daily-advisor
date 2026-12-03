"""支付宝场外基金持仓盈亏精算模块。

核心规则：
1. 15:00 前下单（after_15=0）：按当日（或顺延最近交易日）收盘净值确认；
2. 15:00 后或非交易日下单（after_15=1）：按下一交易日收盘净值确认；
3. 买入份额 = 投入金额 * (1 - 申购费率) / 确认日单位净值；
4. 最近一笔买入确认起持有不足 7 个自然日，赎回通常收取 1.5% 惩罚性手续费，需强提醒。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import akshare as ak
import pandas as pd
import requests

from src.etf_benchmark import BenchmarkETFMetric, map_fund_to_benchmark_etf

logger = logging.getLogger(__name__)


@dataclass
class PositionSummary:
    """单只基金的汇总持仓与盈亏结果。"""

    fund_code: str
    fund_name: str
    fund_type: str
    fund_company: str
    shares: float
    cost_amount: float
    avg_cost_nav: float
    latest_nav: float
    latest_nav_date: str
    current_price: float
    price_source: str  # "盘中估值" 或 "最新确认净值"
    estimate_pct: float | None
    market_value: float
    pnl_amount: float
    pnl_pct: float
    peak_return_pct: float = 0.0
    drawdown_from_peak_pct: float = 0.0
    trailing_stop_triggered: bool = False
    weight_pct: float = 0.0
    last_buy_date: str = ""
    hold_days: int = 0
    min_hold_days: int = 0
    max_hold_days: int = 0
    free_redeem_ratio: float = 0.0
    short_hold_warning: bool = False
    fee_guard_status: str = ""  # LOCKED_7D / PARTIAL_7D / UNLOCKED / PENDING
    unlock_date: str = ""
    penalty_fee_yuan: float = 0.0
    estimated_redemption_fee: str = ""
    mapped_etf_code: str = ""
    mapped_etf_name: str = ""
    mapped_etf_flow_brief: str = ""
    pending_amount: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class PortfolioReport:
    """个人组合盈亏总览。"""

    as_of_date: str
    total_cost: float
    total_market_value: float
    total_pnl: float
    total_pnl_pct: float
    total_pending_amount: float
    positions: list[PositionSummary]
    summary_text: str


NavProvider = Callable[[str], pd.DataFrame]
RealtimeProvider = Callable[[str], dict[str, Any] | None]


def load_holdings_csv(csv_path: Path) -> pd.DataFrame:
    """读取用户持仓 CSV，强制保留 6 位基金代码前导零。"""
    if not csv_path.exists():
        logger.warning("持仓文件不存在: %s", csv_path)
        return pd.DataFrame(
            columns=["fund_code", "fund_name", "buy_date", "after_15", "amount", "fee_rate", "action"]
        )

    df = pd.read_csv(
        csv_path,
        dtype={"fund_code": str, "fund_name": str, "buy_date": str, "action": str, "track_etf": str},
        comment="#",
    )
    if df.empty:
        return df

    df = df.dropna(subset=["fund_code", "buy_date", "amount"]).copy()
    df["fund_code"] = df["fund_code"].astype(str).str.strip().str.zfill(6)
    df["fund_name"] = df.get("fund_name", "").fillna("").astype(str).str.strip()
    df["buy_date"] = df["buy_date"].astype(str).str.strip()
    df["after_15"] = pd.to_numeric(df.get("after_15", 0), errors="coerce").fillna(0).astype(int)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["fee_rate"] = pd.to_numeric(df.get("fee_rate", 0.0), errors="coerce").fillna(0.0)
    df["action"] = df.get("action", "buy").fillna("buy").astype(str).str.strip().str.lower()
    if "track_etf" in df.columns:
        df["track_etf"] = df["track_etf"].fillna("").astype(str).str.strip()
    else:
        df["track_etf"] = ""
    return df[df["amount"] > 0].reset_index(drop=True)


def fetch_fund_nav_history(fund_code: str) -> pd.DataFrame:
    """通过 AKShare 获取单只开放式基金历史单位净值。"""
    df = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
    if df is None or df.empty:
        return pd.DataFrame(columns=["nav_date", "nav"])

    date_col = "净值日期" if "净值日期" in df.columns else df.columns[0]
    nav_col = "单位净值" if "单位净值" in df.columns else df.columns[1]

    out = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d"),
            "nav": pd.to_numeric(df[nav_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["nav_date", "nav"])
    out = out[out["nav"] > 0].sort_values("nav_date").reset_index(drop=True)
    return out


def fetch_fund_realtime_estimate(fund_code: str, timeout: int = 5) -> dict[str, Any] | None:
    """尝试请求天天基金盘中估值接口，失败时返回 None 以自动降级。"""
    url = f"https://fundgz.1234567.com.cn/js/{fund_code}.js"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FundDailyAdvisor/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        match = re.search(r"jsonpgz\((\{.*?\})\)", resp.text)
        if not match:
            return None
        payload = json.loads(match.group(1))
        gsz = float(payload["gsz"])
        if gsz <= 0:
            return None
        return {
            "fund_code": str(payload.get("fundcode", fund_code)).zfill(6),
            "name": str(payload.get("name", "")).strip(),
            "gsz": gsz,
            "gszzl": float(payload.get("gszzl", 0.0)),
            "gztime": str(payload.get("gztime", "")),
            "dwjz": float(payload.get("dwjz", gsz)),
            "jzrq": str(payload.get("jzrq", "")),
        }
    except Exception as exc:  # noqa: BLE001
        logger.info("基金 %s 盘中估值不可用，将降级使用最新确认净值: %s", fund_code, exc)
        return None


def resolve_confirm_nav(
    nav_df: pd.DataFrame, buy_date: str, after_15: int
) -> tuple[str | None, float | None]:
    """根据支付宝 T+1 确认规则匹配确认日期与确认净值。

    - after_15 == 0：匹配 nav_date >= buy_date 的首个交易日净值
    - after_15 == 1：匹配 nav_date > buy_date 的首个交易日净值
    """
    if nav_df.empty:
        return None, None

    if int(after_15) == 1:
        matched = nav_df[nav_df["nav_date"] > buy_date]
    else:
        matched = nav_df[nav_df["nav_date"] >= buy_date]

    if matched.empty:
        return None, None

    first_row = matched.iloc[0]
    return str(first_row["nav_date"]), float(first_row["nav"])


def _infer_fund_company(fund_name: str) -> str:
    """根据基金名称前缀识别所属公募基金公司，用于同公司基金转换推荐。"""
    companies = (
        "易方达", "招商", "国联安", "华夏", "华泰柏瑞", "南方", "广发", "富国",
        "博时", "嘉实", "汇添富", "工银瑞信", "工银", "兴证全球", "兴全", "交银",
        "中欧", "景顺长城", "天弘", "国泰", "华安", "鹏华", "银华", "永赢",
        "诺安", "中加", "金信", "泰信", "东方阿尔法", "宏利", "摩根",
    )
    name = (fund_name or "").strip()
    for comp in companies:
        if name.startswith(comp) or comp in name:
            return comp
    return "待核实"


def _is_penalty_free_cash_fund(fund_name: str) -> bool:
    """识别无 7 天 1.5% 惩罚性赎回费的货币/现金管理类基金。"""
    name = (fund_name or "").strip()
    return any(kw in name for kw in ("货币", "现金", "余额宝", "添利", "天天宝"))


def _resolve_current_price(
    today_str: str,
    latest_nav: float,
    latest_nav_date: str,
    realtime: dict[str, Any] | None,
) -> tuple[float, str, float | None]:
    """净值优先级铁律：今日真实收盘净值已公布时绝对优先，绝不用盘中假估值覆盖。"""
    if latest_nav_date >= today_str:
        return latest_nav, "最新确认净值", None
    if realtime and realtime.get("gztime", "").startswith(today_str):
        return float(realtime["gsz"]), "盘中估值", float(realtime["gszzl"])
    if realtime and latest_nav_date < today_str:
        return float(realtime["gsz"]), "盘中估值", float(realtime["gszzl"])
    return latest_nav, "最新确认净值", None


def _compute_real_peak_return_pct(
    lots: list[dict[str, Any]],
    nav_df: pd.DataFrame,
    current_price: float,
    current_pnl_pct: float,
) -> tuple[float, float]:
    """按每日真实已确认持仓批次重算历史组合浮盈曲线，杜绝补仓伪造虚假峰值。"""
    if not lots or nav_df.empty:
        return round(current_pnl_pct, 2), 0.0

    earliest_confirm = min(l["confirm_date"] for l in lots)
    sub_df = nav_df[nav_df["nav_date"] >= earliest_confirm]
    peak_ret = round(current_pnl_pct, 2)

    for _, row in sub_df.iterrows():
        d_str = str(row["nav_date"])
        nav_val = float(row["nav"])
        active_shares = sum(l["shares"] for l in lots if l["confirm_date"] <= d_str)
        active_cost = sum(l["cost"] for l in lots if l["confirm_date"] <= d_str)
        if active_shares > 1e-6 and active_cost > 0:
            day_ret = round(((active_shares * nav_val - active_cost) / active_cost) * 100.0, 2)
            if day_ret > peak_ret:
                peak_ret = day_ret

    drawdown = round(max(0.0, peak_ret - current_pnl_pct), 2)
    return peak_ret, drawdown


def _infer_fund_type(fund_name: str) -> str:
    """根据基金名称推断基金类型标签。"""
    upper_name = (fund_name or "").upper()
    if "联接" in upper_name:
        return "场外联接"
    if "ETF" in upper_name and "联接" not in upper_name:
        return "场内ETF"
    if any(kw in upper_name for kw in ("货币", "短债", "债券", "纯债")):
        return "固收/货币"
    if upper_name.endswith("C") or "(C)" in upper_name or "C类" in upper_name:
        return "场外C类"
    if upper_name.endswith("A") or "(A)" in upper_name or "A类" in upper_name:
        return "场外A类"
    return "主动混合/场外指数"


def _estimate_redemption_fee(
    fund_name: str,
    min_hold_days: int,
    max_hold_days: int,
    free_redeem_ratio: float,
    has_confirmed: bool,
) -> str:
    """结合 FIFO 分批持有天数估算支付宝当前适用的赎回费率。"""
    if not has_confirmed:
        return "待确认（在途资金）"

    upper_name = (fund_name or "").strip().upper()
    is_c_class = (
        upper_name.endswith("C")
        or "(C)" in upper_name
        or "联接C" in upper_name
        or "C类" in upper_name
    )

    if max_hold_days < 7 or free_redeem_ratio <= 0.0:
        return "1.50%（不满7天惩罚性赎回费红线）"

    if min_hold_days >= 7 or free_redeem_ratio >= 99.99:
        if is_c_class:
            return "0.00%（C类满7天免赎回费）"
        return "约0.50%（满7天常规费率，以支付宝实际为准）"

    # 部分批次满 7 天、部分批次不满 7 天（FIFO 先进先出）
    base_fee = "0.00%" if is_c_class else "约0.50%"
    return f"FIFO分批(前{free_redeem_ratio:.0f}%份额满7天{base_fee}，其余不满7天收1.50%)"


def _format_portfolio_summary(report: PortfolioReport) -> str:
    """将组合盈亏报告格式化为精准 Markdown 表格，消除大模型算术负担。"""
    if not report.positions:
        return "当前持仓列表为空（当前为空仓状态），暂无个人持仓盈亏明细。"

    lines = [
        f"核算基准日期: {report.as_of_date}",
        (
            f"**组合总投入(已确认)**: `{report.total_cost:.2f}` 元 | "
            f"**当前总市值**: `{report.total_market_value:.2f}` 元 | "
            f"**累计浮动盈亏**: `{report.total_pnl:+.2f}` 元 (`{report.total_pnl_pct:+.2f}%`)"
        ),
    ]
    if report.total_pending_amount > 0:
        lines.append(f"**在途待确认金额**: `{report.total_pending_amount:.2f}` 元（尚未出确认净值，暂不计入浮动盈亏）")

    lines.append("\n### 已预计算持仓精准核算表（请直接引用表中数值，严禁重新计算或修改）")
    lines.append(
        "| 基金名称(代码) | 类别/公司 | 最近买入日 | 持有自然日 | 加权平均成本 | 当前参考净值 | 累计投入(元) | 当前市值(元/占比) | 浮动盈亏(元/%) | 持有期最高收益/回撤 | 当前适用赎回费率 | 映射赛道ETF资金面 |"
    )
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |")
    for pos in report.positions:
        hold_str = (
            f"{pos.min_hold_days}~{pos.max_hold_days}天"
            if pos.max_hold_days > pos.min_hold_days
            else f"{pos.hold_days}天"
        )
        est_tag = f"({pos.estimate_pct:+.2f}%)" if pos.estimate_pct is not None else ""
        price_str = f"{pos.current_price:.4f} [{pos.price_source}{est_tag}]"
        etf_str = pos.mapped_etf_flow_brief or f"{pos.mapped_etf_name}({pos.mapped_etf_code})"
        pending_note = f" (含在途{pos.pending_amount:.0f}元)" if pos.pending_amount > 0 else ""
        stop_tag = " 🟠触发移动止盈" if pos.trailing_stop_triggered else ""
        peak_str = f"最高{pos.peak_return_pct:+.2f}% / 回撤{pos.drawdown_from_peak_pct:.2f}%{stop_tag}"
        if pos.fee_guard_status == "LOCKED_7D":
            fee_display = f"🔒LOCKED_7D: 1.50%惩罚费(约{pos.penalty_fee_yuan:.2f}元), {pos.unlock_date}解禁"
        elif pos.fee_guard_status == "PARTIAL_7D":
            fee_display = f"⚠️PARTIAL_7D: {pos.estimated_redemption_fee}, 余份惩罚费约{pos.penalty_fee_yuan:.2f}元({pos.unlock_date}解禁)"
        else:
            fee_display = pos.estimated_redemption_fee
        lines.append(
            f"| {pos.fund_name}({pos.fund_code}) | {pos.fund_type}/{pos.fund_company} | "
            f"{pos.last_buy_date or '待定'} | {hold_str} | "
            f"{pos.avg_cost_nav:.4f} | {price_str} | "
            f"{pos.cost_amount:.2f}{pending_note} | {pos.market_value:.2f} ({pos.weight_pct:.1f}%) | "
            f"{pos.pnl_amount:+.2f} ({pos.pnl_pct:+.2f}%) | {peak_str} | "
            f"{fee_display} | {etf_str} |"
        )
    return "\n".join(lines)


def calculate_portfolio(
    csv_path: Path,
    as_of_date: date | None = None,
    nav_provider: NavProvider | None = None,
    realtime_provider: RealtimeProvider | None = None,
    etf_benchmarks: dict[str, Any] | None = None,
) -> PortfolioReport:
    """计算支付宝场外基金持仓明细与总盈亏。"""
    today = as_of_date or date.today()
    today_str = today.strftime("%Y-%m-%d")
    holdings_df = load_holdings_csv(csv_path)

    if holdings_df.empty:
        empty_report = PortfolioReport(
            as_of_date=today_str,
            total_cost=0.0,
            total_market_value=0.0,
            total_pnl=0.0,
            total_pnl_pct=0.0,
            total_pending_amount=0.0,
            positions=[],
            summary_text="",
        )
        empty_report.summary_text = _format_portfolio_summary(empty_report)
        return empty_report

    get_nav = nav_provider or fetch_fund_nav_history
    get_realtime = realtime_provider or fetch_fund_realtime_estimate

    positions: list[PositionSummary] = []

    for fund_code, group in holdings_df.groupby("fund_code", sort=False):
        fund_code_str = str(fund_code).zfill(6)
        fund_name = next((n for n in group["fund_name"] if n), fund_code_str)

        try:
            nav_df = get_nav(fund_code_str)
        except Exception as exc:  # noqa: BLE001
            logger.warning("获取基金 %s 历史净值失败: %s", fund_code_str, exc)
            nav_df = pd.DataFrame(columns=["nav_date", "nav"])

        realtime = get_realtime(fund_code_str)
        if realtime and realtime.get("name") and fund_name == fund_code_str:
            fund_name = realtime["name"]

        lots: list[dict[str, Any]] = []
        pending_amount = 0.0
        last_buy_date = ""
        notes: list[str] = []

        ordered = group.sort_values(["buy_date", "after_15"])
        for _, row in ordered.iterrows():
            action = str(row["action"])
            amount = float(row["amount"])
            fee_rate = float(row["fee_rate"])
            buy_date = str(row["buy_date"])
            after_15 = int(row["after_15"])
            if action == "buy":
                last_buy_date = buy_date

            confirm_date, confirm_nav = resolve_confirm_nav(nav_df, buy_date, after_15)
            if confirm_date is None or confirm_nav is None:
                if action == "buy":
                    pending_amount += amount
                    notes.append(f"{buy_date} 买入 {amount:.2f}元 待确认净值")
                else:
                    notes.append(f"{buy_date} 卖出 {amount:.2f}元 待确认净值")
                continue

            if action == "sell":
                remain_sell = amount / confirm_nav
                while remain_sell > 1e-8 and lots:
                    head = lots[0]
                    if head["shares"] <= remain_sell + 1e-8:
                        remain_sell -= head["shares"]
                        lots.pop(0)
                    else:
                        keep_ratio = (head["shares"] - remain_sell) / head["shares"]
                        head["shares"] -= remain_sell
                        head["cost"] *= keep_ratio
                        remain_sell = 0.0
            else:
                net_amount = amount * max(0.0, 1.0 - fee_rate)
                shares = net_amount / confirm_nav
                lots.append({"confirm_date": confirm_date, "shares": shares, "cost": amount})

        total_shares = sum(l["shares"] for l in lots)
        total_cost = sum(l["cost"] for l in lots)

        # 若已全部赎回且无在途，则跳过展示
        if total_shares <= 1e-6 and pending_amount <= 0:
            continue

        if not nav_df.empty:
            latest_nav = float(nav_df.iloc[-1]["nav"])
            latest_nav_date = str(nav_df.iloc[-1]["nav_date"])
        else:
            latest_nav = realtime["dwjz"] if realtime else 1.0
            latest_nav_date = realtime["jzrq"] if realtime else today_str

        # 优先采用真实确认净值；仅当今日净值尚未公布时采用盘中实时估值
        current_price, price_source, estimate_pct = _resolve_current_price(
            today_str, latest_nav, latest_nav_date, realtime
        )

        market_value = total_shares * current_price
        pnl_amount = market_value - total_cost
        pnl_pct = (pnl_amount / total_cost * 100.0) if total_cost > 0 else 0.0
        avg_cost_nav = (total_cost / total_shares) if total_shares > 0 else 0.0

        lot_days_and_shares: list[tuple[int, float, date]] = []
        for l in lots:
            confirm_dt = datetime.strptime(l["confirm_date"], "%Y-%m-%d").date()
            d_cnt = max(0, (today - confirm_dt).days)
            lot_days_and_shares.append((d_cnt, l["shares"], confirm_dt + timedelta(days=7)))

        has_confirmed = total_shares > 1e-6 and bool(lot_days_and_shares)
        if lot_days_and_shares:
            min_hold_days = min(d for d, _, _ in lot_days_and_shares)
            max_hold_days = max(d for d, _, _ in lot_days_and_shares)
            hold_days = min_hold_days
            free_shares = sum(s for d, s, _ in lot_days_and_shares if d >= 7)
            locked_shares = sum(s for d, s, _ in lot_days_and_shares if d < 7)
            locked_unlock_dates = [u for d, _, u in lot_days_and_shares if d < 7]
            free_redeem_ratio = round((free_shares / total_shares) * 100.0, 2) if total_shares > 0 else 0.0
            unlock_date = min(locked_unlock_dates).strftime("%Y-%m-%d") if locked_unlock_dates else ""
            penalty_fee_yuan = round(locked_shares * current_price * 0.015, 2)
        else:
            min_hold_days = 0
            max_hold_days = 0
            hold_days = 0
            free_redeem_ratio = 0.0
            unlock_date = ""
            penalty_fee_yuan = 0.0

        is_cash_fund = _is_penalty_free_cash_fund(fund_name)
        if not has_confirmed:
            fee_guard_status = "PENDING"
        elif is_cash_fund:
            fee_guard_status = "UNLOCKED"
            unlock_date = ""
            penalty_fee_yuan = 0.0
        elif free_redeem_ratio <= 0.0:
            fee_guard_status = "LOCKED_7D"
        elif free_redeem_ratio < 99.99:
            fee_guard_status = "PARTIAL_7D"
        else:
            fee_guard_status = "UNLOCKED"

        short_hold_warning = has_confirmed and min_hold_days < 7 and (not is_cash_fund)
        fund_type = _infer_fund_type(fund_name)
        fund_company = _infer_fund_company(fund_name)
        estimated_redemption_fee = (
            "0.00%（货币基金免惩罚费）"
            if (has_confirmed and is_cash_fund)
            else _estimate_redemption_fee(
                fund_name, min_hold_days, max_hold_days, free_redeem_ratio, has_confirmed
            )
        )

        # 计算持有期真实组合最高收益率与相对最高点回撤（动态移动止盈雷达）
        if has_confirmed:
            peak_return_pct, drawdown_from_peak_pct = _compute_real_peak_return_pct(
                lots, nav_df, current_price, pnl_pct
            )
        else:
            peak_return_pct = round(pnl_pct, 2)
            drawdown_from_peak_pct = 0.0
        trailing_stop_triggered = has_confirmed and peak_return_pct >= 10.0 and drawdown_from_peak_pct >= 3.5

        explicit_etf = next((str(x).strip() for x in group.get("track_etf", []) if str(x).strip()), None)
        mapped_etf_code, mapped_etf_name = map_fund_to_benchmark_etf(fund_name, explicit_etf)
        by_code_map: dict[str, BenchmarkETFMetric] = (etf_benchmarks or {}).get("by_code", {})
        mapped_metric = by_code_map.get(mapped_etf_code)
        mapped_etf_flow_brief = mapped_metric.brief_str() if mapped_metric else ""

        positions.append(
            PositionSummary(
                fund_code=fund_code_str,
                fund_name=fund_name,
                fund_type=fund_type,
                fund_company=fund_company,
                shares=round(total_shares, 4),
                cost_amount=round(total_cost, 2),
                avg_cost_nav=round(avg_cost_nav, 4),
                latest_nav=round(latest_nav, 4),
                latest_nav_date=latest_nav_date,
                current_price=round(current_price, 4),
                price_source=price_source,
                estimate_pct=round(estimate_pct, 2) if estimate_pct is not None else None,
                market_value=round(market_value, 2),
                pnl_amount=round(pnl_amount, 2),
                pnl_pct=round(pnl_pct, 2),
                peak_return_pct=peak_return_pct,
                drawdown_from_peak_pct=drawdown_from_peak_pct,
                trailing_stop_triggered=trailing_stop_triggered,
                last_buy_date=last_buy_date,
                hold_days=hold_days,
                min_hold_days=min_hold_days,
                max_hold_days=max_hold_days,
                free_redeem_ratio=free_redeem_ratio,
                short_hold_warning=short_hold_warning,
                fee_guard_status=fee_guard_status,
                unlock_date=unlock_date,
                penalty_fee_yuan=penalty_fee_yuan,
                estimated_redemption_fee=estimated_redemption_fee,
                mapped_etf_code=mapped_etf_code,
                mapped_etf_name=mapped_etf_name,
                mapped_etf_flow_brief=mapped_etf_flow_brief,
                pending_amount=round(pending_amount, 2),
                notes=notes,
            )
        )

    total_cost_sum = round(sum(p.cost_amount for p in positions), 2)
    total_mv_sum = round(sum(p.market_value for p in positions), 2)
    total_pnl_sum = round(total_mv_sum - total_cost_sum, 2)
    total_pnl_pct = round((total_pnl_sum / total_cost_sum * 100.0), 2) if total_cost_sum > 0 else 0.0
    total_pending = round(sum(p.pending_amount for p in positions), 2)

    for p in positions:
        p.weight_pct = round((p.market_value / total_mv_sum * 100.0), 2) if total_mv_sum > 0 else 0.0

    report = PortfolioReport(
        as_of_date=today_str,
        total_cost=total_cost_sum,
        total_market_value=total_mv_sum,
        total_pnl=total_pnl_sum,
        total_pnl_pct=total_pnl_pct,
        total_pending_amount=total_pending,
        positions=positions,
        summary_text="",
    )
    report.summary_text = _format_portfolio_summary(report)
    return report
