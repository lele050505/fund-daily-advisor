"""全市场资金流与基金排行采集模块。

由于支付宝等场外公募基金仅按季度披露申购赎回份额，每日真实盘中资金流向
主要通过场内 ETF 行情、A股行业板块主力资金流以及开放式基金近期业绩排行来映射。
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date
from typing import Any, Callable, TypeVar

import akshare as ak
import pandas as pd

from src.etf_benchmark import collect_benchmark_etf_flows

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _retry_call(fn: Callable[[], T], retries: int = 2, delay_sec: float = 2.0) -> T:
    """轻量指数退避重试，应对 GitHub Actions 海外节点偶发 502/断连。"""
    last_exc: Exception | None = None
    for i in range(retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if i < retries:
                time.sleep(delay_sec * (i + 1))
    assert last_exc is not None
    raise last_exc


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """从 DataFrame 列名中按优先级匹配存在的列名。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _to_numeric(series: pd.Series) -> pd.Series:
    """清洗并转换为数值类型，兼容带 % 或逗号的字符串。"""
    cleaned = (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def fetch_etf_flow_summary(top_n: int = 10) -> dict[str, Any]:
    """拉取全市场场内 ETF 行情：东财主源(重试) -> 新浪 ETF 备用源降级。"""
    result: dict[str, Any] = {
        "ok": False,
        "source": "",
        "top_gainers": [],
        "top_losers": [],
        "top_turnover": [],
        "error": None,
    }
    sources = [
        ("东方财富", lambda: ak.fund_etf_spot_em()),
        ("新浪财经兜底", lambda: ak.fund_etf_category_sina(symbol="ETF基金")),
    ]
    errors: list[str] = []
    for src_name, loader in sources:
        try:
            df = _retry_call(loader, retries=1, delay_sec=2.0)
            if df is None or df.empty:
                raise ValueError(f"{src_name}返回空表")

            code_col = _pick_column(df, ["代码", "基金代码"])
            name_col = _pick_column(df, ["名称", "基金简称"])
            pct_col = _pick_column(df, ["涨跌幅"])
            amt_col = _pick_column(df, ["成交额"])
            price_col = _pick_column(df, ["最新价", "现价"])

            if not all([code_col, name_col, pct_col, amt_col]):
                raise ValueError(f"ETF 字段缺失，现有列: {list(df.columns)}")

            work = df.copy()
            work["_pct"] = _to_numeric(work[pct_col])
            work["_amt"] = _to_numeric(work[amt_col])
            work["_price"] = _to_numeric(work[price_col]) if price_col else None
            work = work.dropna(subset=["_pct", "_amt"])

            # 过滤成交额过小的僵尸 ETF（阈值 5000 万元，若过滤后不足则放宽）
            liquid = work[work["_amt"] >= 5e7]
            if len(liquid) < top_n * 2:
                liquid = work[work["_amt"] > 0]

            def _extract_rows(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
                rows = []
                for _, r in sub_df.iterrows():
                    raw_code = re.sub(r"^[a-zA-Z]+", "", str(r[code_col])).strip()
                    rows.append(
                        {
                            "code": raw_code.zfill(6),
                            "name": str(r[name_col]),
                            "pct_change": round(float(r["_pct"]), 2),
                            "turnover_yi": round(float(r["_amt"]) / 1e8, 2),
                            "price": round(float(r["_price"]), 4) if pd.notna(r["_price"]) else None,
                        }
                    )
                return rows

            result["top_gainers"] = _extract_rows(liquid.sort_values("_pct", ascending=False).head(top_n))
            result["top_losers"] = _extract_rows(liquid.sort_values("_pct", ascending=True).head(top_n))
            result["top_turnover"] = _extract_rows(liquid.sort_values("_amt", ascending=False).head(top_n))
            result["ok"] = True
            result["source"] = src_name
            return result
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{src_name}: {exc}")
            logger.warning("拉取场内 ETF 行情(%s)失败: %s", src_name, exc)

    result["error"] = " | ".join(errors)
    return result


def fetch_sector_fund_flow(indicator: str = "今日", top_n: int = 10) -> dict[str, Any]:
    """拉取 A 股行业板块主力资金流向（支持 '今日' 或 '5日'）。"""
    result: dict[str, Any] = {
        "ok": False,
        "indicator": indicator,
        "inflow_top": [],
        "outflow_top": [],
        "error": None,
    }
    try:
        sector_fn = getattr(ak, "stock_fund_flow_sector_rank_em", None) or getattr(
            ak, "stock_sector_fund_flow_rank"
        )
        df = _retry_call(
            lambda: sector_fn(indicator=indicator, sector_type="行业资金流"),
            retries=1,
            delay_sec=1.5,
        )
        if df is None or df.empty:
            result["error"] = f"stock_sector_fund_flow_rank({indicator}) 返回空表"
            return result

        name_col = _pick_column(df, ["名称", "行业名称"])
        pct_col = _pick_column(df, [f"{indicator}涨跌幅", "涨跌幅", "今日涨跌幅", "5日涨跌幅"])
        net_col = _pick_column(
            df,
            [
                f"{indicator}主力净流入-净额",
                "主力净流入-净额",
                "今日主力净流入-净额",
                "5日主力净流入-净额",
            ],
        )
        net_pct_col = _pick_column(
            df,
            [
                f"{indicator}主力净流入-净占比",
                "主力净流入-净占比",
                "今日主力净流入-净占比",
                "5日主力净流入-净占比",
            ],
        )

        if not name_col or not net_col:
            result["error"] = f"板块资金流字段缺失，现有列: {list(df.columns)}"
            return result

        work = df.copy()
        work["_net"] = _to_numeric(work[net_col])
        work["_pct"] = _to_numeric(work[pct_col]) if pct_col else 0.0
        work["_net_pct"] = _to_numeric(work[net_pct_col]) if net_pct_col else 0.0
        work = work.dropna(subset=["_net"])

        def _extract(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
            rows = []
            for _, r in sub_df.iterrows():
                rows.append(
                    {
                        "sector": str(r[name_col]),
                        "pct_change": round(float(r["_pct"]), 2) if pd.notna(r["_pct"]) else 0.0,
                        "net_inflow_yi": round(float(r["_net"]) / 1e8, 2),
                        "net_ratio": round(float(r["_net_pct"]), 2) if pd.notna(r["_net_pct"]) else 0.0,
                    }
                )
            return rows

        result["inflow_top"] = _extract(work.sort_values("_net", ascending=False).head(top_n))
        result["outflow_top"] = _extract(work.sort_values("_net", ascending=True).head(top_n))
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("拉取行业板块资金流(%s)失败: %s", indicator, exc)
        # 若是今日资金流且东财接口限流，自动降级到同花顺行业资金流接口
        if indicator == "今日":
            try:
                ths_df = ak.stock_fund_flow_industry_ths(symbol="即时")
                if ths_df is not None and not ths_df.empty and "净额" in ths_df.columns and "行业" in ths_df.columns:
                    ths_work = ths_df.copy()
                    ths_work["_net"] = _to_numeric(ths_work["净额"])
                    ths_work["_pct"] = _to_numeric(ths_work["行业-涨跌幅"]) if "行业-涨跌幅" in ths_work.columns else 0.0
                    ths_work = ths_work.dropna(subset=["_net"])

                    def _extract_ths(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
                        rows = []
                        for _, r in sub_df.iterrows():
                            rows.append(
                                {
                                    "sector": str(r["行业"]),
                                    "pct_change": round(float(r["_pct"]), 2) if pd.notna(r["_pct"]) else 0.0,
                                    "net_inflow_yi": round(float(r["_net"]), 2),  # 同花顺接口净额单位已是亿元
                                    "net_ratio": 0.0,
                                }
                            )
                        return rows

                    result["inflow_top"] = _extract_ths(ths_work.sort_values("_net", ascending=False).head(top_n))
                    result["outflow_top"] = _extract_ths(ths_work.sort_values("_net", ascending=True).head(top_n))
                    result["ok"] = True
                    result["source"] = "同花顺即时兜底"
                    result["error"] = None
                    return result
            except Exception as ths_exc:  # noqa: BLE001
                logger.warning("同花顺行业资金流兜底亦失败: %s", ths_exc)
        result["error"] = str(exc)
    return result


def fetch_open_fund_rank(top_n: int = 15) -> dict[str, Any]:
    """拉取全市场开放式公募基金近期排行，供支付宝场外选基对照。"""
    result: dict[str, Any] = {
        "ok": False,
        "weekly_top": [],
        "monthly_top": [],
        "error": None,
    }
    try:
        # 使用全部类型中的权益/混合/指数基金排行
        df = ak.fund_open_fund_rank_em(symbol="全部")
        if df is None or df.empty:
            result["error"] = "fund_open_fund_rank_em 返回空表"
            return result

        code_col = _pick_column(df, ["基金代码"])
        name_col = _pick_column(df, ["基金简称"])
        w1_col = _pick_column(df, ["近1周"])
        m1_col = _pick_column(df, ["近1月"])
        m3_col = _pick_column(df, ["近3月"])

        if not all([code_col, name_col, w1_col, m1_col]):
            result["error"] = f"开放式基金排行字段缺失，现有列: {list(df.columns)}"
            return result

        work = df.copy()
        work["_w1"] = _to_numeric(work[w1_col])
        work["_m1"] = _to_numeric(work[m1_col])
        work["_m3"] = _to_numeric(work[m3_col]) if m3_col else None

        def _extract(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
            rows = []
            for _, r in sub_df.iterrows():
                rows.append(
                    {
                        "code": str(r[code_col]).zfill(6),
                        "name": str(r[name_col]),
                        "w1_pct": round(float(r["_w1"]), 2) if pd.notna(r["_w1"]) else None,
                        "m1_pct": round(float(r["_m1"]), 2) if pd.notna(r["_m1"]) else None,
                        "m3_pct": round(float(r["_m3"]), 2) if pd.notna(r["_m3"]) else None,
                    }
                )
            return rows

        result["weekly_top"] = _extract(work.dropna(subset=["_w1"]).sort_values("_w1", ascending=False).head(top_n))
        result["monthly_top"] = _extract(work.dropna(subset=["_m1"]).sort_values("_m1", ascending=False).head(top_n))
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("拉取开放式基金排行失败: %s", exc)
        result["error"] = str(exc)
    return result


def collect_market_flow(ref_date: date | None = None) -> dict[str, Any]:
    """统一采集全市场资金流（以标杆 ETF 净流入风向标为核心）与基金候选池。"""
    benchmark_etf = collect_benchmark_etf_flows(ref_date=ref_date)
    etf = fetch_etf_flow_summary(top_n=10)
    sector_today = fetch_sector_fund_flow(indicator="今日", top_n=10)
    sector_5d = fetch_sector_fund_flow(indicator="5日", top_n=10)
    open_rank = fetch_open_fund_rank(top_n=12)

    lines: list[str] = [benchmark_etf["summary_text"], ""]
    source_tag = f"（{sector_today['source']}）" if sector_today.get("source") else ""
    lines.append(f"### 1. 行业板块主力资金流（今日{source_tag}）")
    if sector_today["ok"]:
        lines.append("【净流入 Top10】")
        for item in sector_today["inflow_top"]:
            lines.append(
                f"- {item['sector']}: 净流入 {item['net_inflow_yi']} 亿元 (净占比 {item['net_ratio']}%, 涨跌 {item['pct_change']}%)"
            )
        lines.append("【净流出 Top10】")
        for item in sector_today["outflow_top"]:
            lines.append(
                f"- {item['sector']}: 净流出 {abs(item['net_inflow_yi'])} 亿元 (净占比 {item['net_ratio']}%, 涨跌 {item['pct_change']}%)"
            )
    else:
        lines.append(f"- 今日行业资金流拉取失败: {sector_today['error']}")

    lines.append("\n### 2. 行业板块主力资金流（近5日趋势）")
    if sector_5d["ok"]:
        lines.append("【5日净流入 Top10】")
        for item in sector_5d["inflow_top"]:
            lines.append(
                f"- {item['sector']}: 5日净流入 {item['net_inflow_yi']} 亿元 (5日涨跌 {item['pct_change']}%)"
            )
        lines.append("【5日净流出 Top10】")
        for item in sector_5d["outflow_top"]:
            lines.append(
                f"- {item['sector']}: 5日净流出 {abs(item['net_inflow_yi'])} 亿元 (5日涨跌 {item['pct_change']}%)"
            )
    else:
        lines.append(f"- 5日行业资金流拉取失败: {sector_5d['error']}")

    lines.append("\n### 3. 场内 ETF 实时热度与涨跌（剔除低成交额）")
    if etf["ok"]:
        lines.append("【涨幅居前 Top10】")
        for item in etf["top_gainers"]:
            lines.append(f"- {item['code']} {item['name']}: {item['pct_change']}%, 成交 {item['turnover_yi']} 亿元")
        lines.append("【跌幅居前 Top10】")
        for item in etf["top_losers"]:
            lines.append(f"- {item['code']} {item['name']}: {item['pct_change']}%, 成交 {item['turnover_yi']} 亿元")
        lines.append("【成交额活跃 Top10】")
        for item in etf["top_turnover"]:
            lines.append(f"- {item['code']} {item['name']}: 成交 {item['turnover_yi']} 亿元, 涨跌 {item['pct_change']}%")
    else:
        lines.append(f"- 场内 ETF 行情拉取失败: {etf['error']}")

    lines.append("\n### 4. 全市场开放式公募基金近期强势榜（场外对照池）")
    if open_rank["ok"]:
        lines.append("【近1周涨幅 Top12】")
        for item in open_rank["weekly_top"]:
            lines.append(
                f"- {item['code']} {item['name']}: 近1周 {item['w1_pct']}%, 近1月 {item['m1_pct']}%"
            )
        lines.append("【近1月涨幅 Top12】")
        for item in open_rank["monthly_top"]:
            lines.append(
                f"- {item['code']} {item['name']}: 近1月 {item['m1_pct']}%, 近1周 {item['w1_pct']}%"
            )
    else:
        lines.append(f"- 开放式基金排行拉取失败: {open_rank['error']}")

    return {
        "benchmark_etf": benchmark_etf,
        "etf": etf,
        "sector_today": sector_today,
        "sector_5d": sector_5d,
        "open_rank": open_rank,
        "summary_text": "\n".join(lines),
    }


def compute_data_health(market_data: dict[str, Any], news_data: dict[str, Any]) -> dict[str, Any]:
    """数据源完整度门禁：关键行情缺失 >= 50% 或核心标杆 ETF 失败时强制降级观望，禁止开新仓。"""
    checks = {
        "benchmark_etf": bool((market_data.get("benchmark_etf") or {}).get("ok")),
        "etf": bool((market_data.get("etf") or {}).get("ok")),
        "sector_today": bool((market_data.get("sector_today") or {}).get("ok")),
        "global_news": int((news_data or {}).get("count", 0)) >= 5,
    }
    passed = sum(checks.values())
    ratio = passed / len(checks)
    degraded = (not checks["benchmark_etf"]) or (ratio < 0.5)
    failed_keys = [k for k, v in checks.items() if not v]
    score_pct = int(ratio * 100)
    status_note = "⛔ 触发数据残缺熔断，今日强制观望禁止新开仓" if degraded else "✅ 数据可信"
    return {
        "ok": not degraded,
        "score_pct": score_pct,
        "failed_sources": failed_keys,
        "summary": f"数据源健康度 {score_pct}%（缺失: {failed_keys or '无'}） -> {status_note}",
    }
