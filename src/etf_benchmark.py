"""全市场标杆 ETF 资金净流入风向标与场外基金赛道映射模块。

核心思路：
1. 场外公募基金不披露每日申赎份额，但全市场核心宽基/行业/跨境/商品 ETF
   每日通过交易所披露精确份额变动；
2. 结合份额净增减与最新收盘价，即可精准算出“聪明钱”1日/3日/5日净流入额；
3. 将支付宝场外持仓自动映射到对应的赛道标杆 ETF，即可直接穿透判断资金面。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable

import akshare as ak
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkETFSpec:
    """标杆 ETF 元数据定义。"""

    code: str
    sina_symbol: str
    name: str
    category: str  # "宽基" 或 "行业/跨境/商品"
    keywords: tuple[str, ...]


# 全市场高流动性上交所标杆 ETF 池（均支持 fund_etf_scale_sse 与 fund_etf_hist_sina）
BENCHMARK_ETFS: tuple[BenchmarkETFSpec, ...] = (
    # 宽基风向标
    BenchmarkETFSpec("510300", "sh510300", "沪深300ETF", "宽基", ("沪深300", "300", "蓝筹", "大盘")),
    BenchmarkETFSpec("512050", "sh512050", "中证A500ETF", "宽基", ("A500", "中证A500")),
    BenchmarkETFSpec("588000", "sh588000", "科创50ETF", "宽基", ("科创50", "科创板", "科创")),
    BenchmarkETFSpec("510500", "sh510500", "中证500ETF", "宽基", ("中证500", "500指数")),
    BenchmarkETFSpec("513130", "sh513130", "恒生科技ETF", "宽基", ("恒生科技", "港股科技", "恒生互联网")),
    # 核心行业 / 跨境 / 商品风向标（注意顺序：长词/具体词优先于泛词）
    BenchmarkETFSpec("512480", "sh512480", "半导体ETF", "行业/跨境/商品", ("半导体", "芯片", "集成电路")),
    BenchmarkETFSpec("515880", "sh515880", "通信ETF", "行业/跨境/商品", ("通信", "光模块", "5G", "算力")),
    BenchmarkETFSpec("515070", "sh515070", "AI人工智能ETF", "行业/跨境/商品", ("人工智能", "AI", "机器人", "软件", "计算机", "云计算")),
    BenchmarkETFSpec("512890", "sh512890", "红利低波ETF", "行业/跨境/商品", ("红利低波",)),
    BenchmarkETFSpec("510880", "sh510880", "红利ETF", "行业/跨境/商品", ("红利", "高股息")),
    BenchmarkETFSpec("512010", "sh512010", "医药ETF", "行业/跨境/商品", ("医药", "医疗", "创新药", "生物")),
    BenchmarkETFSpec("512690", "sh512690", "酒ETF", "行业/跨境/商品", ("白酒", "中证酒", "酒", "食品饮料", "消费")),
    BenchmarkETFSpec("512400", "sh512400", "有色金属ETF", "行业/跨境/商品", ("有色", "稀土", "铜价", "铝价", "碳酸锂", "锂矿", "金属板块")),
    BenchmarkETFSpec("518880", "sh518880", "黄金ETF", "行业/跨境/商品", ("黄金", "金价")),
    BenchmarkETFSpec("513100", "sh513100", "纳指ETF", "行业/跨境/商品", ("纳指", "纳斯达克")),
    BenchmarkETFSpec("513500", "sh513500", "标普500ETF", "行业/跨境/商品", ("标普",)),
    BenchmarkETFSpec("512880", "sh512880", "证券ETF", "行业/跨境/商品", ("证券", "券商", "非银")),
    BenchmarkETFSpec("516160", "sh516160", "新能源ETF", "行业/跨境/商品", ("新能源", "光伏", "锂电", "储能", "电池")),
    BenchmarkETFSpec("512660", "sh512660", "军工ETF", "行业/跨境/商品", ("军工", "国防", "航天")),
)

BENCHMARK_ETF_MAP: dict[str, BenchmarkETFSpec] = {spec.code: spec for spec in BENCHMARK_ETFS}


@dataclass
class BenchmarkETFMetric:
    """单只标杆 ETF 的净流入与量价风向标指标。"""

    code: str
    name: str
    category: str
    share_date: str
    latest_close: float
    pct_1d: float | None
    pct_3d: float | None
    pct_5d: float | None
    pct_20d: float | None
    net_inflow_1d_yi: float
    net_inflow_3d_yi: float
    net_inflow_5d_yi: float
    consecutive_inflow_days: int
    volume_ratio: float | None
    signal_tag: str
    chase_risk_level: str = "HEALTHY"  # OVERBOUGHT / ELEVATED / HEALTHY
    expectation_gap_tag: str = "✅位置健康(具预期差)"

    def brief_str(self) -> str:
        """生成简洁可读的一行资金面与预期差描述（含 5 日量比）。"""
        p1 = f"{self.pct_1d:+.2f}%" if self.pct_1d is not None else "N/A"
        p5 = f"{self.pct_5d:+.2f}%" if self.pct_5d is not None else "N/A"
        p20 = f"{self.pct_20d:+.2f}%" if self.pct_20d is not None else "N/A"
        vr = f", 量比{self.volume_ratio:.2f}x" if self.volume_ratio is not None else ""
        return (
            f"{self.name}({self.code}): 近1日{self.net_inflow_1d_yi:+.2f}亿 / "
            f"近3日{self.net_inflow_3d_yi:+.2f}亿 / 近5日{self.net_inflow_5d_yi:+.2f}亿, "
            f"涨跌(1日{p1}/5日{p5}/20日{p20}{vr}), 连续流入{self.consecutive_inflow_days}天 "
            f"[{self.signal_tag} | {self.expectation_gap_tag}]"
        )


ScaleProvider = Callable[[str], pd.DataFrame]
HistProvider = Callable[[str], pd.DataFrame]


def map_fund_to_benchmark_etf(
    fund_name: str,
    explicit_etf_code: str | None = None,
) -> tuple[str, str]:
    """将支付宝场外基金映射至对应的全市场标杆 ETF。

    优先级:
    1. holdings.csv 中用户显式指定的 track_etf；
    2. 根据基金名称关键词智能匹配赛道 ETF（匹配顺序兼顾长词优先）；
    3. 未匹配到特定行业时，默认归入宽基风向标 510300 (沪深300ETF)。
    """
    if explicit_etf_code:
        clean_code = str(explicit_etf_code).strip().zfill(6)
        if clean_code in BENCHMARK_ETF_MAP:
            spec = BENCHMARK_ETF_MAP[clean_code]
            return spec.code, spec.name
        if clean_code and clean_code != "000000":
            return clean_code, f"自定义标杆ETF({clean_code})"

    upper_name = (fund_name or "").upper()
    # 先匹配特定行业/跨境/主题（除 510300 外），最后再兜底宽基
    ordered_specs = sorted(
        BENCHMARK_ETFS,
        key=lambda s: (s.code == "510300", -max(len(k) for k in s.keywords)),
    )
    for spec in ordered_specs:
        for kw in spec.keywords:
            if kw.upper() in upper_name:
                return spec.code, spec.name

    default_spec = BENCHMARK_ETF_MAP["510300"]
    return default_spec.code, default_spec.name


def _default_scale_provider(date_yyyymmdd: str) -> pd.DataFrame:
    """调用上交所 ETF 份额接口。"""
    return ak.fund_etf_scale_sse(date=date_yyyymmdd)


def _default_hist_provider(sina_symbol: str) -> pd.DataFrame:
    """调用新浪财经 ETF 日线行情接口。"""
    return ak.fund_etf_hist_sina(symbol=sina_symbol)


def _collect_recent_sse_scales(
    ref_date: date,
    target_days: int = 6,
    max_lookback_days: int = 18,
    scale_provider: ScaleProvider | None = None,
) -> list[tuple[str, dict[str, float]]]:
    """回溯抓取最近 target_days 个有效交易日的上交所 ETF 份额映射。"""
    provider = scale_provider or _default_scale_provider
    records: list[tuple[str, dict[str, float]]] = []
    target_codes = set(BENCHMARK_ETF_MAP.keys())

    for offset in range(max_lookback_days):
        if len(records) >= target_days:
            break
        cur_date = ref_date - timedelta(days=offset)
        if cur_date.weekday() >= 5:
            continue
        date_str = cur_date.strftime("%Y%m%d")
        try:
            df = provider(date_str)
            if df is None or df.empty or "基金代码" not in df.columns or "基金份额" not in df.columns:
                continue
            sub = df[df["基金代码"].astype(str).str.zfill(6).isin(target_codes)]
            if sub.empty:
                continue
            share_map = {
                str(r["基金代码"]).zfill(6): float(r["基金份额"])
                for _, r in sub.iterrows()
                if pd.notna(r["基金份额"])
            }
            if share_map:
                records.append((cur_date.strftime("%Y-%m-%d"), share_map))
        except Exception:  # noqa: BLE001
            # 未披露日期（如当天盘中或节假日）会正常报错，直接跳过
            continue

    # 按日期从旧到新排序
    records.sort(key=lambda item: item[0])
    return records


def _classify_signal(
    net_1d: float,
    net_5d: float,
    consecutive_days: int,
    pct_1d: float | None,
) -> str:
    """根据连续净流入天数与涨跌幅打标资金行为形态。"""
    if consecutive_days >= 3 and net_5d > 0:
        return "聪明钱连续建仓"
    if pct_1d is not None and pct_1d >= 2.5 and net_1d < 0:
        return "情绪脉冲/逢高兑现"
    if net_5d < -0.5 and consecutive_days == 0:
        return "资金持续撤离"
    if net_1d > 0.2:
        return "温和吸筹"
    return "震荡换手"


def _assess_chase_risk(
    pct_1d: float | None,
    pct_5d: float | None,
    pct_20d: float | None,
) -> tuple[str, str]:
    """涨跌幅前置核查（与 Master Prompt 同口径）：缺失数据返回 UNKNOWN，严禁白送满分。"""
    if pct_1d is None and pct_5d is None and pct_20d is None:
        return "UNKNOWN", "❓行情缺失(禁止开仓)"
    if (
        (pct_1d is not None and pct_1d >= 3.0)
        or (pct_5d is not None and pct_5d >= 8.0)
        or (pct_20d is not None and pct_20d >= 18.0)
    ):
        return "OVERBOUGHT", "⛔高位透支(禁追高)"
    if (
        (pct_1d is not None and pct_1d >= 1.8)
        or (pct_5d is not None and pct_5d >= 5.0)
        or (pct_20d is not None and pct_20d >= 12.0)
    ):
        return "ELEVATED", "⚠️涨幅偏高(仅回踩低吸)"
    return "HEALTHY", "✅位置健康(具预期差)"


# 利空/风险关键词库：命中任意项直接取消热点加分并触发利空拦截，防止把暴雷当催化
NEGATIVE_NEWS_KEYWORDS: tuple[str, ...] = (
    "制裁", "出口管制", "实体清单", "加征关税", "反倾销", "立案调查", "处罚", "约谈",
    "暴雷", "大幅预亏", "业绩下滑", "减持", "清仓式减持", "停牌", "退市", "违约",
    "监管打压", "暂停IPO", "利空", "大跌", "崩盘", "下调评级", "砍单", "不及预期",
)


FALSE_POSITIVE_NEGATION_PATTERNS: tuple[str, ...] = (
    "解除制裁", "取消加征关税", "未减持", "放弃减持", "辟谣", "未发现", "非重大利空",
)


def _classify_news_polarity(text: str, hit_keywords: list[str] | None = None) -> str:
    """结合否定豁免与子句隔离过滤，减少并列快讯连坐误杀与澄清利好误判。"""
    cleaned = str(text or "")
    for ok_phrase in FALSE_POSITIVE_NEGATION_PATTERNS:
        cleaned = cleaned.replace(ok_phrase, "")

    clauses = [c.strip() for c in re.split(r"[。；;!！\n]+", cleaned) if c.strip()]
    target_clauses = (
        [c for c in clauses if any(_keyword_in_text(kw, c) for kw in hit_keywords)]
        if hit_keywords
        else clauses
    ) or clauses

    for clause in target_clauses:
        if any(neg in clause for neg in NEGATIVE_NEWS_KEYWORDS):
            return "NEGATIVE"
    return "POSITIVE_OR_NEUTRAL"


# 主流财经媒体新闻关键词补充表（用于开仓交集门禁）
NEWS_SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    "510300": ("沪深300", "A50", "蓝筹", "大盘", "权重股"),
    "512050": ("A500", "中证A500"),
    "588000": ("科创50", "科创板", "硬科技", "国产替代"),
    "510500": ("中证500", "中盘", "中小盘"),
    "513130": ("恒生科技", "港股", "恒生", "互联网"),
    "512480": ("半导体", "芯片", "集成电路", "晶圆", "存储", "内存", "光刻"),
    "515880": ("通信", "光模块", "5G", "算力", "CPO"),
    "515070": ("人工智能", "AI", "大模型", "机器人", "智造", "软件"),
    "512890": ("红利低波", "红利", "高股息", "分红", "银行"),
    "510880": ("红利", "高股息", "分红", "央企", "银行"),
    "512010": ("医药", "医疗", "创新药", "生物", "医保"),
    "512690": ("白酒", "消费", "免税", "零售", "食品饮料"),
    "512400": ("有色", "稀土", "铜", "铝", "沪锡", "伦锡", "金属", "锂矿"),
    "518880": ("黄金", "金价", "现货黄金", "贵金属", "白银"),
    "513100": ("纳指", "纳斯达克", "英伟达", "Nvidia", "Nasdaq", "科技股"),
    "513500": ("标普", "S&P", "美股", "美联储", "ADP", "非农", "降息"),
    "512880": ("证券", "券商", "并购", "资本市场"),
    "516160": ("新能源", "光伏", "锂电", "储能", "电池", "电动车"),
    "512660": ("军工", "国防", "航天", "航空"),
}


def _keyword_in_text(keyword: str, text: str) -> bool:
    """判断关键词是否命中文本，纯 ASCII 短词使用词边界避免误匹配。"""
    if keyword.isascii():
        return bool(re.search(rf"\b{re.escape(keyword)}\b", text, flags=re.IGNORECASE))
    return keyword in text


def _score_etf_candidate(
    metric: BenchmarkETFMetric,
    positive_news_count: int,
    negative_news_count: int = 0,
) -> tuple[int, dict[str, int]]:
    """计算 100 分制量化开仓得分：资金流(40) + 正向热点催化(30) + 位置安全度(30)。"""
    # 1. 资金流持续性与强度（满分 40）
    if metric.consecutive_inflow_days >= 3:
        flow_days_score = 25
    elif metric.consecutive_inflow_days == 2:
        flow_days_score = 12
    elif metric.consecutive_inflow_days == 1:
        flow_days_score = 5
    else:
        flow_days_score = 0

    if metric.net_inflow_3d_yi > 0 and metric.net_inflow_5d_yi >= 5.0:
        flow_amt_score = 15
    elif metric.net_inflow_3d_yi > 0 and metric.net_inflow_5d_yi >= 1.0:
        flow_amt_score = 10
    elif metric.net_inflow_3d_yi > 0 and metric.net_inflow_5d_yi > 0:
        flow_amt_score = 6
    else:
        flow_amt_score = 0
    flow_score = flow_days_score + flow_amt_score

    # 2. 正向财经热点催化（满分 30；同板块存在明确利空快讯时清零）
    if negative_news_count > 0:
        news_score = 0
    elif positive_news_count >= 2:
        news_score = 30
    elif positive_news_count == 1:
        news_score = 20
    else:
        news_score = 0

    # 3. 预期差与位置安全度（满分 30；行情缺失 UNKNOWN 得 0 分，严禁白送满分）
    if metric.chase_risk_level == "HEALTHY":
        position_score = 30
    elif metric.chase_risk_level == "ELEVATED":
        position_score = 15
    else:
        position_score = 0

    total = max(0, flow_score + news_score + position_score - (15 if negative_news_count > 0 else 0))
    return total, {
        "flow": flow_score,
        "news": news_score,
        "position": position_score,
        "neg_hits": negative_news_count,
    }


def evaluate_entry_signals(
    benchmark_etf_data: dict[str, Any] | None,
    news_data: dict[str, Any] | None,
    min_consecutive_days: int = 3,
    min_entry_score: int = 80,
    data_health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """80分硬门槛 + 允许空仓门禁：需满足连续>=3日流入 ∩ 正向热点 ∩ 位置健康 ∩ 数据健康 ∩ >=80分。"""
    by_code: dict[str, BenchmarkETFMetric] = (benchmark_etf_data or {}).get("by_code", {})
    raw_items: list[dict[str, str]] = (news_data or {}).get("items") or []
    if not raw_items and (news_data or {}).get("summary_text"):
        raw_items = [
            {"source": "快讯", "title": line, "summary": ""}
            for line in str((news_data or {})["summary_text"]).splitlines()
            if line.strip()
        ]

    data_broken = bool(data_health is not None and not data_health.get("ok", True))
    flow_qualified: list[BenchmarkETFMetric] = []
    overbought_blocked: list[dict[str, Any]] = []
    negative_blocked: list[dict[str, Any]] = []
    score_blocked: list[dict[str, Any]] = []
    signals: list[dict[str, Any]] = []
    all_scores: list[tuple[int, str, str]] = []

    for code, metric in by_code.items():
        spec = BENCHMARK_ETF_MAP.get(code)
        kw_pool = tuple(dict.fromkeys(NEWS_SYNONYM_MAP.get(code, ()) + (spec.keywords if spec else ())))
        positive_news: list[str] = []
        negative_news: list[str] = []
        matched_kws: list[str] = []

        for item in raw_items:
            blob = f"{item.get('title', '')} {item.get('summary', '')}"
            hits = [kw for kw in kw_pool if _keyword_in_text(kw, blob)]
            if hits:
                matched_kws.extend(hits)
                title_txt = item.get("title") or blob[:60]
                src_txt = item.get("source", "")
                formatted = f"({src_txt}) {title_txt}" if src_txt else title_txt
                if _classify_news_polarity(blob, hit_keywords=hits) == "NEGATIVE":
                    negative_news.append(formatted)
                else:
                    positive_news.append(formatted)

        score, breakdown = _score_etf_candidate(
            metric,
            positive_news_count=len(positive_news),
            negative_news_count=len(negative_news),
        )
        all_scores.append((score, metric.name, metric.code))

        if metric.consecutive_inflow_days < min_consecutive_days or metric.net_inflow_3d_yi <= 0:
            continue
        flow_qualified.append(metric)

        if positive_news or negative_news:
            payload = {
                "code": metric.code,
                "name": metric.name,
                "score": score,
                "score_breakdown": breakdown,
                "consecutive_days": metric.consecutive_inflow_days,
                "net_inflow_3d_yi": metric.net_inflow_3d_yi,
                "net_inflow_5d_yi": metric.net_inflow_5d_yi,
                "pct_1d": metric.pct_1d,
                "pct_5d": metric.pct_5d,
                "pct_20d": metric.pct_20d,
                "chase_risk_level": metric.chase_risk_level,
                "expectation_gap_tag": metric.expectation_gap_tag,
                "matched_keywords": list(dict.fromkeys(matched_kws))[:5],
                "matched_news": (positive_news or negative_news)[:2],
                "negative_news": negative_news[:2],
            }
            if data_broken:
                continue
            if negative_news:
                negative_blocked.append(payload)
            elif metric.chase_risk_level in {"OVERBOUGHT", "UNKNOWN"}:
                overbought_blocked.append(payload)
            elif score < min_entry_score:
                score_blocked.append(payload)
            else:
                signals.append(payload)

    signals.sort(key=lambda s: s["score"], reverse=True)
    all_scores.sort(reverse=True)
    top_score = all_scores[0][0] if all_scores else 0
    top_desc = f"{all_scores[0][1]}({all_scores[0][2]}): {top_score}分" if all_scores else "无数据"

    triggered = (len(signals) > 0) and (not data_broken)
    if data_broken:
        decision = "观望（数据残缺熔断）"
    elif triggered:
        decision = "触发新买入信号"
    else:
        decision = "观望（允许空仓）"

    lines = [
        (
            f"开仓阈值与预期差前置核查（硬门槛 >= {min_entry_score}分 ∩ 连续≥{min_consecutive_days}日净流入 "
            f"∩ 正向热点 ∩ 未透支 ∩ 数据健康）：**{decision}** | 今日全市场最高分：{top_desc}"
        ),
    ]
    if data_health and data_health.get("summary"):
        lines.append(f"- {data_health['summary']}")

    if triggered:
        lines.append(f"【通过 {min_entry_score} 分硬门槛与多维核查的标的】")
        for sig in signals:
            news_preview = "；".join(sig["matched_news"])
            p1 = f"{sig['pct_1d']:+.2f}%" if sig["pct_1d"] is not None else "N/A"
            p5 = f"{sig['pct_5d']:+.2f}%" if sig["pct_5d"] is not None else "N/A"
            bd = sig["score_breakdown"]
            lines.append(
                f"- {sig['name']}({sig['code']}) **[{sig['score']}分: 资金{bd['flow']}+热点{bd['news']}+位置{bd['position']}]** "
                f"[{sig['expectation_gap_tag']}]: 连续流入 {sig['consecutive_days']} 天"
                f"（近3日 {sig['net_inflow_3d_yi']:+.2f}亿 / 近5日 {sig['net_inflow_5d_yi']:+.2f}亿, 涨跌1日{p1}/5日{p5}），"
                f"命中关键词 {sig['matched_keywords']}，快讯：{news_preview}"
            )
    else:
        if negative_blocked:
            neg_desc = "；".join(
                f"{b['name']}({b['code']}, 命中利空: {'; '.join(b['negative_news'])})"
                for b in negative_blocked
            )
            lines.append(f"- ⛔ **利空极性排雷拦截**（快讯含监管/暴雷/减持等负面词汇，禁止计为正向催化）：{neg_desc}。")
        if overbought_blocked:
            blocked_desc = "；".join(
                f"{b['name']}({b['code']}, {b['score']}分, 1日{b['pct_1d']}%/5日{b['pct_5d']}% -> {b['expectation_gap_tag']})"
                for b in overbought_blocked
            )
            lines.append(f"- ⛔ **涨跌幅前置核查拦截（含行情缺失）**（防高位接盘或盲买）：{blocked_desc}。")
        if score_blocked:
            sb_desc = "；".join(
                f"{b['name']}({b['code']}, {b['score']}分 < {min_entry_score}分硬门槛)"
                for b in score_blocked
            )
            lines.append(f"- ⛔ **80分硬门槛拦截**（未达稳健开仓分值，防过度交易）：{sb_desc}。")
        if not data_broken and not negative_blocked and not overbought_blocked and not score_blocked:
            if flow_qualified:
                names = "、".join(f"{m.name}({m.code}, 连入{m.consecutive_inflow_days}天)" for m in flow_qualified)
                lines.append(f"- 仅资金流达标但未命中今日正向主流热点：{names}。")
            else:
                lines.append(f"- 今日全市场标杆 ETF 均未达到“连续≥{min_consecutive_days}日资金净流入”阈值。")
        lines.append(f"- 门禁结论：**当前无 ≥{min_entry_score} 分高胜率标的，第 3 部分必须输出「观望（允许空仓）」，严禁勉强建仓。**")

    return {
        "triggered": triggered,
        "decision": decision,
        "min_consecutive_days": min_consecutive_days,
        "min_entry_score": min_entry_score,
        "top_score": top_score,
        "flow_qualified_codes": [m.code for m in flow_qualified],
        "negative_blocked": negative_blocked,
        "overbought_blocked": overbought_blocked,
        "score_blocked": score_blocked,
        "data_health": data_health,
        "signals": signals,
        "summary_text": "\n".join(lines),
    }


def collect_benchmark_etf_flows(
    ref_date: date | None = None,
    scale_provider: ScaleProvider | None = None,
    hist_provider: HistProvider | None = None,
) -> dict[str, Any]:
    """采集全市场标杆宽基与行业 ETF 资金净流入风向标。"""
    today = ref_date or date.today()
    scale_history = _collect_recent_sse_scales(today, scale_provider=scale_provider)

    if len(scale_history) < 2:
        return {
            "ok": False,
            "share_date": "",
            "by_code": {},
            "metrics": [],
            "summary_text": "全市场标杆 ETF 份额数据暂未采集到足够交易日（需至少 2 个交易日对比）。",
            "error": "有效交易日份额记录不足 2 天",
        }

    latest_share_date = scale_history[-1][0]
    get_hist = hist_provider or _default_hist_provider
    metrics: list[BenchmarkETFMetric] = []
    by_code: dict[str, BenchmarkETFMetric] = {}

    for spec in BENCHMARK_ETFS:
        shares_series = [day_map.get(spec.code) for _, day_map in scale_history]
        valid_shares = [s for s in shares_series if s is not None]
        if len(valid_shares) < 2:
            continue

        latest_close = 1.0
        pct_1d: float | None = None
        pct_3d: float | None = None
        pct_5d: float | None = None
        pct_20d: float | None = None
        volume_ratio: float | None = None

        try:
            hdf = get_hist(spec.sina_symbol)
            if hdf is not None and not hdf.empty and "close" in hdf.columns:
                closes = pd.to_numeric(hdf["close"], errors="coerce").dropna().tolist()
                if closes:
                    latest_close = float(closes[-1])
                if len(closes) >= 2 and closes[-2] > 0:
                    pct_1d = round((closes[-1] / closes[-2] - 1.0) * 100.0, 2)
                if len(closes) >= 4 and closes[-4] > 0:
                    pct_3d = round((closes[-1] / closes[-4] - 1.0) * 100.0, 2)
                if len(closes) >= 6 and closes[-6] > 0:
                    pct_5d = round((closes[-1] / closes[-6] - 1.0) * 100.0, 2)
                if len(closes) >= 21 and closes[-21] > 0:
                    pct_20d = round((closes[-1] / closes[-21] - 1.0) * 100.0, 2)

                if "amount" in hdf.columns:
                    amts = pd.to_numeric(hdf["amount"], errors="coerce").dropna().tolist()
                    if len(amts) >= 6 and sum(amts[-6:-1]) > 0:
                        avg_5d = sum(amts[-6:-1]) / 5.0
                        volume_ratio = round(amts[-1] / avg_5d, 2)
        except Exception as exc:  # noqa: BLE001
            logger.debug("获取标杆 ETF %s 行情失败: %s", spec.code, exc)

        s_latest = valid_shares[-1]
        s_prev1 = valid_shares[-2]
        s_prev3 = valid_shares[-4] if len(valid_shares) >= 4 else valid_shares[0]
        s_prev5 = valid_shares[0]

        net_1d = round((s_latest - s_prev1) * latest_close / 1e8, 2)
        net_3d = round((s_latest - s_prev3) * latest_close / 1e8, 2)
        net_5d = round((s_latest - s_prev5) * latest_close / 1e8, 2)

        # 从最新一日回溯计算连续净流入天数
        consecutive_days = 0
        for idx in range(len(valid_shares) - 1, 0, -1):
            if valid_shares[idx] > valid_shares[idx - 1]:
                consecutive_days += 1
            else:
                break

        signal_tag = _classify_signal(net_1d, net_5d, consecutive_days, pct_1d)
        chase_risk_level, expectation_gap_tag = _assess_chase_risk(pct_1d, pct_5d, pct_20d)
        metric = BenchmarkETFMetric(
            code=spec.code,
            name=spec.name,
            category=spec.category,
            share_date=latest_share_date,
            latest_close=round(latest_close, 4),
            pct_1d=pct_1d,
            pct_3d=pct_3d,
            pct_5d=pct_5d,
            pct_20d=pct_20d,
            net_inflow_1d_yi=net_1d,
            net_inflow_3d_yi=net_3d,
            net_inflow_5d_yi=net_5d,
            consecutive_inflow_days=consecutive_days,
            volume_ratio=volume_ratio,
            signal_tag=signal_tag,
            chase_risk_level=chase_risk_level,
            expectation_gap_tag=expectation_gap_tag,
        )
        metrics.append(metric)
        by_code[spec.code] = metric

    lines: list[str] = [f"### 0. 全市场标杆 ETF 资金净流入风向标（官方份额基准日: {latest_share_date}）"]
    broad_list = sorted(
        [m for m in metrics if m.category == "宽基"],
        key=lambda x: x.net_inflow_5d_yi,
        reverse=True,
    )
    sector_list = sorted(
        [m for m in metrics if m.category != "宽基"],
        key=lambda x: x.net_inflow_5d_yi,
        reverse=True,
    )

    if broad_list:
        lines.append("【核心宽基 ETF 资金流（按近5日净流入排序）】")
        for m in broad_list:
            lines.append(f"- {m.brief_str()}")

    if sector_list:
        lines.append("【核心行业/跨境/商品 ETF 资金流（聪明钱风向标 Top & Bottom）】")
        for m in sector_list:
            lines.append(f"- {m.brief_str()}")

    return {
        "ok": True,
        "share_date": latest_share_date,
        "by_code": by_code,
        "metrics": metrics,
        "summary_text": "\n".join(lines),
        "error": None,
    }
