"""全球实时财经热点采集与清洗模块。

同时结合国内快讯接口（财联社/东方财富）与国际公开财经 RSS，
确保在 GitHub Actions 海外节点也能稳定拿到全球实时热点。
"""

from __future__ import annotations

import logging
import re
from typing import Any

import akshare as ak
import feedparser
import requests

logger = logging.getLogger(__name__)

# 国际财经公开 RSS 兜底源
RSS_FEEDS: list[tuple[str, str]] = [
    ("CNBC Top News", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
    ("Yahoo Finance", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC,%5EIXIC&region=US&lang=en-US"),
]


def _clean_text(text: str) -> str:
    """清理 HTML 标签与多余空白。"""
    no_html = re.sub(r"<[^>]+>", " ", str(text or ""))
    return re.sub(r"\s+", " ", no_html).strip()


def _fetch_cls_news(limit: int = 25) -> list[dict[str, str]]:
    """抓取财联社全球财经电报。"""
    items: list[dict[str, str]] = []
    try:
        cls_fn = getattr(ak, "stock_news_global_cls", None) or getattr(ak, "stock_info_global_cls")
        df = cls_fn(symbol="全部")
        if df is None or df.empty:
            return items
        for _, row in df.head(limit).iterrows():
            title = _clean_text(row.get("标题", ""))
            content = _clean_text(row.get("内容", ""))
            pub_time = _clean_text(row.get("发布时间", "") or row.get("发布日期", ""))
            body = content if content else title
            if not body:
                continue
            items.append(
                {
                    "source": "财联社电报",
                    "time": pub_time,
                    "title": title or body[:40],
                    "summary": body[:160],
                }
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("抓取财联社全球电报失败: %s", exc)
    return items


def _fetch_em_news(limit: int = 20) -> list[dict[str, str]]:
    """抓取东方财富全球财经快讯。"""
    items: list[dict[str, str]] = []
    try:
        em_fn = getattr(ak, "stock_news_global_em", None) or getattr(ak, "stock_info_global_em")
        df = em_fn()
        if df is None or df.empty:
            return items
        for _, row in df.head(limit).iterrows():
            title = _clean_text(row.get("标题", ""))
            summary = _clean_text(row.get("摘要", ""))
            pub_time = _clean_text(row.get("发布时间", ""))
            text = title or summary
            if not text:
                continue
            items.append(
                {
                    "source": "东方财富快讯",
                    "time": pub_time,
                    "title": title or summary[:40],
                    "summary": (summary or title)[:160],
                }
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("抓取东方财富全球快讯失败: %s", exc)
    return items


def _fetch_rss_news(limit_per_feed: int = 8) -> list[dict[str, str]]:
    """通过公开 RSS 抓取海外市场实时热点。"""
    items: list[dict[str, str]] = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FundDailyAdvisor/1.0)"}
    for source_name, url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
            for entry in parsed.entries[:limit_per_feed]:
                title = _clean_text(getattr(entry, "title", ""))
                summary = _clean_text(getattr(entry, "summary", ""))
                published = _clean_text(getattr(entry, "published", ""))
                if not title:
                    continue
                items.append(
                    {
                        "source": source_name,
                        "time": published,
                        "title": title,
                        "summary": summary[:140] if summary else title,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("抓取 RSS [%s] 失败: %s", source_name, exc)
    return items


def collect_global_news(max_chars: int = 3500) -> dict[str, Any]:
    """汇总全球财经热点并去重裁剪为适合大模型消费的文本。"""
    raw_items: list[dict[str, str]] = []
    raw_items.extend(_fetch_cls_news(limit=25))
    raw_items.extend(_fetch_em_news(limit=20))
    raw_items.extend(_fetch_rss_news(limit_per_feed=8))

    seen_titles: set[str] = set()
    deduped: list[dict[str, str]] = []
    for item in raw_items:
        key = item["title"][:32].lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)
        deduped.append(item)

    lines: list[str] = []
    current_len = 0
    for idx, item in enumerate(deduped, start=1):
        time_part = f"[{item['time']}] " if item["time"] else ""
        if item["summary"] and item["summary"] != item["title"]:
            line = f"{idx}. ({item['source']}) {time_part}{item['title']} —— {item['summary']}"
        else:
            line = f"{idx}. ({item['source']}) {time_part}{item['title']}"

        if current_len + len(line) + 1 > max_chars:
            break
        lines.append(line)
        current_len += len(line) + 1

    if not lines:
        lines.append("今日全球快讯暂未获取到有效数据，请结合市场资金流向谨慎研判。")

    return {
        "count": len(lines),
        "items": deduped[: len(lines)],
        "summary_text": "\n".join(lines),
    }
