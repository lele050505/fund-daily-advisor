"""Gemini API 重试与备选模型降级单元测试。"""

from __future__ import annotations

from types import SimpleNamespace

from src import gemini_advisor
from src.portfolio import PortfolioReport


def _empty_portfolio() -> PortfolioReport:
    """构造空仓组合对象供测试使用。"""
    return PortfolioReport(
        as_of_date="2026-12-02",
        total_cost=0.0,
        total_market_value=0.0,
        total_pnl=0.0,
        total_pnl_pct=0.0,
        total_pending_amount=0.0,
        positions=[],
        summary_text="当前空仓观望。",
    )


def test_generate_daily_advice_retries_on_503(monkeypatch):
    """主模型首次返回 503 高负载时应等待后重试，第二次成功且不显示降级提示。"""
    calls: list[str] = []
    sleep_calls: list[int | float] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append(model)
            if len(calls) == 1:
                raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
            return SimpleNamespace(text="### 1. 今日市场定调\n主模型重试成功报告。")

    monkeypatch.setattr(gemini_advisor.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini_advisor.time, "sleep", lambda sec: sleep_calls.append(sec))

    result = gemini_advisor.generate_daily_advice(
        api_key="AIza-test-key",
        model="gemini-4-hydrogen",
        as_of_date="2026-12-02",
        market_data={"summary_text": "市场摘要"},
        news_data={"summary_text": "新闻摘要"},
        portfolio_report=_empty_portfolio(),
        run_mode="post_close",
    )

    assert calls == ["gemini-4-hydrogen", "gemini-4-hydrogen"]
    assert sleep_calls == [5]
    assert "主模型重试成功报告" in result
    assert "自动切换至" not in result
    assert "当前为纯数据兜底报告" not in result


def test_generate_daily_advice_falls_back_to_backup_model(monkeypatch):
    """主模型连续 503 失败时应平滑切换至备选模型并附带切换说明。"""
    calls: list[str] = []
    sleep_calls: list[int | float] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return SimpleNamespace(text="### 1. 今日市场定调\n备选模型生成成功。")

    monkeypatch.setattr(gemini_advisor.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini_advisor.time, "sleep", lambda sec: sleep_calls.append(sec))

    result = gemini_advisor.generate_daily_advice(
        api_key="AIza-test-key",
        model="gemini-4-hydrogen",
        as_of_date="2026-12-02",
        market_data={"summary_text": "市场摘要"},
        news_data={"summary_text": "新闻摘要"},
        portfolio_report=_empty_portfolio(),
        run_mode="post_close",
    )

    assert calls == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"]
    assert sleep_calls == [5]
    assert "主模型 `gemini-4-hydrogen` 临时高负载不可用，本次已自动切换至 `gemini-3.8-flash` 生成" in result
    assert "备选模型生成成功" in result
    assert "当前为纯数据兜底报告" not in result


def test_generate_daily_advice_no_retry_on_invalid_api_key(monkeypatch):
    """遇到 400 API_KEY_INVALID 等非瞬时错误时应立即回退纯数据兜底报告，不做无效重试。"""
    calls: list[str] = []
    sleep_calls: list[int | float] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append(model)
            raise RuntimeError("400 INVALID_ARGUMENT: API_KEY_INVALID")

    monkeypatch.setattr(gemini_advisor.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini_advisor.time, "sleep", lambda sec: sleep_calls.append(sec))

    result = gemini_advisor.generate_daily_advice(
        api_key="bad-key",
        model="gemini-4-hydrogen",
        as_of_date="2026-12-02",
        market_data={"summary_text": "市场摘要"},
        news_data={"summary_text": "新闻摘要"},
        portfolio_report=_empty_portfolio(),
        run_mode="post_close",
    )

    assert calls == ["gemini-4-hydrogen"]
    assert sleep_calls == []
    assert "当前为纯数据兜底报告" in result
    assert "API_KEY_INVALID" in result
