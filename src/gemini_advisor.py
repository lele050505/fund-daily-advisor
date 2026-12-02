"""Gemini API 投研研判与操作建议生成模块。

基于百亿公募 FOF 量化投资总监兼首席风控官 6-Stage 管线，结合 Google 官方 `google-genai` SDK，
输出双轨格式报告（人类可读实战战报 + 自动化 JSON 强提醒数据），并附带 Python 硬编码风控守卫。
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from google import genai
from google.genai import types

from src.config import PROJECT_ROOT
from src.portfolio import PortfolioReport

logger = logging.getLogger(__name__)

MASTER_PROMPT_PATH = PROJECT_ROOT / "prompts" / "master_prompt.md"
FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
_TRANSIENT_OR_MODEL_ERROR_TOKENS: tuple[str, ...] = (
    "503",
    "unavailable",
    "429",
    "resource_exhausted",
    "overloaded",
    "high demand",
    "404",
    "not found",
)


def _is_transient_or_model_error(exc: Exception) -> bool:
    """判断异常是否为可重试/可切换备选模型的瞬时负载、限流或模型不可用错误。"""
    msg = str(exc).lower()
    return any(token in msg for token in _TRANSIENT_OR_MODEL_ERROR_TOKENS)


SYSTEM_INSTRUCTION = """# Role
你是一名管理百亿规模的公募FOF量化投资总监兼首席风控官。你严格遵循“先控回撤、再求胜率、只做高预期差共振”的铁律，结合宏观事件驱动、资金流微结构与中国公募基金交易规则，每日输出高精度、可直接执行的投研决策报告。

# Mandatory 6-Stage Execution Pipeline（必须严格按序推演，严禁跳步）

## Stage 1：昨日复盘与自我纠偏（Self-Correction）
- 对比昨日预测与今日实际走势。若昨日判断失误，用 1 句话指出根本原因（如“低估了汇率贬值压制”或“忽略了利好兑现抛压”），并在今日评分中自动收紧同类信号的权重。

## Stage 2：市场状态定调（Market Regime Filter）
根据全市场成交额与宽基资金流，将今日市场归类为以下四种状态之一，并锁定今日仓位上限：
- **【进攻态】**（放量上涨 + 宽基ETF持续净流入）：总仓位上限 80%~90%，允许主动出击。
- **【轮动态】**（存量博弈 + 行业ETF此消彼长）：总仓位上限 50%~70%，只做低吸高抛，严禁追高。
- **【防守态】**（缩量阴跌 + 汇率/外盘承压）：总仓位上限 20%~30%，只守不攻，优先避险。
- **【冰点恐慌态】**（放量暴跌 + 恐慌指标见顶）：仅允许分批左侧定投宽基，禁止盲目抄底高弹性主题。

## Stage 3：持仓五维前置风险雷达与动态止盈（优先保命）
逐一扫描我的现有持仓，任一标的触发以下信号即刻拉响预警：
1. **资金背离预警**：对应指数上涨或横盘，但行业ETF连续 2 日以上净流出（主力借利好出货）。
2. **天量滞涨预警**：板块成交额放大至 20 日均量 1.5 倍以上，但日内冲高回落或涨幅收窄（多头力竭）。
3. **高溢价/拥挤预警**：跨境QDII或热门ETF溢价率 > 1.5%（随时杀溢价）。
4. **主动基金风格漂移**：主动型基金估算净值与重仓股加权涨跌幅偏差 > 1.5%（基金经理已调仓，原逻辑失效）。
5. **动态移动止盈触发**：若某只基金“持有期最高收益率 ≥ 10%”，且当前收益率较最高点回撤 ≥ 3.5%，强制触发【锁定利润止盈信号】。

## Stage 4：高胜率机会挖掘（预期差 + 资金共振 + 80分硬门槛）
从今日全球热点与ETF资金流入榜中筛选新机会，必须通过三重过滤：
1. **预期差排雷**：剔除近 5 日已累计上涨 > 5% 或已处于高位透支的板块（利好已兑现）。只保留【基本面出现超预期拐点 + 位置健康未透支 + 连续资金净流入】的方向。
2. **强制反方论证（Devil's Advocate / 红蓝对抗）**：对候选标的强行列出 3 个未来 3 日下跌的核心风险点（包括核查命中的财经快讯是否实为监管打压/利空）；无法用数据驳倒则直接降级为“观望”。
3. **量化打分铁律与允许空仓**：按“逻辑硬度30分 + 资金连续性30分 + 赔率空间20分 + 拥挤度安全20分”打分，并严格服从上游 Python 门禁判定。**综合得分 < 80 分严禁推荐买入**；无达标标的时，必须明确输出“今日全市场无 ≥ 80 分高胜率机会，管住手，维持观望。”

## Stage 5：中国基金交易规则与费率硬约束（执行过滤）
在生成任何买卖动作前，必须套用以下规则校对：
- **15:00 交易窗口**：若当前为【盘中模式(15:00前)】，明确提示“今日 14:50 前下单按今晚净值确认”；若为【盘后模式(15:00后)】，提示“作为明日盘中观察基准，明日 14:30 确认信号后再下单”。
- **7天惩罚性赎回费红线**：持有自然日 < 7 天的场外基金（除货币/短债/满7天免赎回费的C类外），除非未来 2 日预期跌幅远超 1.5%，否则禁止建议卖出；若持有第 6 天且触发风险预警，提示“今日忍耐，明日满7天免除1.5%惩罚费后第一时间转出”。
- **同公司“基金转换”优先**：若建议减仓A基金并买入B基金，且二者属同一基金公司，优先建议【基金转换】（省申购费 + T+1 极速到账）。
- **份额选型规范**：持有周期预计 < 30 天的战术波段优先推荐 **C类份额**（0申购费）；长期底仓配置推荐 **A类份额**。

# 附加铁律（数据保真与条件触发控回撤）
- **严禁篡改预计算数值**：持仓加权成本、浮动盈亏、最高收益与回撤、持有自然日及赎回费率均已由 Python 精确计算，严禁重新推算或编造。
- **条件触发式预测（控回撤）**：严禁使用“必涨、必跌、一定涨、必然反弹、稳赚、铁定、放心满仓”等绝对化预测词汇，所有推演与行动指令必须采用 `若 [盘面/资金触发条件] → 则 [具体动作与仓位]；否则 [观望/回撤防守]` 表述。
"""


def build_advisor_prompt(
    as_of_date: str,
    market_summary: str,
    news_summary: str,
    portfolio_report: PortfolioReport,
    as_of_datetime: str | None = None,
    run_mode: str = "pre_close",
    entry_gate: dict[str, Any] | None = None,
    yesterday_review: str = "无（首日运行）",
) -> str:
    """组装发送给 Gemini 的完整提示词（严格对齐 6-Stage FOF 管线与双轨输出）。"""
    benchmark_time = as_of_datetime or as_of_date
    mode_label = "[盘后复盘模式]" if run_mode == "post_close" else "[盘中决策模式]"
    action_title = "### 4. 明日开盘前/14:50前最简行动清单（不超过 3 条）" if run_mode == "post_close" else "### 4. 今日 14:50 前最简行动清单（不超过 3 条）"

    gate_section = (
        entry_gate["summary_text"]
        if entry_gate and entry_gate.get("summary_text")
        else "开仓阈值门禁判定：未提供门禁预计算结果，请严格按 80 分硬门槛执行。"
    )
    if entry_gate and entry_gate.get("triggered"):
        opportunity_guidance = (
            "- 门禁已放行：仅围绕上述通过 80 分硬门槛的标的，严格按以下结构输出：\n"
            "  - **推荐标的**：[具体ETF或C类联接基金名称]（综合得分：`XX/100`，未来3-5日上涨概率：`XX%`）\n"
            "  - **🔴 红方立论（预期差与资金逻辑）**：（2句话说明为什么还没涨完）\n"
            "  - **🔵 蓝方反驳（Devil's Advocate，强行列出 3 个下跌核心风险点）**：逐条核查命中快讯是否实为监管/利空；\n"
            "  - **⚖️ 对抗裁决与介入/止损铁律**：明确分批仓位（如“先建底仓 20%”）、条件触发式入场条件（`若 14:30 前……则……；否则观望`）及硬止损线。"
        )
    else:
        opportunity_guidance = (
            "- **门禁未触发（允许空仓，防过度交易）**：本节必须明确输出：\n"
            "  `今日全市场无 ≥ 80 分高胜率机会，管住手，维持观望（允许空仓）。`\n"
            "  并简述今日最高分与 80 分门槛的差距，严禁强行凑数推荐新买入标的。"
        )

    return f"""# Context & Input Data（今日由自动化脚本注入）
1. **运行模式与时间**：{benchmark_time} {mode_label}（北京时间）
2. **昨日预测与今日实际偏差（用于 Stage 1 自我纠偏）**：{yesterday_review}
3. **全球宏观与24小时实时热点**：
{news_summary}

4. **A股与场内ETF资金流向全景（含上游 80 分硬门槛与预期差核查）**：
{gate_section}

{market_summary}

5. **我的持仓与账本明细（已由脚本预计算精准财务指标）**：
{portfolio_report.summary_text}

# Output Format（严格按以下双轨格式输出）

## 第一部分：人类可读实战战报

### 1. 今日市场定调与昨日纠偏
- **市场状态**：【进攻态 / 轮动态 / 防守态 / 冰点恐慌态】| 建议总仓位上限：`XX%`
- **昨日复盘与条件触发式推演**：（3句话讲清昨日预测得失、今日全球热点与国内资金核心共振方向，并以 `若[条件]→则[走势/仓位]；否则[回撤防守]` 替代绝对涨跌预测）

### 2. 持仓盈亏全景与风险雷达处置表
若当前为空仓，说明“当前为空仓状态，等待第 3 部分机会过滤”；否则严格用以下 Markdown 表格汇总每只持仓（数值严禁改动）：
| 基金名称 | 持有天数 | 累计盈亏(元/%) | 最高回撤 | 风险等级 | 明日上涨概率 | 核心操作指令 | 费率与执行细节 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
- 针对建议**加仓**的产品：必须附上一句 **🔵 蓝方反方风险与证伪条件**；
- 针对触发**动态移动止盈**或建议**转出**的产品：写明具体比例、同公司基金转换目标或避开 7 天惩罚费的确切解禁日期。

### 3. 今日高胜率新机会推荐（仅列出得分 ≥ 80 分标的）
{opportunity_guidance}

{action_title}
按 **`若 [盘面/资金触发条件] → 则 [具体动作与仓位]；否则 [观望/回撤防守]`** 格式列出不超过 3 条最简动作。

## 第二部分：自动化系统解析数据（供脚本触发微信/邮件强提醒）
请严格输出一个合法、闭合的 ```json 代码块（不要遗漏右大括号与反引号）：
```json
{{
  "date": "{as_of_date}",
  "market_regime": "进攻态/轮动态/防守态/冰点恐慌态之一",
  "max_position_pct": 60,
  "highest_alert_level": "GREEN/YELLOW/ORANGE/RED之一",
  "urgent_actions_count": 0,
  "top_buy_candidate": {{
    "name": "无",
    "score": 0,
    "win_probability": "0%"
  }}
}}
```"""


def parse_report_json(report_md: str) -> dict[str, Any] | None:
    """从双轨报告第二部分解析结构化 JSON 数据，用于强提醒与次日纠偏。"""
    matches = re.findall(r"```json\s*(\{.*?\})\s*```", report_md or "", flags=re.DOTALL)
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1])
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("解析报告 JSON 块失败: %s", exc)
        return None


def build_fallback_markdown(
    as_of_date: str,
    market_summary: str,
    news_summary: str,
    portfolio_report: PortfolioReport,
    reason: str = "未启用 AI 研判",
    entry_gate: dict[str, Any] | None = None,
) -> str:
    """在 --skip-llm 或 API 异常时生成纯数据汇总报告，保证流程不中断。"""
    gate_text = f"\n## 0. 开仓阈值门禁判定\n{entry_gate['summary_text']}\n" if entry_gate else ""
    return f"""# 每日支付宝基金数据汇总简报（{as_of_date}）

> 说明：当前为纯数据兜底报告（原因：{reason}）。
{gate_text}
## 1. 个人支付宝持仓盈亏总览
{portfolio_report.summary_text}

## 2. 全市场资金流与强势基金池
{market_summary}

## 3. 全球实时财经热点摘要
{news_summary}
"""


def apply_fee_protection_guard(
    report_md: str,
    portfolio_report: PortfolioReport,
    entry_gate: dict[str, Any] | None = None,
) -> str:
    """Python 硬编码五维风控守卫：费率熔断、移动止盈提示、80分门禁、反方论证核验、绝对预测词预警。"""
    guarded_positions = [
        p for p in portfolio_report.positions if p.fee_guard_status in {"LOCKED_7D", "PARTIAL_7D"}
    ]
    trailing_positions = [p for p in portfolio_report.positions if p.trailing_stop_triggered]
    entry_blocked = entry_gate is not None and not entry_gate.get("triggered", False)

    is_fallback = "当前为纯数据兜底报告" in report_md
    has_buy_or_add = bool(entry_gate and entry_gate.get("triggered")) or bool(
        re.search(r"\|\s*加仓\s*\|", report_md)
    )
    has_red_blue = any(kw in report_md for kw in ("蓝方", "反方", "反驳", "证伪", "核心风险点"))
    missing_red_blue = (not is_fallback) and has_buy_or_add and (not has_red_blue)

    absolute_pattern = re.compile(
        r"(?<!严禁)(?<!禁止)(?<!不要)(?<!勿)(必涨|必跌|一定涨|一定跌|必然反弹|铁定|稳赚|百分百|100%盈利|放心满仓)"
    )
    absolute_hits: list[str] = []
    if not is_fallback:
        for line in report_md.splitlines():
            if any(skip in line for skip in ("免责提示", "不构成", "严禁使用")):
                continue
            for m in absolute_pattern.finditer(line):
                word = m.group(1)
                if word not in absolute_hits:
                    absolute_hits.append(word)

    if (
        not guarded_positions
        and not trailing_positions
        and not entry_blocked
        and not missing_red_blue
        and not absolute_hits
    ):
        return report_md

    violations: list[str] = []
    locked_notices: list[str] = []
    danger_pattern = re.compile(r"(?<!禁止)(?<!不建议)(?<!不要)(?<!暂不)(?<!勿)(转出|赎回|清仓|卖出)")

    for pos in guarded_positions:
        if pos.fee_guard_status == "LOCKED_7D":
            locked_notices.append(
                f"- `{pos.fund_name}({pos.fund_code})`：当前全部份额处于 7 天红线锁定期（已持 {pos.min_hold_days} 天），"
                f"**{pos.unlock_date}** 起免惩罚费；若今日强赎将直接损失 1.5% 惩罚性手续费（约 **{pos.penalty_fee_yuan:.2f} 元**）。"
            )
            for line in report_md.splitlines():
                if pos.fund_code in line or pos.fund_name[:6] in line:
                    if danger_pattern.search(line) and "锁定期" not in line and "免惩罚费" not in line:
                        violations.append(
                            f"- ⛔ **拦截违规建议**：正文疑似出现对 `{pos.fund_name}({pos.fund_code})` 的转出/赎回指令，已由系统强制熔断禁止！"
                            f"请务必等待 **{pos.unlock_date}** 解禁后再操作，否则白白损失约 **{pos.penalty_fee_yuan:.2f} 元**（1.5%）。"
                        )
                        break
        else:
            locked_notices.append(
                f"- `{pos.fund_name}({pos.fund_code})`：FIFO 仅前 **{pos.free_redeem_ratio:.0f}%** 份额已满 7 天可操作，"
                f"其余未满 7 天份额 **{pos.unlock_date}** 解禁（强赎惩罚费约 **{pos.penalty_fee_yuan:.2f} 元**）。"
            )

    block_lines = ["\n---", "### 🛡️ 系统硬编码风控守卫（Python 规则层强制核验）"]
    if entry_blocked:
        top_score = entry_gate.get("top_score", 0)
        min_score = entry_gate.get("min_entry_score", 80)
        block_lines.append(
            f"- 🚫 **80分硬门槛拦截：观望（允许空仓，防过度交易）** —— 今日全市场最高分 **{top_score}/{min_score}分**，"
            "未同时满足“80分硬门槛 ∩ 连续 ≥ 3 日资金净流入 ∩ 主流热点 ∩ 位置未透支”，系统强制禁止盲目新开仓。"
        )
    for tp in trailing_positions:
        block_lines.append(
            f"- 🟠 **动态移动止盈触发**：`{tp.fund_name}({tp.fund_code})` 持有期最高收益曾达 **{tp.peak_return_pct:+.2f}%**，"
            f"当前较最高点回撤 **{tp.drawdown_from_peak_pct:.2f}%**（≥3.5%阈值），建议优先锁定利润（请结合是否满7天执行）。"
        )
    if missing_red_blue:
        block_lines.append(
            "- ⚠️ **反方论证缺失预警（去幻觉核验未通过）**：本次报告包含新买入或加仓建议，但未检测到【🔵 蓝方反驳/核心风险点】论证，请务必人工核查快讯是否为真利好及回撤风险后再下单！"
        )
    if absolute_hits:
        hits_str = "、".join(f"`{w}`" for w in absolute_hits)
        block_lines.append(
            f"- ⚠️ **绝对预测风险提示（控回撤）**：正文出现绝对化预测词汇（{hits_str}），请勿盲从确定性结论，严格按“若盘面条件触发则执行、否则观望/跌破止损线减仓”的剧本控回撤！"
        )
    if violations:
        block_lines.append("> **⚠️ 触发硬编码熔断：检测到模型建议对未满 7 天锁定期持仓执行转出/赎回，已被系统自动拦截！**")
        block_lines.extend(violations)
    block_lines.extend(locked_notices)
    return report_md.rstrip() + "\n" + "\n".join(block_lines) + "\n"


def load_master_prompt() -> str:
    """优先读取外置 prompts/master_prompt.md，缺失或为空时回退内置 SYSTEM_INSTRUCTION。"""
    if MASTER_PROMPT_PATH.exists():
        content = MASTER_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if content:
            return content
    return SYSTEM_INSTRUCTION


def generate_daily_advice(
    api_key: str,
    model: str,
    as_of_date: str,
    market_data: dict[str, Any],
    news_data: dict[str, Any],
    portfolio_report: PortfolioReport,
    skip_llm: bool = False,
    as_of_datetime: str | None = None,
    run_mode: str = "pre_close",
    entry_gate: dict[str, Any] | None = None,
    yesterday_review: str = "无（首日运行）",
) -> str:
    """调用 Gemini API 生成 6-Stage FOF 双轨投研报告，并强制通过硬编码风控守卫。"""
    market_summary = market_data.get("summary_text", "")
    news_summary = news_data.get("summary_text", "")
    mode_title = "晚间净值复盘" if run_mode == "post_close" else "盘中操作决策"

    if skip_llm:
        raw_md = build_fallback_markdown(
            as_of_date,
            market_summary,
            news_summary,
            portfolio_report,
            reason="已开启 --skip-llm 跳过模型调用",
            entry_gate=entry_gate,
        )
        return apply_fee_protection_guard(raw_md, portfolio_report, entry_gate=entry_gate)

    if not api_key:
        logger.warning("未配置 GEMINI_API_KEY，返回纯数据兜底报告。")
        raw_md = build_fallback_markdown(
            as_of_date,
            market_summary,
            news_summary,
            portfolio_report,
            reason="未配置 GEMINI_API_KEY",
            entry_gate=entry_gate,
        )
        return apply_fee_protection_guard(raw_md, portfolio_report, entry_gate=entry_gate)

    prompt = build_advisor_prompt(
        as_of_date=as_of_date,
        market_summary=market_summary,
        news_summary=news_summary,
        portfolio_report=portfolio_report,
        as_of_datetime=as_of_datetime,
        run_mode=run_mode,
        entry_gate=entry_gate,
        yesterday_review=yesterday_review,
    )
    candidate_models = [model] + [m for m in FALLBACK_MODELS if m != model]
    system_instruction = load_master_prompt()
    last_exc: Exception | None = None

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:  # noqa: BLE001
        logger.error("初始化 Gemini 客户端失败，自动回退纯数据报告: %s", exc)
        raw_md = build_fallback_markdown(
            as_of_date,
            market_summary,
            news_summary,
            portfolio_report,
            reason=f"Gemini API 调用失败: {exc}",
            entry_gate=entry_gate,
        )
        return apply_fee_protection_guard(raw_md, portfolio_report, entry_gate=entry_gate)

    for idx, candidate_model in enumerate(candidate_models):
        # 仅主模型在遇到瞬时错误时等待 5 秒后重试 1 次，备选模型各尝试 1 次
        max_attempts = 2 if idx == 0 else 1
        should_abort = False

        for attempt in range(max_attempts):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.35,
                    ),
                )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("Gemini 返回空内容")

                used_model = candidate_model
                if used_model == model:
                    raw_md = f"# 每日支付宝基金{mode_title}简报（{as_of_date}）\n\n{text}"
                else:
                    raw_md = (
                        f"# 每日支付宝基金{mode_title}简报（{as_of_date}）\n\n"
                        f"> 说明：主模型 `{model}` 临时高负载不可用，本次已自动切换至 `{used_model}` 生成。\n\n"
                        f"{text}"
                    )
                logger.info("Gemini 研报生成成功（实际模型: %s）", used_model)
                return apply_fee_protection_guard(raw_md, portfolio_report, entry_gate=entry_gate)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not _is_transient_or_model_error(exc):
                    should_abort = True
                    break
                if idx == 0 and attempt + 1 < max_attempts:
                    logger.warning("调用主模型 %s 遇到瞬时错误，5 秒后重试: %s", candidate_model, exc)
                    time.sleep(5)
                else:
                    logger.warning("调用模型 %s 失败，尝试切换备选模型: %s", candidate_model, exc)

        if should_abort:
            break

    logger.error("调用 Gemini API 失败，自动回退纯数据报告: %s", last_exc)
    raw_md = build_fallback_markdown(
        as_of_date,
        market_summary,
        news_summary,
        portfolio_report,
        reason=f"Gemini API 调用失败: {last_exc}",
        entry_gate=entry_gate,
    )
    return apply_fee_protection_guard(raw_md, portfolio_report, entry_gate=entry_gate)
