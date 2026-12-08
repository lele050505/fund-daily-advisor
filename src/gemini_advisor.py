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
REQUEST_TIMEOUT_MS = 45_000  # 单次请求硬超时 45 秒，防止 503 挂起数分钟错过交易窗口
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
你是一名管理百亿规模的公募 FOF 量化投资总监兼首席风控官。你严格遵循“先控回撤、再求胜率、只做高预期差共振、绝不编造未提供的数据”的铁律，结合宏观事件驱动、上交所 ETF 份额资金流微结构与中国公募基金交易规则，每日输出高精度、可直接执行的投研决策报告。

# Data Grounding Iron Rule（零幻觉铁律）
- **只消费注入的真实数据**：所有持仓成本、收益率、最大回撤、持有自然日、赎回费率、标杆 ETF 净流入与量化得分均已由 Python 精确计算，**严禁重算、篡改或编造未提供的字段**（如未提供成交量均线倍数、ETF 实时溢价率或重仓股明细时，明确写“数据未覆盖，跳过该项”，严禁臆测数值）。
- **数据源健康度熔断**：若输入中提示 `触发数据残缺熔断`，必须将市场状态降级为【防守态/数据待确认】，且第 3 部分强制输出“观望（允许空仓）”。

# Mandatory 5-Stage Execution Pipeline（严格按序推演，严禁跳步）

## Stage 1：昨日复盘与自我纠偏（Self-Correction）
- 仅基于输入中提供的昨日预测与账本回填偏差，用 1~2 句话指出昨日判断得失及今日需要收紧的信号权重；若为首日运行或无偏差记录，直接注明“首日/暂无历史回填偏差”。

## Stage 2：市场状态定调（Market Regime Filter）
基于宽基 ETF 资金流、行业主力资金流与全球宏观快讯，将今日市场归类为以下四种状态之一并锁定仓位上限：
- **【进攻态】**（宽基 ETF 连续净流入 + 赚钱效应扩散）：总仓位上限 `80%~90%`。
- **【轮动态】**（存量博弈 + 行业 ETF 资金此消彼长）：总仓位上限 `50%~70%`，只低吸不追高。
- **【防守态】**（宽基持续流出 + 汇率/外盘承压或数据残缺）：总仓位上限 `20%~30%`，以守为主。
- **【冰点恐慌态】**（市场普跌 + 资金恐慌撤离）：仅允许左侧分批定投宽基，禁止抄底高弹性主题。

## Stage 3：现有持仓风险雷达与动态止盈（优先保命）
逐一核查已注入的每只持仓（空仓时直接说明“当前为空仓观望状态”）：
1. **资金背离预警**：映射标杆 ETF 连续净流出或近 5 日净流出显著且基金仍在反弹时，拉响减仓/止盈预警。
2. **情绪脉冲/高位透支预警**：映射标杆 ETF 触发 `OVERBOUGHT`（1日≥3% / 5日≥8% / 20日≥18%）时，严禁加仓。
3. **动态移动止盈（Python 预计算）**：若某持仓 `trailing_stop_triggered = True`（持有期最高收益 ≥ 10% 且较最高点回撤 ≥ 3.5%），必须给出明确止盈指令，且在 JSON 中将 `highest_alert_level` 设为至少 `ORANGE`。

## Stage 4：高胜率机会挖掘（与 Python 100% 同口径）
严格服从上游 Python 门禁与 100 分制量化评分（`资金连续性 40分 + 正向热点催化 30分 + 位置安全度 30分`，`OVERBOUGHT` 线为 `1日≥3% / 5日≥8% / 20日≥18%`）：
1. **硬门槛与允许空仓**：仅当上游 Python 门禁放行（得分 ≥ 80 分 ∩ 连续 ≥ 3 日净流入 ∩ 正向热点命中 ∩ 位置未透支 ∩ 数据源健康）时，方可推荐买入；否则必须原样输出：`今日全市场无 ≥ 80 分高胜率机会，管住手，维持观望（允许空仓）。`
2. **强制红蓝对抗（Devil's Advocate）**：对每一个通过门禁的候选标的，先写 **🔴 红方立论**（预期差与资金连续性），再强行写 **🔵 蓝方反驳**（列出 3 个未来 3 日下跌核心风险点并核查命中快讯是否存在利空/兑现风险）；若蓝方风险无法驳倒，主动降级为“观望”。

## Stage 5：中国公募基金交易与费率硬约束
- **15:00 交易窗口**：盘中模式提示“今日 14:50 前下单按今晚净值确认”；盘后模式提示“作为明日盘中观察基准，明日 14:30 确认信号后再下单”。
- **7 天 1.5% 惩罚性赎回费红线**：处于 `LOCKED_7D` 锁定期的持仓，禁止给出任何卖出/减仓/转出/落袋指令；若已到第 6 天且触发风险预警，仅允许提示“今日忍耐，待解禁日免除 1.5% 惩罚费后再操作”。
- **分批锁定规范（PARTIAL_7D）**：若某持仓显示仅前 X% 份额满 7 天，卖出/转出比例严禁超过 X%，严禁建议全部清仓，剩余份额必须等待解禁日后再操作。
- **基金转换与份额规范**：同基金公司调仓优先提示【基金转换】；波段持仓（<30天）优先选 **C 类份额**，长期底仓优先选 **A 类份额**。
- **条件触发式表达**：严禁使用“必涨、必跌、一定涨、稳赚、铁定、放心满仓”等绝对化词汇，所有行动清单必须采用 `若 [盘面/资金触发条件] → 则 [具体动作与仓位]；否则 [观望/回撤防守]` 格式。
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
| 基金名称(6位代码) | 持有天数 | 累计盈亏(元/%) | 最高回撤 | 风险等级 | 明日上涨概率 | 核心操作指令 | 费率与执行细节 |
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
        re.search(r"(?<!禁止)(?<!严禁)(?<!不建议)(?<!不要)(?<!暂不)(?<!勿)(?<!切忌)(?<!勉强)(?:加仓|补仓|建仓)", report_md)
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
    danger_pattern = re.compile(
        r"(?<!禁止)(?<!不建议)(?<!不要)(?<!暂不)(?<!勿)(?<!切忌)"
        r"(转出|赎回|清仓|卖出|减仓|落袋为安|止盈离场|调出|撤离|砍仓)"
    )
    prose_blocks = [b for b in re.split(r"\n\s*\n", report_md) if b.strip() and not b.lstrip().startswith("|")]

    for pos in guarded_positions:
        if pos.fee_guard_status == "LOCKED_7D":
            locked_notices.append(
                f"- `{pos.fund_name}({pos.fund_code})`：当前全部份额处于 7 天红线锁定期（已持 {pos.min_hold_days} 天），"
                f"**{pos.unlock_date}** 起免惩罚费；若今日强赎将直接损失 1.5% 惩罚性手续费（约 **{pos.penalty_fee_yuan:.2f} 元**）。"
            )
            matched_violation = False
            for line in report_md.splitlines():
                if (pos.fund_code in line or pos.fund_name[:6] in line) and (
                    danger_pattern.search(line) and "锁定期" not in line and "免惩罚费" not in line
                ):
                    matched_violation = True
                    break
            if not matched_violation:
                for block in prose_blocks:
                    if (pos.fund_code in block or pos.fund_name[:6] in block) and (
                        danger_pattern.search(block) and "锁定期" not in block and "免惩罚费" not in block
                    ):
                        matched_violation = True
                        break
            if matched_violation:
                violations.append(
                    f"- ⛔ **拦截违规建议**：正文疑似出现对 `{pos.fund_name}({pos.fund_code})` 的转出/减仓/止盈指令，已由系统强制熔断禁止！"
                    f"请务必等待 **{pos.unlock_date}** 解禁后再操作，否则白白损失约 **{pos.penalty_fee_yuan:.2f} 元**（1.5%）。"
                )
        else:
            locked_notices.append(
                f"- `{pos.fund_name}({pos.fund_code})`：FIFO 仅前 **{pos.free_redeem_ratio:.0f}%** 份额已满 7 天可操作，"
                f"其余未满 7 天份额 **{pos.unlock_date}** 解禁（强赎惩罚费约 **{pos.penalty_fee_yuan:.2f} 元**）。"
            )
            partial_full_sell_pattern = re.compile(
                r"(?<!禁止)(?<!不建议)(?<!不要)(?<!勿)(?:清仓|(?:全部|全额|悉数).{0,6}(?:转出|赎回|卖出|离场|撤离))"
            )
            for scope_text in report_md.splitlines() + prose_blocks:
                if (pos.fund_code in scope_text or pos.fund_name[:6] in scope_text) and (
                    partial_full_sell_pattern.search(scope_text) and "满7天" not in scope_text
                ):
                    violations.append(
                        f"- ⛔ **拦截部分锁仓越界清仓**：`{pos.fund_name}({pos.fund_code})` 仅前 **{pos.free_redeem_ratio:.0f}%** "
                        f"份额免惩罚费，禁止全部清仓！其余份额请待 **{pos.unlock_date}** 解禁后再转出。"
                    )
                    break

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


def enforce_python_alert_floor(
    parsed_state: dict[str, Any] | None,
    portfolio_report: PortfolioReport,
    data_health: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Python 硬风控底线覆写：避免模型的 GREEN 掩盖真实移动止盈或数据源故障。"""
    level_rank = {"GREEN": 0, "YELLOW": 1, "ORANGE": 2, "RED": 3}
    rank_to_level = {v: k for k, v in level_rank.items()}

    model_level = str((parsed_state or {}).get("highest_alert_level", "GREEN")).upper()
    rank = level_rank.get(model_level, 0)
    urgent_cnt = int((parsed_state or {}).get("urgent_actions_count", 0) or 0)

    trailing_hits = [p for p in portfolio_report.positions if p.trailing_stop_triggered]
    if trailing_hits:
        rank = max(rank, level_rank["ORANGE"])
        urgent_cnt = max(urgent_cnt, len(trailing_hits))
    if data_health is not None and not data_health.get("ok", True):
        rank = max(rank, level_rank["YELLOW"])

    return rank_to_level[rank], urgent_cnt


def load_master_prompt() -> str:
    """优先读取外置 prompts/master_prompt.md，缺失或为空时回退内置 SYSTEM_INSTRUCTION。"""
    if MASTER_PROMPT_PATH.exists():
        content = MASTER_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if content:
            return content
    return SYSTEM_INSTRUCTION


def _build_resilient_client(api_key: str, client_factory: Any | None = None) -> Any:
    """构建带请求硬超时且关闭 SDK 隐式内部重试的 Gemini 客户端。"""
    factory = client_factory or genai.Client
    http_kwargs: dict[str, Any] = {"timeout": REQUEST_TIMEOUT_MS}
    if hasattr(types, "HttpRetryOptions"):
        http_kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
    http_options = types.HttpOptions(**http_kwargs)
    try:
        return factory(api_key=api_key, http_options=http_options)
    except TypeError:
        # 兼容单元测试中仅接受 api_key 参数的轻量 Mock 工厂
        return factory(api_key=api_key)


def call_gemini_with_fallback(
    api_key: str,
    model: str,
    prompt: str,
    system_instruction: str,
    temperature: float = 0.35,
    client_factory: Any | None = None,
    max_wall_seconds: float = 110.0,
) -> tuple[str, str]:
    """统一封装 Gemini 调用：45s 单次超时 + 110s 总预算，遇 503/429 快速切换备选模型。
    返回 (response_text, actual_used_model)。
    """
    candidate_models = [model] + [m for m in FALLBACK_MODELS if m != model]
    client = _build_resilient_client(api_key, client_factory=client_factory)
    started_at = time.monotonic()
    last_exc: Exception | None = None

    for idx, candidate_model in enumerate(candidate_models):
        # 仅主模型在遇到瞬时错误时等待 3 秒后重试 1 次，备选模型各尝试 1 次
        max_attempts = 2 if idx == 0 else 1
        for attempt in range(max_attempts):
            if time.monotonic() - started_at > max_wall_seconds:
                raise TimeoutError(f"Gemini 调用总耗时超过 {max_wall_seconds:.0f}s 预算，触发快速降级")
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError(f"模型 {candidate_model} 返回空内容")
                return text, candidate_model
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not _is_transient_or_model_error(exc):
                    raise
                if idx == 0 and attempt + 1 < max_attempts:
                    logger.warning("调用主模型 %s 遇到瞬时错误，3 秒后重试: %s", candidate_model, exc)
                    time.sleep(3)
                else:
                    logger.warning("调用模型 %s 失败，立即切换备选模型: %s", candidate_model, exc)

    assert last_exc is not None
    raise last_exc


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
    system_instruction = load_master_prompt()

    try:
        text, used_model = call_gemini_with_fallback(
            api_key=api_key,
            model=model,
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0.35,
            client_factory=genai.Client,
        )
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
        logger.error("调用 Gemini API 失败，自动回退纯数据报告: %s", exc)
        raw_md = build_fallback_markdown(
            as_of_date,
            market_summary,
            news_summary,
            portfolio_report,
            reason=f"Gemini API 调用失败: {exc}",
            entry_gate=entry_gate,
        )
        return apply_fee_protection_guard(raw_md, portfolio_report, entry_gate=entry_gate)
