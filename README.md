# 每日支付宝基金投研与盈亏决策助手 (`fund-daily-advisor`)

基于 **AKShare + Google Gemini API + GitHub Actions + 企业微信机器人** 的零服务器成本每日基金自动化决策 MVP。

每天工作日 **14:25（北京时间，赶在支付宝 15:00 交易截止前）** 自动完成：
1. **全市场标杆 ETF 聪明钱风向标**：自动抓取沪深300、中证A500、科创50、恒生科技、半导体、通信/AI、红利、医药、有色、黄金、纳指100等 **19 只龙头标杆 ETF** 的交易所官方每日精确份额变动，计算近 1/3/5 日净流入与连续流入天数，区分「聪明钱连续建仓」与「情绪脉冲」，并配合行业主力资金流（含同花顺即时兜底）。
2. **场外持仓自动映射赛道 ETF**：支付宝场外基金（如半导体联接、白酒、红利低波等）自动匹配对应赛道标杆 ETF，或通过 `holdings.csv` 中的 `track_etf` 列手动指定，实现“场外持仓也能直接穿透看 ETF 聪明钱流向”。
3. **全球实时热点聚合**：抓取财联社全球电报、东方财富快讯及国际财经 RSS（CNBC）。
4. **个人支付宝持仓盈亏精算**：严格按支付宝 **15:00 前/后 T+1 净值确认规则**、申购费率、多笔加减仓合并计算真实份额、持仓成本、当前市值、盈亏与仓位占比；自动标记 **持有不满 7 天（1.5% 惩罚性赎回费）** 警告。
5. **FOF 6-Stage 量化投研 + 双轨输出 & 企业微信推送**：调用 `gemini-4-hydrogen` 严格按“昨日纠偏 → 市场四态定调 → 五维风险雷达/动态移动止盈 → 80分机会与红蓝对抗 → 交易费率过滤”推演，输出人类可读战报 + 自动化解析 JSON（高危警报自动触发微信强提醒），并按 UTF-8 字节安全分段推送到企业微信群。

> **重要现实说明**：由于监管限制，支付宝等场外公募基金仅在季报披露真实申赎份额，全市场不存在每日单只场外基金资金净流入接口。本项目采用行业通行的 **“全市场场内 ETF + 行业板块主力资金流 + 开放式基金强势榜”** 映射资金方向。所有 AI 建议仅供投研辅助，不构成绝对投资承诺。

---

## 一、目录结构

```text
fund-daily-advisor/
├── .github/workflows/daily_fund_report.yml  # GitHub Actions 定时与手动工作流
├── data/holdings.csv                        # 你的支付宝持仓台账（可自定义编辑）
├── src/
│   ├── config.py                            # 环境变量与配置加载
│   ├── etf_benchmark.py                     # 标杆 ETF 净流入风向标 & 场外基金赛道映射
│   ├── market_flow.py                       # 全市场资金流采集（标杆ETF + 行业主力 + 基金排行）
│   ├── global_news.py                       # 全球实时财经热点采集
│   ├── portfolio.py                         # 支付宝 T+1 持仓盈亏精算与赛道映射挂接
│   ├── gemini_advisor.py                    # Gemini API (google-genai) 量化投顾研判
│   ├── wecom_notifier.py                    # 企业微信按字节安全分段推送
│   └── main.py                              # 主程序 CLI 入口
├── tests/test_portfolio_and_wecom.py        # 单元测试
├── .env.example
└── requirements.txt
```

---

## 二、快速上手（GitHub 免费云端定时部署，推荐）

### 第 1 步：准备两把钥匙（API Key 与微信推送 Token）
1. **获取 Gemini API Key**：
   - 登录 [Google AI Studio](https://aistudio.google.com/apikey) 点击 **Create API key** 复制 Key。
2. **获取个人微信推送 Token（推荐 PushPlus，无需企业微信）**：
   - 打开 [PushPlus 官网](https://www.pushplus.plus/) → **微信扫码登录**并关注公众号 → 复制页面上的 **Token**（免费每日 200 条，直接推送到你的个人微信并支持完整 Markdown 表格排版）。
   - *(备选)* 如需企业微信群推送，可获取企业微信内部群机器人 `Webhook 地址`。

### 第 2 步：填写你的支付宝持仓表
编辑 [data/holdings.csv](data/holdings.csv)：
```csv
fund_code,fund_name,buy_date,after_15,amount,fee_rate,action,track_etf
005827,易方达蓝筹精选混合,2026-10-15,0,3000.00,0.0015,buy,
012414,招商中证白酒指数(LOF)C,2026-11-28,1,2000.00,0.0000,buy,
007301,国联安中证全指半导体产品与设备ETF联接C,2026-11-10,0,5000.00,0.0000,buy,
```
字段说明：
- `fund_code`：**6 位基金代码**（保留前导 0，如 `005827`）。
- `buy_date`：你在支付宝下单的日期（`YYYY-MM-DD`）。
- `after_15`：`15:00` 前下单填 `0`（按当日净值确认）；`15:00` 后或周末/节假日下单填 `1`（顺延至下一交易日净值确认）。
- `amount`：买入金额（或卖出赎回金额，人民币元）。
- `fee_rate`：支付宝买入申购费率（如一折后 `0.15%` 填 `0.0015`；C 类基金免申购费填 `0`）。
- `action`：`buy`（买入）或 `sell`（卖出/赎回）。
- `track_etf`：*可选*，留空则系统根据基金名称自动映射对应赛道标杆 ETF（如半导体→`512480`、白酒→`512690`）；如需手动指定可填写 6 位 ETF 代码。

> **隐私提示**：因为 `data/holdings.csv` 记录了你的个人持仓，**强烈建议把 GitHub 仓库设为 Private（私有仓库）**！

### 第 3 步：上传到 GitHub 私有仓库并配置 Secrets
1. 在 GitHub 新建一个 **Private** 仓库（例如 `my-fund-advisor`），将本项目代码推送上去。
2. 打开仓库页面 → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**，添加以下变量：
   - `GEMINI_API_KEY`：粘贴你的 Gemini API Key（必填）
   - `PUSHPLUS_TOKEN`：粘贴你的 PushPlus 个人微信 Token（个人微信直推必填）
   - `WECOM_WEBHOOK_URL`：*可选*，如需企业微信群同步推送可填
   - `GEMINI_MODEL`：可选，不填默认使用 `gemini-4-hydrogen`
3. **开启 Actions 自动创建 PR 权限**（用于每周日 20:00 自动提交提示词进化 PR）：
   - 进入仓库 **Settings** → **Actions** → **General** → 底部 **Workflow permissions** → 勾选 **Read and write permissions** 与 **Allow GitHub Actions to create and approve pull requests** → 点击 **Save**。

### 第 4 步：立即手动试跑一次与双时间节点说明
1. 打开 GitHub 仓库的 **Actions** 标签页。
2. 左侧选中 **每日支付宝基金投研推送** → 点击右侧 **Run workflow**（可手动选择 `pre_close` 盘中决策或 `post_close` 晚间复盘）→ 立即运行！
3. 稍等约 1 分钟，企业微信群就会收到简报；之后每个工作日按以下双时间节点自动推送：

| 节点 | 北京时间 | 模式 (`--mode`) | 核心定位 |
| :--- | :---: | :--- | :--- |
| **盘中操作决策版** | **14:25**（工作日） | `pre_close` | 赶在支付宝 15:00 交易截止前，结合盘中估值 + 标杆 ETF 聪明钱动向，给出 14:50 前加减仓/转出清单 |
| **晚间净值复盘版** | **21:00**（工作日） | `post_close` | 收盘官方净值公布后，精准核对当日实际盈亏、更新 FIFO 解禁日期与明日开盘预案 |
| **周度系统进化版** | **20:00**（每周日） | `weekly_evolution` | 回溯过去一周胜率与 3 日实际涨跌幅，输出 4-Step 体检报告与代码升级提案，并**自动创建 Pull Request** 供人工 Review 后 Merge 生效（绝不直接覆盖生产代码） |
| **月度架构大体检** | **20:00**（每月 1 日） | `monthly_audit` | 聚合过去 30 天分市场态胜率/空仓率、诊断提示词膨胀与技术债，并自动发起精简重构 PR |

> **硬编码风控守卫（六重机制）**：
> - **费率保护守卫**：Python 代码层会在计算阶段直接锁定持有不满 7 天批次的解禁日期与 1.5% 惩罚性手续费金额；若 AI 输出中违规建议对锁定基金执行转出/赎回，后置守卫将强制触发熔断拦截警告。
> - **动态移动止盈雷达**：自动追踪买入以来的持有期最高净值，当 `最高收益率 ≥ 10%` 且 `自高点回撤 ≥ 3.5%` 时触发锁定利润止盈信号。
> - **80 分硬门槛 + 允许空仓（防过度交易）**：只有当「综合量化评分 `≥ 80/100`（资金流 40 + 热点催化 30 + 位置安全度 30）∩ 连续 ≥ 3 日净流入 ∩ 热点命中 ∩ 涨跌幅未透支」全部满足时才触发新买入信号；否则强制锁定输出 **“观望（允许空仓）”**，宁缺毋滥。
> - **强制反方论证（红蓝对抗，去幻觉）**：凡是建议新买入或加仓的标的，强制由 🔴红方（多头立论）与 🔵蓝方（空头至少 2~3 条反驳，核查快讯真伪与利空风险）对抗裁决；若模型报告缺失反方论证，Python 后置守卫将自动发出去幻觉预警。
> - **条件触发式预测（控回撤）**：用 `If-Then-Else` 盘面触发条件与回撤防守线替代绝对涨跌预测；若模型出现“必涨/稳赚/放心满仓”等绝对化词句，后置守卫将自动拦截预警。
> - **“预测-实际结果”自动回填账本**：每次决策自动写入 `data/prediction_ledger.csv`，后续运行自动回溯 T+1 / T+3 实际涨跌幅并判定胜负（`买入盈利/亏损`、`成功避险/误报卖飞`、`观望合理/踏空`），直供次日 Stage 1 纠偏与每周日胜率审计。

---

## 三、本地运行与开发测试

```bash
# 1. 创建虚拟环境并安装依赖（推荐 Python 3.11+）
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 复制并填写环境变量
cp .env.example .env

# 3. 试运行指定时间节点模式（不发企业微信，输出到 reports/YYYY-MM-DD_<mode>.md）
python -m src.main --dry-run --mode pre_close
python -m src.main --dry-run --mode post_close

# 4. 跳过 Gemini API 仅验证数据源与持仓盈亏精算
python -m src.main --dry-run --skip-llm

# 5. 手动试跑每周日 20:00 提示词进化审计 / 每月 1 日架构级大体检
python -m src.weekly_evolution --dry-run
python -m src.monthly_audit --dry-run --skip-llm

# 6. 运行单元测试
pytest -v
```
