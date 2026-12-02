"""配置加载与校验模块。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOLDINGS_PATH = PROJECT_ROOT / "data" / "holdings.csv"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class AppConfig:
    """应用运行时配置。"""

    gemini_api_key: str
    gemini_model: str
    wecom_webhook_url: str
    pushplus_token: str
    dry_run: bool
    holdings_path: Path
    reports_dir: Path


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """将环境变量字符串解析为布尔值。"""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def load_config(holdings_path: str | Path | None = None, dry_run: bool | None = None) -> AppConfig:
    """加载 .env 与系统环境变量并返回 AppConfig。

    参数:
        holdings_path: 自定义持仓 CSV 路径；为 None 时使用默认路径。
        dry_run: 显式覆盖 DRY_RUN 开关；为 None 时读取环境变量。
    """
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

    resolved_holdings = Path(holdings_path) if holdings_path else DEFAULT_HOLDINGS_PATH
    if not resolved_holdings.is_absolute():
        resolved_holdings = PROJECT_ROOT / resolved_holdings

    env_dry_run = _parse_bool(os.getenv("DRY_RUN"), default=False)
    final_dry_run = env_dry_run if dry_run is None else dry_run

    return AppConfig(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen",
        wecom_webhook_url=os.getenv("WECOM_WEBHOOK_URL", "").strip(),
        pushplus_token=os.getenv("PUSHPLUS_TOKEN", "").strip(),
        dry_run=final_dry_run,
        holdings_path=resolved_holdings,
        reports_dir=DEFAULT_REPORTS_DIR,
    )
