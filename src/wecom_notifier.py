"""企业微信群机器人 Webhook 推送模块。

企业微信 markdown 消息单条限制 4096 字节（按 UTF-8 字节数计算），
本模块提供基于字节数的安全切分与分段发送逻辑。
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import requests

logger = logging.getLogger(__name__)

# 留足余量给分段前缀（例如 "**[1/3]**\n"）
DEFAULT_MAX_BYTES = 3600


def _utf8_len(text: str) -> int:
    """计算字符串的 UTF-8 字节长度。"""
    return len(text.encode("utf-8"))


def _split_long_line_by_bytes(line: str, max_bytes: int) -> list[str]:
    """当单行本身超过 max_bytes 时，按字符安全切分为多个不超过上限的子串。"""
    chunks: list[str] = []
    current_chars: list[str] = []
    current_bytes = 0

    for ch in line:
        ch_bytes = len(ch.encode("utf-8"))
        if current_bytes + ch_bytes > max_bytes and current_chars:
            chunks.append("".join(current_chars))
            current_chars = [ch]
            current_bytes = ch_bytes
        else:
            current_chars.append(ch)
            current_bytes += ch_bytes

    if current_chars:
        chunks.append("".join(current_chars))
    return chunks


def split_markdown_by_bytes(text: str, max_bytes: int = DEFAULT_MAX_BYTES) -> list[str]:
    """按 UTF-8 字节数将长 Markdown 切分为多段，每段不超过 max_bytes。

    优先按一级/二级标题或空行分段，其次按普通换行切分，极端长单行兜底按字符切分。
    """
    content = (text or "").strip()
    if not content:
        return []
    if _utf8_len(content) <= max_bytes:
        return [content]

    lines = content.splitlines()
    segments: list[str] = []
    current_lines: list[str] = []
    current_bytes = 0

    for line in lines:
        # 优先在二级标题处主动换段（前提是当前段已经有一定内容）
        if line.startswith("## ") and current_lines and current_bytes > max_bytes * 0.45:
            segments.append("\n".join(current_lines).strip())
            current_lines = []
            current_bytes = 0

        line_bytes = _utf8_len(line)
        # 若单行本身超限，先提交已积累内容，再拆分该长行
        if line_bytes > max_bytes:
            if current_lines:
                segments.append("\n".join(current_lines).strip())
                current_lines = []
                current_bytes = 0
            sub_chunks = _split_long_line_by_bytes(line, max_bytes)
            segments.extend(sub_chunks[:-1])
            current_lines = [sub_chunks[-1]]
            current_bytes = _utf8_len(sub_chunks[-1])
            continue

        added_bytes = line_bytes + (1 if current_lines else 0)
        if current_bytes + added_bytes > max_bytes and current_lines:
            segments.append("\n".join(current_lines).strip())
            current_lines = [line]
            current_bytes = line_bytes
        else:
            current_lines.append(line)
            current_bytes += added_bytes

    if current_lines:
        segments.append("\n".join(current_lines).strip())

    segments = [seg for seg in segments if seg]
    if len(segments) <= 1:
        return segments

    total = len(segments)
    labeled: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        prefix = f"**[{idx}/{total}]**\n"
        # 加上前缀后极少数情况下若超出 4000 字节做一次保护性再截断检查
        combined = f"{prefix}{seg}"
        if _utf8_len(combined) > 4096:
            allowed = 4000 - _utf8_len(prefix)
            sub = _split_long_line_by_bytes(seg, allowed)
            labeled.append(f"{prefix}{sub[0]}")
        else:
            labeled.append(combined)
    return labeled


def send_wecom_markdown(
    webhook_url: str,
    markdown_text: str,
    timeout: int = 10,
    post_func: Callable[..., requests.Response] | None = None,
) -> tuple[bool, list[str]]:
    """通过企业微信群机器人 Webhook 分段发送 Markdown 消息。

    返回:
        (是否全部发送成功, 状态详情列表)
    """
    if not webhook_url:
        return False, ["未配置 WECOM_WEBHOOK_URL，跳过推送。"]

    segments = split_markdown_by_bytes(markdown_text)
    if not segments:
        return False, ["消息内容为空，取消推送。"]

    sender = post_func or requests.post
    details: list[str] = []
    all_ok = True

    for idx, segment in enumerate(segments, start=1):
        payload = {
            "msgtype": "markdown",
            "markdown": {"content": segment},
        }
        try:
            resp = sender(webhook_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            errcode = data.get("errcode", -1)
            errmsg = data.get("errmsg", "unknown")
            if errcode == 0:
                details.append(f"分段 {idx}/{len(segments)} 发送成功 ({_utf8_len(segment)} 字节)")
            else:
                all_ok = False
                details.append(f"分段 {idx}/{len(segments)} 发送失败: errcode={errcode}, errmsg={errmsg}")
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            details.append(f"分段 {idx}/{len(segments)} 请求异常: {exc}")

        if idx < len(segments):
            time.sleep(0.5)

    return all_ok, details


PUSHPLUS_SEND_URL = "https://www.pushplus.plus/send"


def send_pushplus_markdown(
    token: str,
    title: str,
    markdown_text: str,
    timeout: int = 15,
    post_func: Callable[..., requests.Response] | None = None,
) -> tuple[bool, list[str]]:
    """通过 PushPlus 公众号直推个人微信（支持完整长文 Markdown 排版）。"""
    if not token:
        return False, ["未配置 PUSHPLUS_TOKEN，跳过个人微信推送。"]

    content = (markdown_text or "").strip()
    if not content:
        return False, ["消息内容为空，取消 PushPlus 推送。"]

    sender = post_func or requests.post
    payload = {
        "token": token,
        "title": title[:100] if title else "每日基金投研简报",
        "content": content,
        "template": "markdown",
    }
    try:
        resp = sender(PUSHPLUS_SEND_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        code = data.get("code")
        msg = data.get("msg", "unknown")
        if code == 200:
            return True, [f"PushPlus 个人微信推送成功 ({_utf8_len(content)} 字节)"]
        return False, [f"PushPlus 个人微信推送失败: code={code}, msg={msg}"]
    except Exception as exc:  # noqa: BLE001
        return False, [f"PushPlus 个人微信请求异常: {exc}"]


def notify_all(
    title: str,
    markdown_text: str,
    *,
    pushplus_token: str = "",
    wecom_webhook_url: str = "",
    post_func: Callable[..., requests.Response] | None = None,
) -> tuple[bool, list[str]]:
    """统一多通道推送：已配置 PushPlus 发个人微信，已配置企业微信 Webhook 发企业微信。"""
    if not pushplus_token and not wecom_webhook_url:
        return False, ["未配置 PUSHPLUS_TOKEN 或 WECOM_WEBHOOK_URL，跳过推送。"]

    all_ok = True
    details: list[str] = []

    if pushplus_token:
        ok_pp, msg_pp = send_pushplus_markdown(pushplus_token, title, markdown_text, post_func=post_func)
        all_ok = all_ok and ok_pp
        details.extend(msg_pp)

    if wecom_webhook_url:
        ok_wc, msg_wc = send_wecom_markdown(wecom_webhook_url, markdown_text, post_func=post_func)
        all_ok = all_ok and ok_wc
        details.extend(msg_wc)

    return all_ok, details
