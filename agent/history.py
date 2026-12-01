"""History trimming: the model's view of the conversation, kept small.

Every LLM call re-sends the whole conversation. Without trimming, a run that reads a few files and
runs the tests a few times re-pays for the same outputs on every step (≈141k input tokens per task in
the first Gemini eval, and many runs hit the 200k max_tokens limit).

`trim_history()` returns a COPY of the messages for the model. The graph state, the trajectory log and
the UI keep the full history. Rules:
  * the first message (bug report + compact baseline test summary) is never trimmed;
  * assistant messages (plans and tool calls) are never trimmed: they are short and they are the
    agent's own record of what it did and why;
  * everything produced in the last `keep_recent_turns` model turns stays complete;
  * an older tool result longer than `min_chars` is replaced by a stub: tool name, arguments, size,
    and for test runs the pass/fail counts. Error results are short and are kept;
  * an older human decision keeps its first line ("[HUMAN DECISION] ... APPROVED/REJECTED ...") and
    the test counts; the long tool output attached to it is dropped.

Security: tool outputs are untrusted repository text. A stub never copies any of that text: it only
contains the tool name and the model's own arguments (both already in the assistant message), sizes,
and numbers matched by a strict regex. So trimming cannot move repository text outside its
<untrusted_repo_content> wrapper.

Trimming is deterministic and only ever moves forward (a message, once old, stays trimmed the same
way), so the prompt prefix stays stable between steps and provider prompt caching keeps working up
to the newest trimmed message.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

_COUNTS = re.compile(r"\b(\d{1,6}) (failed|passed|errors?|skipped)\b")
HUMAN_DECISION_PREFIX = "[HUMAN DECISION]"


@dataclass(frozen=True)
class HistoryPolicy:
    keep_recent_turns: int = 4  # model turns (assistant messages) whose results are kept in full
    min_chars: int = 600  # outputs shorter than this are cheap: keep them as they are

    def __post_init__(self) -> None:
        if self.keep_recent_turns < 1 or self.min_chars < 0:
            raise ValueError("keep_recent_turns must be >= 1 and min_chars >= 0")


@dataclass
class TrimStats:
    messages_trimmed: int = 0
    chars_before: int = 0
    chars_after: int = 0

    @property
    def chars_saved(self) -> int:
        return self.chars_before - self.chars_after


def _test_counts(text: str) -> str:
    """'13 failed, 35 passed' from a pytest summary (numbers and fixed words only)."""
    seen: dict[str, str] = {}
    for number, kind in _COUNTS.findall(text[:2000]):
        seen.setdefault(kind, number)
    return ", ".join(f"{n} {k}" for k, n in seen.items())


def _short_args(arguments: Any, limit: int = 160) -> str:
    try:
        text = json.dumps(arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = repr(arguments)
    return text if len(text) <= limit else text[:limit] + "…"


def _tool_stub(message: dict, call: Optional[dict]) -> str:
    name = message.get("name") or (call or {}).get("name") or "tool"
    args = _short_args(call.get("arguments")) if call else "{}"
    parts = [f"[older output of {name} {args} trimmed to save context: {len(message['content'])} characters."]
    if name == "run_tests":
        counts = _test_counts(message["content"])
        if counts:
            parts.append(f"Result at that time: {counts}.")
    parts.append("Call the tool again if you need the details.]")
    return " ".join(parts)


def _decision_stub(content: str) -> str:
    first = content.split("\n", 1)[0]
    counts = _test_counts(content) if "Tests were run automatically" in content else ""
    extra = f" Tests after the edit: {counts}." if counts else ""
    return f"{first}\n[details trimmed to save context: {len(content)} characters.{extra}]"


def trim_history(messages: list[dict], policy: Optional[HistoryPolicy] = None) -> tuple[list[dict], TrimStats]:
    """Return the model's view of `messages` (a new list; the input is not modified)."""
    stats = TrimStats(chars_before=sum(len(m.get("content") or "") for m in messages))
    if policy is None:
        stats.chars_after = stats.chars_before
        return list(messages), stats

    assistant_idx = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(assistant_idx) <= policy.keep_recent_turns:
        stats.chars_after = stats.chars_before
        return list(messages), stats
    boundary = assistant_idx[-policy.keep_recent_turns]  # messages from here on stay complete

    calls: dict[str, dict] = {}
    out: list[dict] = []
    for i, m in enumerate(messages):
        for c in m.get("tool_calls") or []:
            calls[c.get("id", "")] = c
        content = m.get("content") or ""
        if i == 0 or i >= boundary or len(content) < policy.min_chars:
            out.append(m)
            continue
        role = m.get("role")
        if role == "tool" and not content.startswith("ERROR from "):
            out.append({**m, "content": _tool_stub(m, calls.get(m.get("tool_call_id", "")))})
            stats.messages_trimmed += 1
        elif role == "user" and content.startswith(HUMAN_DECISION_PREFIX):
            out.append({**m, "content": _decision_stub(content)})
            stats.messages_trimmed += 1
        else:
            out.append(m)
    stats.chars_after = sum(len(m.get("content") or "") for m in out)
    return out, stats
