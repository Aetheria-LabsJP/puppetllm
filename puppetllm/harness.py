"""Test-harness behaviours layered on the pending model (it reads the normalized snapshot).

Everything in this module is driven from `fake_server` at two points:

- right after a request became a pending (`register_request`): the rate limiter may
  throttle it, a scenario rule may answer it, or the unmatched policy may answer it — all
  by resolving the pending's future with exactly the payload `/_control/respond` or
  `/_control/error` would have injected, so history, usage and every encoder see no
  difference between a scripted answer and a human one;
- while a route waits for that future (`await_resolution`): the pending timeout, the
  client-disconnect watch and the pre-response delay.

State:
  `Config`   — server-level settings (`/_control/config`), survive `/_control/clear`.
  `Harness`  — rules, rate-limit windows, the fake clock offset and the seeded RNG; the
               rules, windows and clock are reset by `/_control/clear` (a test's teardown).

Rule shape (validated in `fake_server` with the same validators the control endpoints
use, so an action body is exactly a `/_control/respond` or `/_control/error` body):

    {"id": "weather",                       # optional; generated when absent
     "match": {"provider": "anthropic",     # every key optional; all present keys must match
               "model": "claude-*",         # fnmatch glob against the snapshot's model id
               "tools": ["get_weather"],    # every listed tool must be offered by the request
               "has_tool_result": false,    # the last user turn carries tool_result blocks
                                            # (that turn: the last user message and the
                                            # non-assistant messages directly before it)
               "last_user_text": "weather", # regex over the last user turn's text (tool_result text included)
               "tool_result_text": "sunny", # regex over the last user turn's tool results only
               "system_text": "You are",    # regex over the system prompt
               "any_text": "Tokyo",         # regex over the system prompt and the conversation
               "turn": 3, "stream": true},
     "steps": [                             # consumed in order, one per matching request
        {"respond": {"content": [...]}, "delay_ms": 200},
        {"error": {"status": 429, "message": "slow down"}},
        {"respond": {"text": "final"}}],
     "repeat": false}                        # true: the last step answers forever

An exhausted rule (all steps consumed, no repeat) stops matching, so the next rule — or
the unmatched policy — takes over. Rules are tried in order; the first live match wins.

Latency fields (`delay_ms`, `ttfb_ms`, `chunk_delay_ms`, `jitter_ms`) may sit on any step,
on a `/_control/respond` / `/_control/error` body, or in `config.latency` as defaults.
"""

from __future__ import annotations

import fnmatch
import json
import math
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

LATENCY_KEYS = ("delay_ms", "ttfb_ms", "chunk_delay_ms", "jitter_ms")
UNMATCHED_MODES = ("pending", "default", "error")
_REGEX_KEYS = ("last_user_text", "tool_result_text", "system_text", "any_text")
_MATCH_KEYS = ("provider", "model", "tools", "has_tool_result", *_REGEX_KEYS, "turn", "stream")
# Where a piece of request text sits. `tool_def` (tool names, descriptions and input
# schemas) is not part of the conversation, so the `any_text` match key leaves it out.
# `tool_use` and `tool_result` include the server-tool and MCP kinds.
REGIONS = ("system", "user", "assistant", "tool_use", "tool_result", "tool_def")
CONVERSATION_REGIONS = REGIONS[:-1]


@dataclass
class Config:
    # Seconds a pending may wait for an answer before the server answers for it (None:
    # forever — the interactive default).
    pending_timeout_s: float | None = None
    # What a request gets when no rule matches: keep it pending (human-in-the-loop),
    # answer with `default_response`, or refuse with `unmatched_error`.
    on_unmatched: str = "pending"
    default_response: dict[str, Any] | None = None
    unmatched_error: dict[str, Any] = field(default_factory=lambda: _error_default(
        500, "puppetllm: no rule matched this request"))
    # The error a pending gets when `pending_timeout_s` elapses.
    timeout_error: dict[str, Any] = field(default_factory=lambda: _error_default(
        504, "puppetllm: no response was injected in time"))
    # Defaults applied to every answer (a step / injection may override each key).
    latency: dict[str, int] = field(default_factory=dict)
    # {"rpm": N, "itpm": N, "otpm": N} over a sliding 60 s window; None = unlimited.
    rate_limit: dict[str, int] | None = None
    seed: int | None = None
    # Refuse (400) an injected content block whose type the server does not model,
    # instead of dropping it and reporting it under `dropped`.
    strict_blocks: bool = False
    # Headers added to every API response (not the control plane), e.g. the vendor's
    # rate-limit quota headers on a 200.
    default_headers: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"pending_timeout_s": self.pending_timeout_s, "on_unmatched": self.on_unmatched,
                "default_response": _public(self.default_response),
                "unmatched_error": _public(self.unmatched_error),
                "timeout_error": _public(self.timeout_error), "latency": dict(self.latency),
                "rate_limit": self.rate_limit, "seed": self.seed,
                "strict_blocks": self.strict_blocks, "default_headers": dict(self.default_headers)}


def _error_default(status: int, message: str) -> dict[str, Any]:
    """A default error payload in the exact shape `/_control/error` compiles bodies to, so
    that `GET /_control/config` shows the same keys before and after a round trip."""
    return {"_inject_error": True, "status": status, "type": "api_error", "message": message,
            "code": None, "param": None, "headers": {}, "after_events": None,
            "after_blocks": None, "original_status": None, "content": [], "_latency": {}}


def _public(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """A compiled payload without its private marker keys (`_inject_error`, `_latency`…),
    for display in `/_control/config`."""
    if payload is None:
        return None
    out = {k: v for k, v in payload.items() if not k.startswith("_")}
    lat = payload.get("_latency")
    if lat:
        out.update(lat)
    # The injection extras a respond body may carry, back under their public names so a
    # `GET /_control/config` → `POST /_control/config` round trip keeps them.
    if payload.get("_choices"):
        out["choices"] = [{k: c[k] for k in ("content", "stop_reason", "logprobs") if c.get(k) is not None}
                          for c in payload["_choices"]]
        out.pop("content", None)  # derived from the first choice; `choices` carries it
    for private, public in (("_logprobs", "logprobs"), ("_provider_response", "provider_response"),
                            ("_provenance", "provenance")):
        if payload.get(private):
            out[public] = payload[private]
    return out


@dataclass
class Rule:
    id: str
    match: dict[str, Any]
    steps: list[dict[str, Any]]
    # steps[i] compiled into the future payload `/_control/respond` / `/_control/error`
    # would have injected (built by fake_server with the endpoints' own validators).
    payloads: list[dict[str, Any]] = field(default_factory=list)
    repeat: bool = False
    consumed: int = 0
    matched: int = 0
    # Block types the steps lost at compile time ({"rule", "step", "type"}), reported once.
    dropped: list[dict[str, Any]] = field(default_factory=list)

    @property
    def exhausted(self) -> bool:
        return not self.repeat and self.consumed >= len(self.steps)

    def next_payload(self) -> dict[str, Any] | None:
        if self.exhausted:
            return None
        idx = min(self.consumed, len(self.steps) - 1)
        self.consumed += 1
        self.matched += 1
        return self.payloads[idx]

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "match": self.match, "steps": self.steps, "repeat": self.repeat,
                "matched": self.matched, "consumed": min(self.consumed, len(self.steps)),
                "remaining": None if self.repeat else max(0, len(self.steps) - self.consumed),
                "exhausted": self.exhausted}


def _message_region(message: dict[str, Any]) -> str:
    """Where a message's own text belongs: Converse accepts a `system` role inside
    `messages`, and an OpenAI `function` message is a tool result."""
    role = message.get("role")
    if role == "function":
        return "tool_result"
    return role if role in ("system", "assistant") else "user"


_USER_TURN_ROLES = ("user", "function")


def _last_user_turn(snapshot: dict[str, Any]) -> range:
    """The message indexes of the last user turn: the last user message and the
    messages directly before it that are not the assistant's (a tool result followed by
    a reminder is one turn)."""
    messages = snapshot.get("messages") or []
    end = len(messages)
    while end and not (isinstance(messages[end - 1], dict)
                       and messages[end - 1].get("role") in _USER_TURN_ROLES):
        end -= 1
    start = end
    while start and not (isinstance(messages[start - 1], dict)
                         and messages[start - 1].get("role") == "assistant"):
        start -= 1
    return range(start, end)


_TOOL_CALL_TYPES = ("tool_use", "server_tool_use", "mcp_tool_use")
# Fields of a block that describe it instead of carrying what the app sent.
_SKIPPED_KEYS = ("type", "media_type", "format", "cache_control", "signature",
                 "encrypted_content", "file_data", "bytes")
_BINARY_TYPES = ("base64", "redacted_thinking")


def _is_tool_result(block: Any) -> bool:
    kind = block.get("type") if isinstance(block, dict) else None
    return isinstance(kind, str) and kind.endswith("tool_result")


def _strings(value: Any) -> Iterator[str]:
    """The string values inside a block, in order. Field names, the `_SKIPPED_KEYS`
    fields, `_`-prefixed fields and encoded payloads are left out, so a search meets
    only what the block says."""
    if isinstance(value, str):
        if value:
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        binary = value.get("type") in _BINARY_TYPES or "format" in value
        for key, item in value.items():
            if not (key in _SKIPPED_KEYS or key.startswith("_") or (key == "data" and binary)):
                yield from _strings(item)


def _leaves(value: Any) -> Iterator[str]:
    """Every non-empty string value inside a value, in order. Nothing is skipped."""
    if isinstance(value, str):
        if value:
            yield value
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _leaves(item)


def _structured(value: Any) -> Iterator[str]:
    """A tool input or an input schema: as JSON, then every string value as it is (a
    quote or a newline inside one is escaped in the JSON). Nothing is skipped here: a
    key such as `type` or `format` is an ordinary argument name."""
    if value is not None:
        yield json.dumps(value, ensure_ascii=False)
        yield from _leaves(value)


def _block_texts(region: str, block: Any, wanted: set[str]) -> Iterator[str]:
    """The text of one content block of a message whose own region is given."""
    kind = block.get("type") if isinstance(block, dict) else None
    if kind in _TOOL_CALL_TYPES:
        if "tool_use" in wanted:
            yield from _strings(block.get("name"))
            yield from _structured(block.get("input"))
    elif _is_tool_result(block):
        if "tool_result" in wanted:
            yield from _strings(block.get("content"))
    elif region in wanted:
        yield from _strings(block)


def _message_texts(snapshot: dict[str, Any], wanted: set[str],
                   indexes: Iterable[int] | None = None) -> Iterator[str]:
    messages = snapshot.get("messages") or []
    for i in range(len(messages)) if indexes is None else indexes:
        m = messages[i]
        if not isinstance(m, dict):
            continue
        region, content = _message_region(m), m.get("content")
        for b in content if isinstance(content, list) else [content]:
            yield from _block_texts(region, b, wanted)


def _tool_name(tool: Any) -> str | None:
    """A tool definition's name; a Converse `systemTool` keeps its own wrapper."""
    if not isinstance(tool, dict):
        return None
    inner = tool.get("systemTool")
    name = inner.get("name") if isinstance(inner, dict) else tool.get("name")
    return name if isinstance(name, str) else None


def joined_text(snapshot: dict[str, Any], regions: Iterable[str] = CONVERSATION_REGIONS) -> str:
    """The text of the given regions, in request order, joined by newlines.

    Text is given as it was sent. A tool call is its name, then its input (as JSON and
    as its string values). Any other block (a document, a search result, a thinking
    block, an image) gives its string values, under the region of the message that
    carries it. A tool definition is its name, description and input schema."""
    wanted = set(regions)
    parts: list[str] = []
    if "system" in wanted:
        parts.extend(_strings(snapshot.get("system")))
    parts.extend(_message_texts(snapshot, wanted))
    if "tool_def" in wanted:
        for t in snapshot.get("tools") or []:
            if isinstance(t, dict):
                parts.extend(_strings([_tool_name(t), t.get("description")]))
                parts.extend(_structured(t.get("input_schema")))
    return "\n".join(parts)


def _typed_and_tool_results(message: Any) -> Iterator[str]:
    """What a user-turn message says in its text blocks and in the text of its tool
    results. Attachments are left to `any_text`, and a message of another role inside
    the turn (Converse takes `system` ones) is not user text."""
    if not isinstance(message, dict) or message.get("role") not in _USER_TURN_ROLES:
        return
    content = message.get("content")
    if isinstance(content, str):
        yield content
    for b in content if isinstance(content, list) else []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            yield str(b.get("text", ""))
        elif _is_tool_result(b):
            inner = b.get("content")
            if isinstance(inner, str):
                yield inner
            elif isinstance(inner, list):
                yield from (str(x.get("text", "")) for x in inner
                            if isinstance(x, dict) and x.get("type") == "text")


def last_user_text(snapshot: dict[str, Any], *, last_message_only: bool = False) -> str:
    """The text of the last user turn (typed text and tool results), joined by newlines;
    `last_message_only` keeps to the final message of that turn."""
    messages = snapshot.get("messages") or []
    turn = _last_user_turn(snapshot)
    return "\n".join(text for i in (turn[-1:] if last_message_only else turn)
                     for text in _typed_and_tool_results(messages[i]))


def last_tool_result_text(snapshot: dict[str, Any]) -> str:
    """The tool results of the last user turn, joined by newlines."""
    return "\n".join(_message_texts(snapshot, {"tool_result"}, _last_user_turn(snapshot)))


_REGEX_SOURCES = {"last_user_text": last_user_text, "tool_result_text": last_tool_result_text,
                  "system_text": lambda s: joined_text(s, ("system",)), "any_text": joined_text}


def has_tool_result(snapshot: dict[str, Any]) -> bool:
    """The last user turn carries a tool result (an empty one counts)."""
    messages = snapshot.get("messages") or []
    for i in _last_user_turn(snapshot):
        m = messages[i]
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(m, dict) and m.get("role") == "function":
            return True
        if isinstance(content, list) and any(_is_tool_result(b) for b in content):
            return True
    return False


def tool_names(snapshot: dict[str, Any]) -> set[str]:
    """The names of the tools a request offered."""
    return {name for name in map(_tool_name, snapshot.get("tools") or []) if name}


def rule_matches(match: dict[str, Any], snapshot: dict[str, Any]) -> bool:
    """Every key present in `match` must hold; an empty match matches everything."""
    if "provider" in match and snapshot.get("provider") != match["provider"]:
        return False
    if "model" in match and not fnmatch.fnmatchcase(str(snapshot.get("model") or ""), match["model"]):
        return False
    if "tools" in match and not set(match["tools"]) <= tool_names(snapshot):
        return False
    if "has_tool_result" in match and has_tool_result(snapshot) != bool(match["has_tool_result"]):
        return False
    for key in _REGEX_KEYS:
        if key in match and not re.search(match[key], _REGEX_SOURCES[key](snapshot)):
            return False
    if "turn" in match and snapshot.get("turn") != match["turn"]:
        return False
    if "stream" in match and bool(snapshot.get("stream")) != bool(match["stream"]):
        return False
    return True


def validate_match(match: Any) -> str | None:
    """Shape check for a rule's `match` (returns an error message or None)."""
    if not isinstance(match, dict):
        return "match must be an object"
    unknown = sorted(k for k in match if k not in _MATCH_KEYS)
    if unknown:
        return f"match: unknown key(s) {unknown}; allowed: {list(_MATCH_KEYS)}"
    if "provider" in match and match["provider"] not in ("anthropic", "bedrock", "openai"):
        return "match.provider must be anthropic, bedrock or openai"
    if "model" in match and not isinstance(match["model"], str):
        return "match.model must be a glob string"
    if "tools" in match and not (isinstance(match["tools"], list)
                                 and all(isinstance(t, str) and t for t in match["tools"])):
        return "match.tools must be a list of tool names"
    for key in _REGEX_KEYS:
        if key in match:
            if not isinstance(match[key], str):
                return f"match.{key} must be a regex string"
            try:
                re.compile(match[key])
            except re.error as e:
                return f"match.{key}: invalid regex ({e})"
    if "turn" in match and (type(match["turn"]) is not int or match["turn"] < 1):
        return "match.turn must be a positive integer"
    for key in ("has_tool_result", "stream"):
        if key in match and not isinstance(match[key], bool):
            return f"match.{key} must be a boolean"
    return None


def validate_latency(obj: dict[str, Any], where: str = "") -> str | None:
    for key in LATENCY_KEYS:
        v = obj.get(key)
        if v is not None and (type(v) is not int or v < 0 or v > 600_000):
            return f"{where}{key} must be an integer number of milliseconds in [0, 600000]"
    return None


class Harness:
    def __init__(self) -> None:
        self.config = Config()
        self.rules: list[Rule] = []
        # Prompt-management fixtures: prompt ARN -> {system?, messages?, tools?} template.
        self.prompts: dict[str, dict[str, Any]] = {}
        self.clock_offset: float = 0.0
        self._rng = random.Random()
        # [timestamp, input_tokens, output_tokens, counts_as_request] per record in the
        # sliding window: an admission (input charged at arrival) or an output-only record
        # (output charged when the answer is produced).
        self._window: list[list[float]] = []

    # ── lifecycle ──

    def reset(self) -> None:
        """What `/_control/clear` resets: scenario state, not server configuration."""
        self.rules.clear()
        self.prompts.clear()
        self.clock_offset = 0.0
        self._window.clear()
        if self.config.seed is not None:
            self._rng.seed(self.config.seed)

    def reseed(self) -> None:
        self._rng = random.Random(self.config.seed)

    def now(self) -> float:
        """The fake clock: wall time plus whatever `/_control/clock/advance` added."""
        return time.time() + self.clock_offset

    # ── rules ──

    def set_rules(self, rules: list[Rule]) -> None:
        self.rules = list(rules)

    def add_rules(self, rules: list[Rule]) -> None:
        self.rules.extend(rules)

    def decide(self, snapshot: dict[str, Any]) -> tuple[Rule | None, dict[str, Any] | None]:
        """The first live rule whose match holds answers the request: (rule, payload) —
        or (None, None) when none matches."""
        for rule in self.rules:
            if rule.exhausted or not rule_matches(rule.match, snapshot):
                continue
            payload = rule.next_payload()
            if payload is not None:
                return rule, payload
        return None, None

    # ── latency ──

    def latency_for(self, *sources: dict[str, Any] | None) -> dict[str, int]:
        """Merge latency fields: later sources override earlier ones; config defaults
        underneath; `jitter_ms` becomes a seeded random addition to `delay_ms`."""
        merged: dict[str, int] = {k: v for k, v in self.config.latency.items() if k in LATENCY_KEYS}
        for src in sources:
            if not src:
                continue
            for k in LATENCY_KEYS:
                if src.get(k) is not None:
                    merged[k] = int(src[k])
        jitter = int(merged.pop("jitter_ms", 0) or 0)
        out = {k: int(merged.get(k, 0) or 0) for k in ("delay_ms", "ttfb_ms", "chunk_delay_ms")}
        if jitter:
            out["delay_ms"] += self._rng.randint(0, jitter)
        return out

    # ── rate limit ──

    def _prune_window(self, now: float) -> None:
        cutoff = now - 60.0
        while self._window and self._window[0][0] < cutoff:
            self._window.pop(0)

    def _usage(self) -> tuple[int, int, int]:
        """(requests, input tokens, output tokens) currently in the window."""
        return (int(sum(w[3] for w in self._window)),
                int(sum(w[1] for w in self._window)),
                int(sum(w[2] for w in self._window)))

    def _seconds_until(self, now: float, need: Any) -> float:
        """Seconds until enough of the oldest records have left the window for `need(
        requests_left, input_left, output_left)` to hold: 0 when it already does, the
        full minute when even an empty window would not (a request larger than the whole
        budget)."""
        req, inp, out = self._usage()
        if need(req, inp, out):
            return 0.0
        for rec in self._window:
            req -= int(rec[3])
            inp -= int(rec[1])
            out -= int(rec[2])
            if need(req, inp, out):
                return max(0.0, rec[0] + 60.0 - now)
        return 60.0

    def throttle(self, snapshot: dict[str, Any], now: float) -> dict[str, Any] | None:
        """Return the 429 payload when admitting this request would exceed the configured
        per-minute budget, else record it in the window and return None. A refused
        request consumes no budget (as with the real limiters), so `retry-after` — the
        time until enough admitted records leave the window — is achievable for any
        request that fits the budget at all. Input tokens are the request's total
        (cached prefixes included: admission runs before the cache is consulted)."""
        rl = self.config.rate_limit
        if not rl:
            return None
        self._prune_window(now)
        input_tokens = int(snapshot.get("input_tokens_total") or 0)
        requests, itpm, otpm = self._usage()
        rpm_l, itpm_l, otpm_l = rl.get("rpm"), rl.get("itpm"), rl.get("otpm")
        over: list[tuple[str, int, int]] = []  # (dimension, limit, current)
        if rpm_l is not None and requests + 1 > rpm_l:
            over.append(("requests", rpm_l, requests))
        if itpm_l is not None and itpm + input_tokens > itpm_l:
            over.append(("input-tokens", itpm_l, itpm))
        if otpm_l is not None and otpm > otpm_l:
            over.append(("output-tokens", otpm_l, otpm))
        if not over:
            self._window.append([now, float(input_tokens), 0.0, 1.0])
            return None
        wait = self._seconds_until(now, lambda r, i, o: (
            (rpm_l is None or r + 1 <= rpm_l) and (itpm_l is None or i + input_tokens <= itpm_l)
            and (otpm_l is None or o <= otpm_l)))
        retry_after = max(1, math.ceil(wait))
        oldest_leaves = max(0.0, self._window[0][0] + 60.0 - now) if self._window else 0.0
        over_dims = {dim for dim, _lim, _cur in over}
        dims = {
            "requests": (rpm_l, requests, lambda r, i, o: r + 1 <= (rpm_l or 0)),
            "input-tokens": (itpm_l, itpm, lambda r, i, o: i + input_tokens <= (itpm_l or 0)),
            "output-tokens": (otpm_l, otpm, lambda r, i, o: o <= (otpm_l or 0)),
        }
        quotas = {}
        for dim, (lim, cur, need) in dims.items():
            if lim is None:
                continue
            # An exhausted dimension resets when it can admit this request again; the
            # others when their oldest consumption leaves the window.
            reset_in = (max(1, math.ceil(self._seconds_until(now, need))) if dim in over_dims
                        else math.ceil(oldest_leaves))
            quotas[dim] = {"limit": lim, "remaining": max(0, lim - cur), "reset_in": reset_in,
                           "over": dim in over_dims}
        return {
            "status": 429, "type": "rate_limit_error",
            # `code` is what the OpenAI envelope carries for this case; the Anthropic and
            # Bedrock encoders ignore it.
            "code": "rate_limit_exceeded",
            "message": "puppetllm rate limit: " + ", ".join(
                f"{dim} {cur}/{lim} per minute" for dim, lim, cur in over),
            "headers": {"retry-after": str(retry_after),
                        **_ratelimit_headers(snapshot.get("provider"), quotas, now)},
            # A limiter's answer is immediate: no configured latency applies to it.
            "_latency": _NO_LATENCY,
        }

    def note_output(self, output_tokens: int, now: float) -> None:
        """Charge a finished request's output tokens to the window (for `otpm`) at the
        time they were produced — an output-only record, not a request."""
        if self.config.rate_limit and output_tokens > 0:
            self._prune_window(now)
            self._window.append([now, 0.0, float(output_tokens), 0.0])

    def rate_limit_snapshot(self, now: float) -> dict[str, Any] | None:
        rl = self.config.rate_limit
        if not rl:
            return None
        self._prune_window(now)
        requests, itpm, otpm = self._usage()
        return {**rl, "window_requests": requests, "window_input_tokens": itpm,
                "window_output_tokens": otpm}


# Latency settings that switch every delay off (immediate answers such as a limiter's 429
# or a timeout error, which no configured default should slow down).
_NO_LATENCY: dict[str, int] = {"delay_ms": 0, "ttfb_ms": 0, "chunk_delay_ms": 0, "jitter_ms": 0}


def _ratelimit_headers(provider: Any, quotas: dict[str, dict[str, Any]],
                       now: float) -> dict[str, str]:
    """The quota headers each vendor attaches, per configured dimension, so backoff code
    that reads them can be exercised (Bedrock exposes none). `quotas` maps
    requests / input-tokens / output-tokens → {limit, remaining, reset_in, over}."""
    out: dict[str, str] = {}

    def iso(seconds: int) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + seconds))

    token_dims = [quotas[d] for d in ("input-tokens", "output-tokens") if d in quotas]
    if provider == "anthropic":
        for dim, q in quotas.items():
            out[f"anthropic-ratelimit-{dim}-limit"] = str(q["limit"])
            out[f"anthropic-ratelimit-{dim}-remaining"] = str(q["remaining"])
            out[f"anthropic-ratelimit-{dim}-reset"] = iso(q["reset_in"])
        if token_dims:
            # The combined token quota the real API reports next to the split ones.
            out["anthropic-ratelimit-tokens-limit"] = str(sum(q["limit"] for q in token_dims))
            out["anthropic-ratelimit-tokens-remaining"] = str(sum(q["remaining"] for q in token_dims))
            out["anthropic-ratelimit-tokens-reset"] = iso(max(q["reset_in"] for q in token_dims))
    elif provider == "openai":
        if "requests" in quotas:
            q = quotas["requests"]
            out["x-ratelimit-limit-requests"] = str(q["limit"])
            out["x-ratelimit-remaining-requests"] = str(q["remaining"])
            out["x-ratelimit-reset-requests"] = f'{q["reset_in"]}s'
        if token_dims:
            # One token quota on this wire: the one that refused the request, else input.
            q = next((q for q in token_dims if q["over"]), token_dims[0])
            out["x-ratelimit-limit-tokens"] = str(q["limit"])
            out["x-ratelimit-remaining-tokens"] = str(q["remaining"])
            out["x-ratelimit-reset-tokens"] = f'{q["reset_in"]}s'
    return out


def new_rule_id() -> str:
    return f"rule_{uuid.uuid4().hex[:8]}"
