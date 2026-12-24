"""Test-side helpers: a client for the control plane and an in-process server.

    from puppetllm.testing import serve

    with serve() as puppet:                       # uvicorn on a free localhost port
        client = anthropic.Anthropic(base_url=puppet.url, api_key="test")
        puppet.expect(tools=["get_weather"]).respond(
            content=[{"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                      "input": {"city": "Tokyo"}}])
        puppet.expect(has_tool_result=True).respond(text="It is sunny.")
        ...run the app under test...
        puppet.assert_consumed()
        puppet.assert_sent(model="claude-*", contains="Tokyo")

`Puppet(url)` alone talks to a server started elsewhere (docker compose, `puppetllm serve`).
Every method raises `PuppetError` on a non-2xx control response. Only `httpx` (already a
server dependency) is needed; the pytest fixture lives in `puppetllm.pytest_plugin`.
"""

from __future__ import annotations

import contextlib
import fnmatch
import re
import secrets
import socket
import threading
import time
import warnings
from typing import Any, Iterable, Iterator

import httpx

from .harness import LATENCY_KEYS, REGIONS, joined_text, tool_names


class PuppetError(RuntimeError):
    """A control call was refused (the server's error message is the text; `status` is
    the HTTP status)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class PuppetAssertionError(AssertionError):
    """An `assert_*` helper found the recorded traffic did not match."""


def _pick(kw: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: kw.pop(k) for k in tuple(kw) if k in keys}


class Expectation:
    """A rule under construction: `puppet.expect(...)` then `.respond(...)` / `.error(...)`
    (chain several to script a sequence; `.repeat()` makes the last step permanent).
    Each call re-posts the rule in place; steps already consumed stay consumed, so a rule
    may be extended after traffic."""

    def __init__(self, puppet: "Puppet", match: dict[str, Any], rule_id: str | None) -> None:
        self._puppet = puppet
        self._match = match
        self._id = rule_id
        self._steps: list[dict[str, Any]] = []
        self._repeat = False

    def respond(self, text: str | None = None, *, content: list[dict[str, Any]] | None = None,
                stop_reason: str | None = None, usage: dict[str, Any] | None = None,
                choices: list[dict[str, Any]] | None = None,
                logprobs: list[dict[str, Any]] | None = None,
                provider_response: dict[str, Any] | None = None,
                **latency: int) -> "Expectation":
        body: dict[str, Any] = {}
        if content is not None:
            body["content"] = content
        elif text is not None:
            body["text"] = text
        elif not choices:
            body["content"] = []
        for k, v in (("stop_reason", stop_reason), ("usage", usage), ("choices", choices),
                     ("logprobs", logprobs), ("provider_response", provider_response)):
            if v is not None:
                body[k] = v
        return self._add({"respond": body, **_latency_only(latency)})

    def error(self, status: int = 500, *, type: str | None = None, message: str | None = None,
              headers: dict[str, str] | None = None, after_events: int | None = None,
              after_blocks: int | None = None,
              content: list[dict[str, Any]] | None = None, **latency: int) -> "Expectation":
        body: dict[str, Any] = {"status": status}
        if type is not None:
            body["type"] = type
        if message is not None:
            body["message"] = message
        if headers is not None:
            body["headers"] = headers
        if after_events is not None:
            body["after_events"] = after_events
        if after_blocks is not None:
            body["after_blocks"] = after_blocks
        if content is not None:
            body["content"] = content
        return self._add({"error": body, **_latency_only(latency)})

    def repeat(self) -> "Expectation":
        self._repeat = True
        return self._sync()

    def _add(self, step: dict[str, Any]) -> "Expectation":
        self._steps.append(step)
        return self._sync()

    def _sync(self) -> "Expectation":
        """(Re)post the rule so each chained call takes effect immediately; a re-post
        keeps the rule's place in the order. Nothing is posted until the first step
        exists (so `.repeat()` may come first)."""
        if not self._steps:
            return self
        rule = {"match": self._match, "steps": self._steps, "repeat": self._repeat}
        if self._id is None:
            out = self._puppet._post("/_control/rules", rule)
            self._id = out["rules"][-1]["id"]
        else:
            self._puppet._put(f"/_control/rules/{self._id}", rule)
        return self

    @property
    def id(self) -> str | None:
        return self._id


def _latency_only(kw: dict[str, Any]) -> dict[str, Any]:
    bad = sorted(k for k in kw if k not in LATENCY_KEYS)
    if bad:
        raise TypeError(f"unknown keyword(s) {bad}; latency keys are {list(LATENCY_KEYS)}")
    return dict(kw)


class Puppet:
    """Client for a running puppetllm server's control plane."""

    def __init__(self, url: str = "http://127.0.0.1:8765", *, timeout: float = 30.0) -> None:
        self.url = url.rstrip("/")
        self._http = httpx.Client(base_url=self.url, timeout=timeout)

    # ── transport ──

    def _check_status(self, r: httpx.Response) -> None:
        if r.status_code >= 400:
            try:
                detail = r.json().get("error", r.text)
            except ValueError:
                detail = r.text
            raise PuppetError(f"{r.request.method} {r.request.url.path} -> {r.status_code}: {detail}",
                              status=r.status_code)

    def _check(self, r: httpx.Response) -> Any:
        self._check_status(r)
        return r.json()

    def _get(self, path: str, **params: Any) -> Any:
        return self._check(self._http.get(path, params=params or None))

    def _post(self, path: str, body: Any = None) -> Any:
        return self._check(self._http.post(path, json=body if body is not None else {}))

    def _put(self, path: str, body: Any) -> Any:
        return self._check(self._http.put(path, json=body))

    def _delete(self, path: str) -> Any:
        return self._check(self._http.delete(path))

    def close(self) -> None:
        self._http.close()

    # ── liveness ──

    def wait_ready(self, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        last: Exception | None = None
        while time.monotonic() < deadline:
            try:
                if self._http.get("/_control/health", timeout=2.0).status_code == 200:
                    return
            except httpx.HTTPError as e:
                last = e
            time.sleep(0.05)
        raise PuppetError(f"server at {self.url} not ready after {timeout}s ({last})")

    def health(self) -> dict[str, Any]:
        return self._get("/_control/health")

    # ── the interactive surface ──

    def pending(self, *, summary: bool = False,
                fields: list[str] | None = None) -> list[dict[str, Any]]:
        """The live pendings; `summary=True` returns the short request view, `fields`
        keeps only those snapshot keys (plus `pending_id`)."""
        params: dict[str, Any] = {}
        if summary:
            params["summary"] = 1
        elif fields:
            params["fields"] = ",".join(fields)
        return self._get("/_control/pending", **params)["pending"]

    def wait_pending(self, timeout: float = 30.0) -> dict[str, Any]:
        """Block until a request is pending; returns its snapshot (`pending_id` inside)."""
        # The long-poll must outlive the client's default read timeout.
        out = self._check(self._http.get("/_control/wait_for_pending", params={"timeout": timeout},
                                         timeout=httpx.Timeout(timeout + 5.0)))
        if not out.get("has_pending"):
            raise PuppetError(f"no request arrived within {timeout}s")
        return out["request"]

    def respond(self, text: str | None = None, *, content: list[dict[str, Any]] | None = None,
                pending_id: str | None = None, custom_id: str | None = None,
                batch_id: str | None = None, **extra: Any) -> None:
        """Answer a pending (`/_control/respond`). `extra` takes stop_reason / usage /
        the latency keys."""
        body: dict[str, Any] = dict(extra)
        if content is not None:
            body["content"] = content
        elif text is not None:
            body["text"] = text
        elif not body.get("choices"):
            body["content"] = []
        for k, v in (("pending_id", pending_id), ("custom_id", custom_id), ("batch_id", batch_id)):
            if v is not None:
                body[k] = v
        self._post("/_control/respond", body)

    def prompts(self, templates: dict[str, dict[str, Any]] | None = None, *,
                replace: bool = False) -> dict[str, dict[str, Any]]:
        """Prompt-management fixtures (`/_control/prompts`): with `templates`, add them
        (or replace the whole set with `replace=True`); always returns the current set."""
        if templates is not None:
            if replace:
                self._put("/_control/prompts", {"prompts": templates})
            else:
                self._post("/_control/prompts", {"prompts": templates})
        return self._get("/_control/prompts")["prompts"]

    def respond_all(self, text: str | None = None, *, content: list[dict[str, Any]] | None = None,
                    **extra: Any) -> list[str]:
        """The same answer for every live pending (`/_control/respond_all`); returns the
        pending ids it answered."""
        body: dict[str, Any] = dict(extra)
        if content is not None:
            body["content"] = content
        elif text is not None:
            body["text"] = text
        else:
            body["content"] = []
        return self._post("/_control/respond_all", body)["pending_ids"]

    def respond_many(self, responses: list[dict[str, Any]]) -> None:
        """Several answers at once, each item a `respond` body with its own target
        (`{"responses": [...]}`): all are validated before any is applied."""
        self._post("/_control/respond", {"responses": responses})

    def error(self, status: int = 500, *, pending_id: str | None = None, **extra: Any) -> None:
        """Fail a pending (`/_control/error`); `extra` takes type / message / headers /
        after_events / content / the latency keys."""
        body = {"status": status, **extra}
        if pending_id is not None:
            body["pending_id"] = pending_id
        self._post("/_control/error", body)

    # ── scenario rules ──

    def expect(self, *, id: str | None = None, provider: str | None = None,
               model: str | None = None, tools: list[str] | None = None,
               has_tool_result: bool | None = None, last_user_text: str | None = None,
               tool_result_text: str | None = None, system_text: str | None = None,
               any_text: str | None = None, turn: int | None = None,
               stream: bool | None = None) -> Expectation:
        """Start a rule: the keyword arguments are the match (all omitted = any request).
        The `*_text` arguments are regexes."""
        match = {k: v for k, v in (("provider", provider), ("model", model), ("tools", tools),
                                   ("has_tool_result", has_tool_result),
                                   ("last_user_text", last_user_text),
                                   ("tool_result_text", tool_result_text),
                                   ("system_text", system_text), ("any_text", any_text),
                                   ("turn", turn), ("stream", stream)) if v is not None}
        return Expectation(self, match, id)

    def rules(self) -> dict[str, Any]:
        return self._get("/_control/rules")

    def set_rules(self, rules: list[dict[str, Any]]) -> dict[str, Any]:
        return self._put("/_control/rules", {"rules": rules})

    def add_rules(self, rules: list[dict[str, Any]]) -> dict[str, Any]:
        return self._post("/_control/rules", {"rules": rules})

    def clear_rules(self) -> None:
        self._delete("/_control/rules")

    # ── configuration / clock ──

    def strict_blocks(self, enabled: bool = True) -> None:
        """Refuse (400) injected block types the server does not model instead of dropping
        them — `config.strict_blocks`."""
        self.config(strict_blocks=enabled)

    def config(self, **changes: Any) -> dict[str, Any]:
        """No arguments: read. With arguments: change those keys (see `/_control/config`)."""
        if changes:
            return self._post("/_control/config", changes)["config"]
        return self._get("/_control/config")["config"]

    def advance_clock(self, seconds: float) -> float:
        return self._post("/_control/clock/advance", {"seconds": seconds})["clock_offset_seconds"]

    # ── observation ──

    def history(self, *, since_turn: int | None = None, provider: str | None = None,
                model: str | None = None, limit: int | None = None,
                cursor: int | None = None) -> list[dict[str, Any]]:
        """Recorded exchanges, optionally filtered (`model` is a glob) and limited; the
        first page only — `history_page` returns the envelope with `next_cursor`."""
        return self.history_page(since_turn=since_turn, provider=provider, model=model,
                                 limit=limit, cursor=cursor)["history"]

    def history_page(self, *, since_turn: int | None = None, provider: str | None = None,
                     model: str | None = None, limit: int | None = None,
                     cursor: int | None = None) -> dict[str, Any]:
        """One page of `/_control/history`: `{turn_count, history, count, has_more,
        next_cursor}`; pass `next_cursor` back as `cursor` for the next page."""
        params = {k: v for k, v in (("since_turn", since_turn), ("provider", provider),
                                    ("model", model), ("limit", limit), ("cursor", cursor))
                  if v is not None}
        return self._get("/_control/history", **params)

    def history_entry(self, turn: int) -> dict[str, Any]:
        return self._get(f"/_control/history/{turn}")

    def metrics(self) -> str:
        """The Prometheus text exposition of `/_control/metrics`."""
        r = self._http.get("/_control/metrics")
        self._check_status(r)
        return r.text

    def stats(self) -> dict[str, Any]:
        return self._get("/_control/stats")

    def cache(self) -> dict[str, Any]:
        return self._get("/_control/cache")

    def clear(self, *, config: bool = False) -> None:
        """Drop pendings, history, cache, batches, rules and the clock offset. The
        configuration stays unless `config=True` restores its defaults too."""
        self._post("/_control/clear", {"config": True} if config else None)

    def baseline(self) -> dict[str, Any]:
        """The configuration and rules as they are now (`{"config", "rules"}`), in the
        form `reset()` re-applies — take it once the server has started to preserve what
        the environment / a `--config` file set up."""
        out: dict[str, Any] = {"config": self.config(),
                               "rules": [{k: r[k] for k in ("id", "match", "steps", "repeat")}
                                         for r in self.rules()["rules"]]}
        try:
            prompts = self.prompts()
        except PuppetError as e:  # an older server without /_control/prompts
            if e.status != 404:
                raise
            prompts = {}
        if prompts:
            out["prompts"] = prompts
        return out

    def reset(self, baseline: dict[str, Any] | None = None) -> None:
        """`clear()` plus the configuration and rules set back to `baseline` (a
        `baseline()` result; a bare `config()` result is accepted too) — or to the
        defaults, with no rules, when None."""
        self.clear(config=True)
        if not baseline:
            return
        if "config" in baseline or "rules" in baseline or "prompts" in baseline:
            if baseline.get("config"):
                self.config(**baseline["config"])
            if baseline.get("rules"):
                self.set_rules(baseline["rules"])
            if baseline.get("prompts"):
                self.prompts(baseline["prompts"], replace=True)
        else:
            self.config(**baseline)

    # ── assertions ──

    def sent(self, *, provider: str | None = None, model: str | None = None,
             tool: str | None = None, contains: str | None = None, regex: str | None = None,
             where: str | Iterable[str] | None = None,
             stream: bool | None = None) -> list[dict[str, Any]]:
        """History entries whose request matches every given filter (`model` is a glob,
        `tool` a tool name the request offered, `contains` a substring and `regex` a
        pattern of the request's text).

        `where` limits `contains` / `regex` to regions of the request: one of, or several
        of, system / user / assistant / tool_use / tool_result / tool_def. Without it every
        region is searched.

        Only recorded requests are seen, as the server normalized them: one still pending
        or still being answered, or dropped because its client gave up waiting, is not
        in the history (`assert_no_pending` covers the pending ones)."""
        regions = _regions(where)
        if where is not None and contains is None and regex is None:
            raise ValueError("where needs contains or regex")
        try:
            pattern = re.compile(regex) if regex is not None else None
        except re.error as e:
            raise ValueError(f"regex: invalid pattern ({e})") from None
        out = []
        for e in self.history():
            req = e.get("request") or {}
            if provider is not None and e.get("provider") != provider:
                continue
            if model is not None and not fnmatch.fnmatchcase(str(e.get("model") or ""), model):
                continue
            if stream is not None and bool(req.get("stream")) != stream:
                continue
            if tool is not None and tool not in tool_names(req):
                continue
            if contains is not None or pattern is not None:
                text = joined_text(req, regions)
                if contains is not None and contains not in text:
                    continue
                if pattern is not None and not pattern.search(text):
                    continue
            out.append(e)
        return out

    def assert_sent(self, *, count: int | None = None, **filters: Any) -> list[dict[str, Any]]:
        """At least one (or exactly `count`) recorded request matches the filters."""
        found = self.sent(**filters)
        if count is None and not found:
            raise PuppetAssertionError(f"no recorded request matches {filters}")
        if count is not None and len(found) != count:
            raise PuppetAssertionError(
                f"{len(found)} recorded request(s) match {filters}, expected {count}")
        return found

    def assert_not_sent(self, **filters: Any) -> None:
        found = self.sent(**filters)
        if found:
            turns = [e.get("turn") for e in found]
            raise PuppetAssertionError(
                f"{len(found)} recorded request(s) match {filters} (turn {turns})")

    def canary(self, label: str = "") -> str:
        """A fresh marker to plant in test data, so a later `assert_not_sent(contains=...)`
        shows whether that data reached the model. Unique per call; nothing is stored."""
        return "-".join(p for p in ("PUPPET-CANARY", label, secrets.token_hex(6)) if p)

    def assert_budget(self, *, requests: int | None = None, input_tokens: int | None = None,
                      output_tokens: int | None = None, usd: float | None = None,
                      since_turn: int | None = None) -> dict[str, Any]:
        """The recorded requests stayed within every given limit; returns the totals.

        `requests` counts every request, including the ones answered with an injected
        error (a retry is a request). `input_tokens` includes cache writes and reads.
        `usd` is this server's estimate. `since_turn` counts only later turns."""
        spent: dict[str, Any] = {"requests": 0, "input_tokens": 0, "output_tokens": 0,
                                 "usd": 0.0}
        for e in self.history(since_turn=since_turn):
            usage = e.get("usage") or {}
            spent["requests"] += 1
            spent["input_tokens"] += sum(int(usage.get(k) or 0) for k in (
                "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            spent["output_tokens"] += int(usage.get("output_tokens") or 0)
            spent["usd"] += float((e.get("cost") or {}).get("total_usd") or 0.0)
        limits = {"requests": requests, "input_tokens": input_tokens,
                  "output_tokens": output_tokens, "usd": usd}
        spent["usd"] = round(spent["usd"], 6)  # the per-request costs carry six decimals
        over = [f"{k} {spent[k]} > {limit}" for k, limit in limits.items()
                if limit is not None and spent[k] > limit]
        if over:
            raise PuppetAssertionError("over budget: " + ", ".join(over))
        return spent

    def assert_consumed(self) -> None:
        """Every rule with a finite step list was used up (nothing the test scripted went
        unasked)."""
        view = self.rules()
        if not view["all_consumed"]:
            raise PuppetAssertionError(f"rules with unconsumed steps: {view['unconsumed']}")

    def assert_no_pending(self) -> None:
        left = self.pending()
        if left:
            raise PuppetAssertionError(
                f"{len(left)} request(s) still pending: {[p['pending_id'] for p in left]}")

    def __enter__(self) -> "Puppet":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _regions(where: str | Iterable[str] | None) -> tuple[str, ...]:
    if where is None:
        return REGIONS
    regions = (where,) if isinstance(where, str) else tuple(where)
    unknown = [r for r in regions if r not in REGIONS]
    if unknown or not regions:
        raise ValueError(f"where: expected one or more of {list(REGIONS)}, got {where!r}")
    return regions


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class ServerHandle(Puppet):
    """A `Puppet` bound to the in-process server that `serve()` started."""

    def __init__(self, url: str, server: Any, thread: threading.Thread) -> None:
        super().__init__(url)
        self._server = server
        self._thread = thread
        # What the server started with (set by serve()); the pytest fixture resets to it.
        self.startup_baseline: dict[str, Any] = {}

    def stop(self, timeout: float = 10.0) -> None:
        # Release the pendings still waiting (their handlers return at once), then stop
        # the server thread; a long-poll still open ends with the graceful-shutdown timeout.
        try:
            self.clear()
        except Exception:
            pass
        self._server.should_exit = True
        self._thread.join(timeout)
        if self._thread.is_alive():
            warnings.warn("puppetllm server thread did not stop within "
                          f"{timeout}s; it keeps running in the background", RuntimeWarning)
        self.close()


@contextlib.contextmanager
def serve(*, host: str = "127.0.0.1", port: int | None = None,
          config: dict[str, Any] | None = None, rules: list[dict[str, Any]] | None = None,
          ready_timeout: float = 15.0) -> Iterator[ServerHandle]:
    """Run the fake server on a background thread for the duration of the block.

    The server is the module-global app, so one process hosts one server at a time
    (parallel test workers each get their own process and port). `config` / `rules` are
    applied before the first request; the configuration persists across serve() calls in
    one process (use `handle.reset()` for a clean slate)."""
    import uvicorn

    from . import fake_server as fs

    port = port or free_port(host)
    server = uvicorn.Server(uvicorn.Config(fs.app, host=host, port=port, log_level="warning",
                                           timeout_graceful_shutdown=5))
    thread = threading.Thread(target=server.run, name="puppetllm-server", daemon=True)
    thread.start()
    handle = ServerHandle(f"http://{host}:{port}", server, thread)
    try:
        handle.wait_ready(ready_timeout)
        # The app is module-global: drop state left by an earlier serve() in this process
        # while keeping the configuration and the rules the environment / a `--config`
        # file set up (or an earlier `config(...)`); `config=` / `rules=` layer on top.
        handle.reset(handle.baseline())
        if config:
            handle.config(**config)
        if rules is not None:
            handle.set_rules(rules)
        # What this server starts with, `config=` / `rules=` included: the pytest fixture
        # resets to it around every test.
        handle.startup_baseline = handle.baseline()
        yield handle
    finally:
        handle.stop()
