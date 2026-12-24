"""Typed request bodies of the `/_control/*` endpoints.

The handlers themselves keep their hand-written validation (and their `{"error": ...}`
400s, which existing harnesses depend on); these models are the published contract —
they fill the request-body schemas in `/openapi.json`, so generated clients and `/docs`
show real fields. Nested models are registered under `components.schemas`
(`COMPONENT_SCHEMAS`, merged into the document by `fake_server`).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContentBlock(BaseModel):
    """A canonical content block (`text` / `tool_use` / `thinking` / `redacted_thinking`)."""
    model_config = ConfigDict(extra="allow")
    type: str


class Usage(BaseModel):
    """A usage override: at least one key (null token counts are treated as unset)."""
    model_config = ConfigDict(extra="allow")
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cache_creation_input_tokens: int | None = Field(default=None, ge=0)
    cache_read_input_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _not_empty(self) -> "Usage":
        if not self.model_dump(exclude_none=True):
            raise ValueError("usage must carry at least one key")
        return self


class Latency(BaseModel):
    """Milliseconds. `delay_ms` before the answer; `ttfb_ms` before the first stream
    frame; `chunk_delay_ms` between frames; `jitter_ms` a seeded random addition."""
    delay_ms: int | None = Field(default=None, ge=0, le=600_000)
    ttfb_ms: int | None = Field(default=None, ge=0, le=600_000)
    chunk_delay_ms: int | None = Field(default=None, ge=0, le=600_000)
    jitter_ms: int | None = Field(default=None, ge=0, le=600_000)


class Translation(BaseModel):
    """What the relay could not express for its upstream."""
    model_config = ConfigDict(extra="forbid")
    dropped_fields: list[str] | None = None


class Provenance(BaseModel):
    """What a relay knew about the upstream call, recorded with the history entry."""
    model_config = ConfigDict(extra="forbid")
    upstream_provider: str | None = None
    upstream_model: str | None = None
    usage_source: str | None = Field(default=None, description="e.g. upstream / estimate")
    pricing_model: str | None = Field(default=None, description="price the cost with this model")
    translation: Translation | None = None


class TopLogprob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str
    logprob: float = Field(le=0, allow_inf_nan=False)


class LogprobEntry(TopLogprob):
    """One token of an OpenAI `logprobs` fixture."""
    top_logprobs: list[TopLogprob] | None = None


class Choice(BaseModel):
    """One of the `n` answers of an OpenAI request (`choices` on a respond body)."""
    model_config = ConfigDict(extra="forbid")
    text: str | None = None
    content: list[ContentBlock] = Field(default_factory=list)
    stop_reason: str | None = None
    logprobs: list[LogprobEntry] | None = None


class TraceExtras(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace: dict[str, Any] | None = Field(
        default=None, description="Converse `trace` (guardrail / promptRouter) or InvokeModel `amazon-bedrock-trace` (guardrail), verbatim")


class ProviderResponse(BaseModel):
    """Response extras one wire format carries and the canonical answer has no field for."""
    model_config = ConfigDict(extra="forbid")
    converse: TraceExtras | None = None
    invoke: TraceExtras | None = None


class Target(BaseModel):
    """Which pending an injection addresses (omit all when exactly one is pending)."""
    pending_id: str | None = None
    custom_id: str | None = None
    batch_id: str | None = None


class RespondBody(Target, Latency):
    text: str | None = Field(default=None, description="shorthand for a single text block")
    content: list[ContentBlock] = Field(default_factory=list)
    stop_reason: str | None = None
    stop_sequence: str | None = None
    stop_details: dict[str, Any] | None = None
    usage: Usage | None = None
    provenance: Provenance | None = None
    choices: list[Choice] | None = Field(
        default=None, description="OpenAI n > 1: one answer per choice (the first stands for `content`)")
    logprobs: list[LogprobEntry] | None = Field(
        default=None, description="OpenAI logprobs fixture for the text answer")
    provider_response: ProviderResponse | None = None
    responses: list[dict[str, Any]] | None = Field(
        default=None, description="bulk form: a list of respond bodies, each with its own target")


class AutoBody(Target, Latency):
    text: str = "(empty)"


class ErrorBody(Target, Latency):
    status: int = Field(default=500, ge=100, le=599)
    type: str | None = None
    message: str = "fake_server injected error"
    code: str | None = None
    param: str | None = None
    headers: dict[str, str | int | float] | None = None
    after_events: int | None = Field(default=None, ge=0)
    after_blocks: int | None = Field(
        default=None, ge=0, description="route-independent alternative to after_events: "
        "fail after this many complete content blocks")
    original_status: int | None = Field(default=None, ge=100, le=599)
    content: list[ContentBlock] = Field(default_factory=list)
    provenance: Provenance | None = None


class RuleMatch(BaseModel):
    provider: Literal["anthropic", "bedrock", "openai"] | None = None
    model: str | None = Field(default=None, description="fnmatch glob against the model id")
    tools: list[str] | None = Field(default=None, description="every listed tool must be offered")
    has_tool_result: bool | None = None
    last_user_text: str | None = Field(default=None, description="regex over the last user turn")
    tool_result_text: str | None = Field(
        default=None, description="regex over the tool results in the last user turn")
    system_text: str | None = Field(default=None, description="regex over the system prompt")
    any_text: str | None = Field(
        default=None, description="regex over the system prompt and the whole conversation")
    turn: int | None = Field(default=None, ge=1)
    stream: bool | None = None


class RespondStep(Latency):
    model_config = ConfigDict(extra="forbid")
    respond: dict[str, Any] = Field(description="a /_control/respond body (or {\"text\": ...})")


class ErrorStep(Latency):
    model_config = ConfigDict(extra="forbid")
    error: dict[str, Any] = Field(description="a /_control/error body")


class Rule(BaseModel):
    id: str | None = None
    match: RuleMatch = Field(default_factory=RuleMatch)
    steps: list[RespondStep | ErrorStep] = Field(min_length=1)
    repeat: bool = False


class RulesBody(BaseModel):
    rules: list[Rule]


class PromptTemplate(BaseModel):
    """A prompt-management fixture: Anthropic-shaped `system` / `messages` / `tools` whose
    text may hold `{{variable}}` placeholders."""
    model_config = ConfigDict(extra="forbid")
    system: str | list[dict[str, Any]] | None = None
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None


class PromptsBody(BaseModel):
    """`PUT` / `POST /_control/prompts` — prompt ARN -> template."""
    prompts: dict[str, PromptTemplate]


class RateLimit(BaseModel):
    """Per-minute budgets over a sliding window; at least one must be set."""
    rpm: int | None = Field(default=None, ge=1)
    itpm: int | None = Field(default=None, ge=1)
    otpm: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _at_least_one(self) -> "RateLimit":
        if self.rpm is None and self.itpm is None and self.otpm is None:
            raise ValueError("rate_limit needs at least one of rpm / itpm / otpm")
        return self


class ConfigBody(BaseModel):
    """Every field optional; only the fields present are changed (`null` resets one)."""
    pending_timeout_s: float | None = Field(default=None, ge=0)
    on_unmatched: Literal["pending", "default", "error"] | None = None
    default_response: dict[str, Any] | str | None = Field(
        default=None, description="a /_control/respond body, or the text to answer with")
    unmatched_error: dict[str, Any] | None = None
    timeout_error: dict[str, Any] | None = None
    latency: Latency | None = None
    rate_limit: RateLimit | None = None
    seed: int | None = None
    strict_blocks: bool | None = Field(
        default=None, description="refuse unknown content block types instead of dropping them")
    default_headers: dict[str, str] | None = Field(
        default=None, description="headers added to every API response (not /_control)")


class RespondAllBody(Latency):
    """`POST /_control/respond_all` — one answer for every live pending."""
    text: str | None = None
    content: list[ContentBlock] = Field(default_factory=list)
    stop_reason: str | None = None
    stop_sequence: str | None = None
    stop_details: dict[str, Any] | None = None
    usage: Usage | None = None


class ClockAdvanceBody(BaseModel):
    seconds: float = Field(ge=0, le=10 * 365 * 86400)


class ClearBody(BaseModel):
    """`POST /_control/clear` — an empty body keeps the configuration."""
    config: bool = Field(default=False, description="also restore the harness configuration")


class BatchEndBody(BaseModel):
    """`POST /_control/batch/end` — force a batch to `ended`."""
    batch_id: str | None = Field(default=None, description="omit when exactly one batch is live")
    unresolved: Literal["expired", "canceled"] = "expired"


class BatchResultBody(BaseModel):
    """`POST /_control/batch/result` — a lifecycle result for one custom_id."""
    custom_id: str = Field(min_length=1)
    type: Literal["expired", "canceled"]
    batch_id: str | None = None


class CountTokensBody(BaseModel):
    """`POST /v1/messages/count_tokens` — the Messages request minus `max_tokens`."""
    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[dict[str, Any]]
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None


# Nested model schemas referenced by the request bodies, keyed by model name; the server
# merges them into the OpenAPI document's `components.schemas`.
COMPONENT_SCHEMAS: dict[str, Any] = {}


def schema_of(model: type[BaseModel]) -> dict[str, Any]:
    """`openapi_extra` fragment declaring `model` as the JSON request body. Nested
    definitions are hoisted into `COMPONENT_SCHEMAS` and referenced as
    `#/components/schemas/<Name>` so the references resolve from the document root."""
    schema = model.model_json_schema(ref_template="#/components/schemas/{model}")
    COMPONENT_SCHEMAS.update(schema.pop("$defs", {}))
    return {"requestBody": {"required": True, "content": {"application/json": {"schema": schema}}}}
