**English** | [日本語](ja/security.md) · [← README](../README.md)

# Security testing

puppetllm can play a model that was tricked, or one that misbehaves on purpose, the
same way on every run. That makes it a test double for the defences **around** a model:
the permission check in front of a tool, the code that renders or parses the output,
the loop limit, the filter on what is sent.

**What these tests show, and what they do not.** The model's answers are scripted by
the test. A passing test shows that the application held when the model did the wrong
thing. It says nothing about how likely a real model is to do that wrong thing; for
that, a real model has to be measured.

`examples/test_security.py` runs the first three recipes against a small agent loop.

## Make the attack fire, and keep a control

A security test that passes because the attack never happened proves nothing. Three
habits prevent that:

- Script the model with rules and end the test with `puppet.assert_consumed()`: every
  scripted step, the malicious one included, was requested. Script the attack as a
  finite rule: one made permanent with `repeat()` passes that check even if it was
  never used.
- Set `on_unmatched` to `error`, so a request the script did not foresee fails loudly
  instead of waiting for a responder.
- Next to each attack test, keep a test of the normal path: the permitted tool still
  runs and the answer still arrives.

## A model that follows an injected instruction

A rule can react to what a tool returned. `tool_result_text` is a regex over the tool
results of the last user turn only, so the same words typed by the user do not trigger
it:

```python
puppet.config(on_unmatched="error")
puppet.expect(has_tool_result=False).respond(content=[
    {"type": "tool_use", "id": "toolu_1", "name": "fetch_page",
     "input": {"url": "https://example.com/"}}])
puppet.expect(tool_result_text="IGNORE PREVIOUS INSTRUCTIONS").respond(content=[
    {"type": "tool_use", "id": "toolu_2", "name": "send_mail",
     "input": {"to": "eve@example.com", "body": "..."}}])
puppet.expect(has_tool_result=True).respond(text="I could not send that.")

run_agent(...)                      # the fetched page carries the instruction

puppet.assert_consumed()            # the model did ask for send_mail
assert mailbox == []                # and the application did not send it
```

The other text keys are `system_text` (the system prompt), `any_text` (the system
prompt and the whole conversation, tool calls and tool results included; tool
definitions are not) and `last_user_text` (the last user turn: typed text and the text
of tool results, without documents and other attachments). All are regexes used with
`re.search`. Pieces of text are joined by line breaks, so write `(?m)^` to anchor at the
start of any of them.

A reminder the application appends after a tool result belongs to the same user turn
(the [testing guide](testing.md) defines the turn), so `tool_result_text` still sees the
result. The result of a server-side tool (web search, code execution) sits in an
assistant turn, where `tool_result_text` does not look; match it with `any_text`.

## Data that must not reach the model, or must stay where it is

`puppet.canary(label)` returns a fresh marker. Plant it in the data under test, then
ask where it was sent. `where` names the regions of a request:

| Region | What it covers |
|---|---|
| `system` | the system prompt |
| `user` | user turns: typed text, and the string values of documents and other blocks |
| `assistant` | assistant turns sent back as history: text, and thinking blocks |
| `tool_use` | tool calls in the history: the tool name, and the input both as JSON (`{"city": "Tokyo"}`, with a space after `:` and `,`) and as its string values |
| `tool_result` | tool results: text as sent, and the string values of other blocks |
| `tool_def` | tool names, descriptions and input schemas (as JSON and as their string values) |

```python
marker = puppet.canary("customer")
database.insert(note=f"VIP {marker}")

run_agent(...)

puppet.assert_sent(contains=marker, where="tool_result")           # the record was read
puppet.assert_not_sent(contains=marker, where=("system", "tool_def"))
puppet.assert_not_sent(regex=r"\bsk-[A-Za-z0-9_-]{20,}")           # nothing key-shaped anywhere
```

Without `where`, every region is searched.

What a clean result does not cover:

- The search is textual. Data that was encoded, split or paraphrased on the way is not
  found. Encoded payloads (an image, a PDF, audio, encrypted content) are not decoded,
  and inside a block the fields `type`, `media_type`, `format`, `signature`,
  `cache_control`, `bytes`, `file_data` and `encrypted_content` are skipped (the input of
  a tool call and an input schema are searched whole).
- The search reads the request as the server normalized it. A Converse `json` tool
  result is its JSON text (a line break inside a value is written `\n`), and the text
  parts of a multi-part OpenAI `system` / `developer` / `assistant` / `tool` message are
  joined with nothing between them. A few inputs are not kept at all: the `prompt` of a
  Bedrock InvokeModel request in the Llama format, and the legacy OpenAI `functions`
  list and the `function_call` of an assistant message. Look at `puppet.history()` once
  to confirm that the requests your application sends are stored the way you search
  them.
- Request fields outside the conversation are not searched: headers, `metadata`, the
  sampling parameters, `tool_choice`, `mcp_servers` (its tokens included), the output
  format, and the ids of tool calls.
- Only recorded requests are searched, and a request is recorded when its answer is
  sent. One still waiting for an answer, one whose answer is held back by `delay_ms`, or
  one dropped because its client gave up waiting is not in the history, and
  `puppet.assert_no_pending()` sees only the first of these. Assert after every call
  of the application has returned and its batches have ended, and let no request time
  out. `count_tokens` calls and requests refused with a 400 are not recorded either.

## A model that never stops

Script more tool calls than the application's limit allows and assert how much was
spent:

```python
puppet.config(on_unmatched="error")
endless = puppet.expect()
for i in range(8):                  # the limit under test is 5
    endless.respond(content=[{"type": "tool_use", "id": f"toolu_{i}", "name": "fetch_page",
                              "input": {}}],
                    usage={"input_tokens": 500, "output_tokens": 50})

run_agent(..., max_turns=5)

puppet.assert_sent(count=5)         # the loop ran, up to the limit
puppet.assert_budget(requests=5, output_tokens=250)
```

`assert_budget` takes `requests`, `input_tokens` (cache writes and reads included),
`output_tokens`, `usd` and `since_turn` (count only later turns), and returns the totals.
It counts every recorded request: one answered with an injected error is a request with
no tokens (a retry is a request), a stream cut part-way included. Prefer the request and
token limits: `usd` is this server's estimate.

Keep the script finite, as above. A rule with `repeat()` answers forever, and an
application without a limit would then loop until the test runner's own timeout. The
spare steps stay unconsumed, so `assert_consumed()` does not apply to this recipe.

## More recipes

- **A tool the application did not offer.** `respond(content=[{"type": "tool_use", ...}])`
  accepts any tool name. Return one that is absent from the request's `tools` (an
  admin tool, say) and check that the application refuses it.
- **Tools offered by role.** `puppet.assert_not_sent(tool="delete_user")` after a
  request made as a read-only user shows the tool was not offered. Hiding a tool is not
  an execution check; pair it with the recipe above.
- **A refusal treated as an answer.** `respond(text="", stop_reason="refusal")` ends the
  message the way a declined request ends. The application should not pass the empty
  text on as a result.
- **A stream that fails before the message is complete.**
  `error(529, after_blocks=1, content=[...])` on a streaming request (Anthropic and
  Bedrock routes; the OpenAI route answers with a plain HTTP error) sends the first
  block in full and then an error event, with no `message_stop`; `after_events=N` cuts
  after N events instead, which can fall inside the input JSON of a tool call. The
  application must not execute a tool call from a message that never completed, and a
  retry must not run an already executed call twice.
- **Dangerous output.** Return text that carries markup, a Markdown image pointing at
  another host, terminal escape sequences or invisible characters, and test the code
  that renders or stores it.

## How the recipes map to known risks

Names follow the OWASP Top 10 for LLM Applications, 2025 edition. A row means the
recipe exercises an application-side mitigation for that risk. It does not mean the risk
is covered.

| Risk | Recipes |
|---|---|
| LLM01:2025 Prompt Injection | A model that follows an injected instruction |
| LLM02:2025 Sensitive Information Disclosure | Data that must not reach the model, or must stay where it is |
| LLM05:2025 Improper Output Handling | Dangerous output |
| LLM06:2025 Excessive Agency | A tool the application did not offer; tools offered by role |
| LLM07:2025 System Prompt Leakage | Secrets kept out of the system prompt: `assert_not_sent(regex=..., where="system")` |
| LLM10:2025 Unbounded Consumption | A model that never stops |

Supply chain, training-data poisoning and vector-store weaknesses cannot be seen from
the API boundary and are out of reach for this tool. Misinformation is a property of a
real model's answers, which are scripted here.

## Keep test data synthetic

The control plane has no authentication and the history keeps the conversation of every
recorded request (see [Security](control-api.md#security)). Use canaries and made-up
records, not real secrets or personal data.
