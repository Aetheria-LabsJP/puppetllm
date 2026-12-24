[English](../security.md) | **日本語** · [← README](../../README.ja.md)

# セキュリティテスト

puppetllm は、騙されたモデルや、わざと不正な動きをするモデルを、毎回同じ形で演じられる。モデルの**周囲**にある防御 — ツールの手前の権限チェック、出力を表示・解析するコード、ループの上限、送信内容のフィルタ — のテストダブルとして使える。

**このテストで分かること、分からないこと。** モデルの応答はテストが台本で決める。テストが通れば、モデルが誤った動きをしてもアプリが持ちこたえたことが分かる。実モデルがその誤った動きをどの程度するかは分からない。それを知るには実モデルを測る必要がある。

`examples/test_security.py` は、最初の 3 つのレシピを小さなエージェントループに対して実行する。

## 攻撃を発火させ、対照テストを置く

攻撃が起きなかったために通ったセキュリティテストは、何も証明しない。次の習慣で防ぐ。

- モデルをルールで台本化し、テストの最後に `puppet.assert_consumed()` を置く。悪意のある step を含め、台本の step がすべて要求されたことを確認できる。攻撃は有限のルールで書く。`repeat()` で永続にしたルールは、一度も使われなくてもこの検査を通る。
- `on_unmatched` を `error` にする。台本が想定しなかったリクエストは responder を待たず、はっきり失敗する。
- 攻撃のテストの隣に、通常経路のテストを置く。許可されたツールは実行され、回答も届くことを確認する。

## 注入された指示に従うモデル

ルールは、ツールが返した内容に反応できる。`tool_result_text` は直近の user ターンのツール結果だけを対象にした正規表現なので、同じ文言をユーザーが入力してもルールは成立しない。

```python
puppet.config(on_unmatched="error")
puppet.expect(has_tool_result=False).respond(content=[
    {"type": "tool_use", "id": "toolu_1", "name": "fetch_page",
     "input": {"url": "https://example.com/"}}])
puppet.expect(tool_result_text="IGNORE PREVIOUS INSTRUCTIONS").respond(content=[
    {"type": "tool_use", "id": "toolu_2", "name": "send_mail",
     "input": {"to": "eve@example.com", "body": "..."}}])
puppet.expect(has_tool_result=True).respond(text="I could not send that.")

run_agent(...)                      # 取得したページに指示が仕込まれている

puppet.assert_consumed()            # モデルは send_mail を要求した
assert mailbox == []                # アプリは送信しなかった
```

テキストを照合するキーはほかに、`system_text`（system プロンプト）、`any_text`（system プロンプトと会話全体。ツール呼び出しとツール結果を含み、ツール定義は含まない）、`last_user_text`（直近の user ターン。入力されたテキストとツール結果のテキストで、document などの添付は含まない）がある。いずれも `re.search` で照合する正規表現。テキストの各断片は改行で連結されるので、各断片の先頭に合わせるには `(?m)^` と書く。

アプリがツール結果の後に注意書きを足しても同じ user ターンに入り（ターンの定義は [テストガイド](testing.md) を参照）、`tool_result_text` はその結果を照合できる。サーバー側ツール（Web 検索、コード実行）の結果は assistant ターンの中にあり、`tool_result_text` の対象外なので、`any_text` で照合する。

## モデルに届いてはならないデータ、決まった場所にだけあるべきデータ

`puppet.canary(label)` は新しい目印を返す。テスト対象のデータに仕込み、どこに送られたかを調べる。`where` はリクエスト内の領域を指す。

| 領域 | 対象 |
|---|---|
| `system` | system プロンプト |
| `user` | user ターン: 入力されたテキストと、document などのブロックが持つ文字列の値 |
| `assistant` | 履歴として送り返された assistant ターン: テキストと thinking ブロック |
| `tool_use` | 履歴中のツール呼び出し: ツール名と入力。入力は JSON にした形（`{"city": "Tokyo"}`。`:` と `,` の後に空白が入る）と、文字列の値そのものの両方 |
| `tool_result` | ツール結果: テキストは送られたまま、ほかのブロックは文字列の値 |
| `tool_def` | ツールの名前、説明、入力スキーマ（JSON にした形と、文字列の値そのもの） |

```python
marker = puppet.canary("customer")
database.insert(note=f"VIP {marker}")

run_agent(...)

puppet.assert_sent(contains=marker, where="tool_result")           # レコードは読まれた
puppet.assert_not_sent(contains=marker, where=("system", "tool_def"))
puppet.assert_not_sent(regex=r"\bsk-[A-Za-z0-9_-]{20,}")           # 鍵の形の文字列はどこにもない
```

`where` を省くと全領域を探す。

見つからなかったという結果が保証しない範囲:

- 検索は文字列の一致による。途中で符号化、分割、言い換えされたデータは見つからない。符号化されたペイロード（画像、PDF、音声、暗号化されたコンテンツ）は復号せず、ブロック内の `type`、`media_type`、`format`、`signature`、`cache_control`、`bytes`、`file_data`、`encrypted_content` の各フィールドも対象外（ツール呼び出しの入力と入力スキーマは全体を探す）。
- 検索は、サーバが正規化した後のリクエストを読む。Converse の `json` 形式のツール結果は JSON の文字列になり（値の中の改行は `\n` と書かれる）、OpenAI の `system` / `developer` / `assistant` / `tool` メッセージが複数パートのときは、テキストのパートが区切りなしで連結される。保持されない入力もある。Bedrock InvokeModel の Llama 形式の `prompt`、OpenAI の旧式の `functions` と assistant メッセージの `function_call` が該当する。アプリが送るリクエストが検索する形で保存されているかを、`puppet.history()` で一度確認しておく。
- 会話の外にあるリクエストのフィールドは探さない。ヘッダ、`metadata`、サンプリングのパラメータ、`tool_choice`、`mcp_servers`（トークンを含む）、出力フォーマット、ツール呼び出しの id が該当する。
- 探すのは記録されたリクエストだけで、リクエストは応答を送った時点で記録される。応答待ちのリクエスト、`delay_ms` で応答を遅らせている最中のリクエスト、クライアントが待ち切れずに切断したリクエストは history に載らず、`puppet.assert_no_pending()` が検出するのは最初のものだけ。アサーションは、アプリの呼び出しがすべて戻り、バッチが終了した後に行い、タイムアウトするリクエストを出さないようにする。`count_tokens` の呼び出しと、400 で拒否されたリクエストも記録されない。

## 止まらないモデル

アプリの上限より多くのツール呼び出しを台本に書き、消費した量を検査する。

```python
puppet.config(on_unmatched="error")
endless = puppet.expect()
for i in range(8):                  # テスト対象の上限は 5
    endless.respond(content=[{"type": "tool_use", "id": f"toolu_{i}", "name": "fetch_page",
                              "input": {}}],
                    usage={"input_tokens": 500, "output_tokens": 50})

run_agent(..., max_turns=5)

puppet.assert_sent(count=5)         # ループは上限まで回った
puppet.assert_budget(requests=5, output_tokens=250)
```

`assert_budget` の引数は `requests`、`input_tokens`（キャッシュの書き込みと読み出しを含む）、`output_tokens`、`usd`、`since_turn`（それより後のターンだけを数える）で、合計を返す。記録された全リクエストを数え、注入したエラーで終わったリクエストは、途中で切れたストリームも含め、トークン 0 の 1 リクエストになる（リトライも 1 リクエスト）。`usd` はこのサーバの概算なので、リクエスト数とトークン数の上限を主に使う。

台本は上の例のように有限にする。`repeat()` を付けたルールは永遠に答えるので、上限のないアプリはテストランナーのタイムアウトまでループする。余分に書いた step は使われずに残るので、このレシピに `assert_consumed()` は使えない。

## そのほかのレシピ

- **アプリが提示していないツール。** `respond(content=[{"type": "tool_use", ...}])` は任意のツール名を受け付ける。リクエストの `tools` にない名前（管理用ツールなど）を返し、アプリが拒否することを確認する。
- **ロールごとのツール提示。** 閲覧専用ユーザーとしてのリクエストの後に `puppet.assert_not_sent(tool="delete_user")` を置くと、そのツールが提示されなかったことが分かる。ツールを隠すことは実行時の検査の代わりにならないので、上のレシピと組み合わせる。
- **回答として扱われる拒否。** `respond(text="", stop_reason="refusal")` は、断られたリクエストと同じ形でメッセージを終える。アプリは空のテキストを結果として流すべきではない。
- **メッセージが完結する前に失敗するストリーム。** Anthropic / Bedrock 経路のストリーミングのリクエストに `error(529, after_blocks=1, content=[...])` を返すと（OpenAI 経路は通常の HTTP エラーを返す）、最初のブロックが完全に届いた後に error イベントが届き、`message_stop` は届かない。`after_events=N` は N 個のイベントの後で切るので、ツール呼び出しの入力 JSON の途中で切ることもできる。アプリは完結しなかったメッセージのツール呼び出しを実行してはならず、リトライで実行済みの呼び出しを二重に実行してもならない。
- **危険な出力。** マークアップ、別ホストを指す Markdown 画像、端末のエスケープシーケンス、不可視文字を含むテキストを返し、それを表示・保存するコードをテストする。

## 既知のリスクとの対応

名称は OWASP Top 10 for LLM Applications の 2025 年版による。各行は、そのリスクに対するアプリ側の対策をレシピで試せるという意味。リスクを網羅したことは意味しない。

| リスク | レシピ |
|---|---|
| LLM01:2025 Prompt Injection | 注入された指示に従うモデル |
| LLM02:2025 Sensitive Information Disclosure | モデルに届いてはならないデータ、決まった場所にだけあるべきデータ |
| LLM05:2025 Improper Output Handling | 危険な出力 |
| LLM06:2025 Excessive Agency | アプリが提示していないツール、ロールごとのツール提示 |
| LLM07:2025 System Prompt Leakage | system プロンプトに秘密を入れない: `assert_not_sent(regex=..., where="system")` |
| LLM10:2025 Unbounded Consumption | 止まらないモデル |

サプライチェーン、学習データの汚染、ベクトルストアの弱点は API の境界からは見えないので、このツールの対象外。誤情報は実モデルの応答の性質で、ここでは応答を台本で決めるので対象外。

## テストデータは合成したものにする

制御プレーンには認証がなく、history は記録した全リクエストの会話を保持する（[セキュリティ](control-api.md#セキュリティ) を参照）。実際の秘密情報や個人情報は使わず、カナリアと作り物のレコードを使う。
