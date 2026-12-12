# h3rust Web Studio — MCP トークン最適化・重複排除・運用信頼性強化 まとめ（ChatGPT 再評価用）

対象: `h3rust Web Studio` Streamable HTTP MCP サーバー（`http://127.0.0.1:7860/mcp`・全 35 ツール）  
更新日: 2026-12-12

---

## 1. 実機評価での改善結果（62 カット実プロジェクト実測）

実プロジェクト `人形の涙 第4話 | Astra 6.3 (Codex EP04)`（62 カット・3 テイク）に対する実測値：

| インターフェース | 修正前（Qwen3 実測） | 修正後（実測サイズ / Qwen3 実測） | 主な削減要因 |
|---|---|---|---|
| `list_cuts`（全 62 カット・既定） | 62,962 tok | **14,343 bytes / 6,218 tok**（約 90.1% 減） | `structuredContent` 廃止＋`settings`/`link_source` 除外＋空フィールド省略（`revision` 追加込み） |
| `list_cuts`（5 項目指定：`id,number,name,active_take_id,adopted`） | 62,962 tok | **7,392 bytes / 3,404 tok**（約 94.6% 減） | 必要キーのみ返却（さらに `scene_number` / `since_revision` で絞り込み可） |
| `list_takes`（1 件・既定） | 4,920 tok | **287 bytes / 146 tok**（約 97.0% 減） | 既定 `detail="summary"` 化＋`structuredContent` 廃止＋重複キー撤去 |
| `cut_details`（`fields: ["adopted"]`） | 2,344 tok（全欄） | **42 bytes / 25 tok** | `fields` 最小返却（`{"adopted":true,"id":"..."}`） |
| `sequence_edit`（`action="get", cut_number=2`） | 7,132 tok（全 62 件） | **619 bytes / 251 tok**（約 96.5% 減） | 単一カット絞り込み対応（F10） |
| `project_review_summary`（既定 JSON） | 51,571 tok（全文） | **既定 `detail="summary"` で件数・対象カット番号のみ返却** | 全文は `detail="full"` または `cut_numbers` / `format="markdown"` で明示取得 |

※ 全 35 ツールで `content` と `structuredContent` の二重送信を完全に廃止しました（`result` 全体での重複を排除）。

---

## 2. MCP インタフェースの変更点一覧

### 2-1. `content` と `structuredContent` の重複廃止（全 35 ツール）
- ツール応答を標準の `content: [{ type: "text", text: "<compact JSON>" }]` のみに統一し、`structuredContent` による同一 JSON の二重出力を削除しました。

### 2-2. `list_cuts` / `select_project` / `create_project` の軽量化＆差分・条件取得
- **`list_cuts`** の既定返却から `settings`・`link_source`・長文フィールドを完全除外し、コンパクトサマリー（`id`, `number`, `name`, `scene_number`*, `scene_name`*, `adopted`, `active_take_id`*, `completed_take_count`, `has_review_notes`*, `updated_at` [ISO-8601 UTC], `selected`*。`*` は空/false/null 時省略）のみ返却します。
- **`list_cuts`** に以下の絞り込み・差分・フィールド限定パラメーターを追加しました：
  - `scene_number`: シーン番号一致フィルタ
  - `adopted`: 採用フラグ（`true` / `false`）フィルタ
  - `start_cut` / `end_cut`: カット番号範囲（両端含む）
  - `cut_numbers`: 指定カット番号配列（例: `[1, 2, 3]`）
  - `since_updated_at`: 指定時刻（ISO-8601 UTC または Unix 秒）より後に更新されたカットのみ返却（**差分取得**）
  - `fields`: 返却するキーを明示指定（サマリー項目に加え `dialogue`, `script`, `review_notes`, `revision_history`, `settings` 等も指定可）
- **`select_project` / `create_project`** の `cuts` 配列も同じ軽量サマリー形式へ統一し、`select_project` には `include_cuts: false` オプションを追加しました。

### 2-3. `list_takes` の既定サマリー化＆重複キー撤去
- **`list_takes`** に以下パラメーターを追加し、既定を軽量サマリー（`detail: "summary"`）に変更しました：
  - `detail`: `"summary"`（既定） | `"full"`
  - `take_id`: 特定テイク ID のみ取得
  - `fields`: 欲しいキーのみ選択返却（例: `["status", "is_adopted", "prompt", "seed", "download_urls"]`）
- 既定 `"summary"` の返却項目：`id`, `job_id`（存在時）, `cut_id`, `cut_number`, `status`, `is_adopted`, `created_at`（ISO-8601 UTC）, `elapsed_sec`, `width`, `height`, `aligned_frames`, `fps`, `seed`, `error`（存在時のみ）。
- `"full"` 指定時も `materials_detail` 内の重複キー（`sha256`=`id`、`resolved_frame_idx`=`frame_idx`）および各素材の `prompt`/`negative_prompt` 埋め込み（`asset_prompt` と重複）を撤去しました。

### 2-4. `cut_details` の一括取得＆ `select_cut` / `configure_cut` / `select_take` の重複撤去
- **`cut_details`** が複数カット一括取得（読み取り専用）に対応しました：
  - `cut_numbers`（整数配列）、`cut_ids`（文字列配列）、または `filter_scene`（シーン番号）を指定すると、`{ project_id, count, cuts: [...] }` を 1 回の呼び出しで返却（`fields` 併用で最小トークン化）。
  - 例：`{"filter_scene": "01", "fields": ["adopted", "dialogue"]}`（`scene_number` の保存値を完全一致指定）
- **`select_cut` / `configure_cut` / `update_cut` / `select_take`** で `cut` オブジェクトを軽量サマリー化し、トップレベル `settings` との二重返却および `active_take` のフル展開重複を解消しました。

### 2-5. 台詞の構造化拡張（台詞 ID・演技・発話時刻）
- `cut_details` の `dialogue` 配列要素で、既存フィールド（`speaker`, `text`, `emotion_tags`, `style_tags`）に加えて以下の任意フィールドを保持・返却できるようになりました（未指定時は省略・後方互換あり）：
  ```json
  [
    {
      "id": "D001",
      "speaker": "クエル",
      "text": "おはよう",
      "acting": "眠そうに目をこすりながら",
      "timecode": "00:05+12",
      "start_sec": 5.5,
      "end_sec": 7.2,
      "emotion_tags": ["眠い"],
      "style_tags": ["小声"]
    }
  ]
  ```
- Web UI のカット詳細（セリフフォーム＆プレビュー）も同じフィールドの表示・編集に対応し、UI 保存時も欠落しません。

### 2-6. サーバー再起動後のジョブ追跡
- `TakeRecord` に `job_id` を永続保存するようにしました（後方互換あり）。
- サーバー再起動後にメモリ上の `JobManager` に該当 `job_id` が存在しない場合でも、`get_queue(job_id=...)`（および REST `GET /api/jobs/:jid`）が永続化された `TakeRecord` から自動解決し、以下を返します（`Job not found` にならない）：
  ```json
  {
    "job": {
      "job_id": "job_...",
      "project_id": "proj_...",
      "take_id": "take_...",
      "cut_id": "cut_...",
      "cut_number": 1,
      "status": "done",
      "created_at": "2026-12-12T12:00:00Z",
      "elapsed_sec": 48.2,
      "recovered_after_restart": true
    },
    "queue": { ... }
  }
  ```

### 2-7. 更新競合の防止（楽観ロック `expected_updated_at`）
- 以下の更新系 MCP ツール（および対応 REST API）に任意の `expected_updated_at`（ISO-8601 UTC 文字列または Unix 秒）を追加しました：
  - MCP：`project_details`, `cut_details`, `configure_cut`, `set_cut_materials`, `sequence_edit`
  - REST：`PATCH /api/projects/:pid`, `PATCH /api/projects/:pid/cuts/:cid`, `PUT /api/projects/:pid/sequence-edit`
- 指定値が現在の `updated_at` と一致しない場合は上書きを拒否し、MCP では `isError: true` で以下を返却します（REST は HTTP `409 Conflict`）：
  ```json
  {
    "error": "conflict",
    "target": "cut",
    "id": "cut_...",
    "expected_updated_at": "2026-12-12T11:00:00Z",
    "current_updated_at": "2026-12-12T12:05:10Z"
  }
  ```
- `expected_updated_at` を省略した場合は従来通り無条件更新となるため、既存クライアントとの後方互換性を維持しています。

---

## 3. 検証結果（最新ビルド）
- `cargo test --manifest-path web_studio\Cargo.toml`：**18 / 18 PASS**（警告 0 件）
- `cargo build --manifest-path web_studio\Cargo.toml --release`：成功（警告 0 件）、`http://127.0.0.1:7860` / `/mcp` 稼働中
- ビルド SHA-256（`h3rust-web.exe`）：`940C4036609FEF5E929C6425E3153D7C6434849D2881FE85B97D95A333503B62`
- 実機 E2E ＆ 回帰テスト：R1〜R5 + `project_review_summary`、F01〜F10、自動モードモデル／追加 LoRA、既存リグレッション — **4 スイートすべて PASS**

---

## 4. 再評価レポート（F01〜F10）への追加対応

| 指摘 | 対応内容 |
|---|---|
| **F01** 同一秒の二重保存競合・差分漏れ | プロジェクト単位の単調増加整数 `revision` を `ProjectData` / `CutRecord` に導入し、`store` の排他区間内で `load → expected_revision 比較 → revision インクリメント → save` を直列実行。更新系ツール（`project_details`, `cut_details`, `update_cut`, `configure_cut`, `set_cut_materials`, `select_take`, `sequence_edit`）と REST 3 経路で `expected_revision` を検証し、不一致時は `conflict`（`current_revision`・`current_updated_at` 付き）を返却。`list_cuts` に `project_revision` と `since_revision` を追加。 |
| **F02** 採用テイク切替等の差分漏れ | `select_take`（採用切替・設定復元）、生成完了（`engine.rs::finish_job`）、`delete_takes`、および `active_take_id` 自動修復のすべてで対象カットの `revision` と `updated_at` を更新するように修正。 |
| **F03** 一括 `cut_details` への書き込み混在 | `cut_numbers` / `cut_ids` / `filter_scene` と更新引数が同時指定された場合、保存せず `isError: true`（`{"error":"batch_read_only","write_fields":[...]}`）で明示拒否。 |
| **F04** 旧クライアント移行上の注意 | `MCP_GUIDE.md` に「3-6. 旧クライアントからの移行上の注意」（`structuredContent` 廃止、`list_cuts` 既定省略と `null` の違い、代替呼び出し例）を追記。 |
| **F05** 無効な差分日時で全件返却 | `list_cuts` で不正な `since_updated_at` は `invalid_timestamp`、不正な `since_revision` は `invalid_revision` エラーを返却。 |
| **F06** 未知 `fields` の黙殺 | `list_cuts`, `cut_details`, `project_details`, `list_takes` で許容キーを厳格検証し、未知キー時は `{"error":"unknown_fields","unknown_fields":[...],"allowed_fields":[...]}` を返却（`cut_details` で `active_take_id` 等を指定した場合は `list_cuts` 案内ヒント付き）。`list_cuts` で `link_source` の明示取得もサポートし、マニフェストに `fields.items.enum` を宣言。 |
| **F07** シーン表記（`S01` vs `"01"`） | 保存値完全一致の挙動を維持したうえで、マニフェストおよび `MCP_GUIDE.md` に「UI 接頭辞 `S` を付けず保存値（例 `"01"`）を指定」と明記。`create_cut` も任意の `scene_number` / `scene_name` / `adopted` に対応。 |
| **F08** 台詞データの矛盾許容・スキーマ不足 | `encode_dialogue_param` でカット内 `id` 重複、負の `start_sec` / `end_sec`、`end_sec < start_sec` をエラー拒否。マニフェストに `dialogue.items` および `configure_cut.extra_loras.items` の明示的オブジェクトスキーマを追加（時刻はカット内相対秒・両端含む）。 |
| **F09** 旧ジョブ代替検索時の ID 混在 | `find_take_by_job_id` で `job_id` 完全一致を優先してから `take_id` へフォールバックし、`get_queue` / REST `/api/jobs/:jid` で `resolved_by: "job_id" \| "take_id"` を明示。旧データの未保存 `job_id` は `null` のまま返却。 |
| **F10** `sequence_edit(action="get")` の未絞込み | `cut_id` / `cut_number` / `cut_numbers` 指定時に `cuts` 配列を対象カットだけに絞り込み、`filtered: true` と `project_revision` を返却。 |

---

## 5. 再検証（R1〜R5）および `project_review_summary` 軽量化対応

| 指摘 | 対応内容 |
|---|---|
| **R1** 矛盾した `cut_id` + `cut_number` 指定 | `resolve_cut_index`（および `list_takes` / `sequence_edit(get)`）で `cut_id` と `cut_number` の同時指定を照合し、別カットを指す場合は保存前にエラー拒否。 |
| **R2** 整数引数での小数切り捨て | `json.rs` の `as_i64` / `as_u64` で `fract() == 0.0` と範囲を厳格判定し、`cut_number`, `number`, `expected_revision`, `since_revision`, `start_cut`, `end_cut`, `cut_numbers`, `limit` および REST 側でも非整数・小数を保存／一覧返却前に拒否。 |
| **R3** 文字列化した台詞 JSON 配列の検証バイパス | `store.rs::encode_dialogue_param` で `[` 始まりの文字列を JSON パースし配列経路と同一の検証（重複 `id`・負値・`end_sec < start_sec`）を実行。MCP・REST とも入出力を完全対称化。 |
| **R4** 削除カットが差分取得に出ない | `ProjectData` に `deleted_cuts`（最新 200 件の削除記録 `{id, number, revision}`）を追加。`delete_cut`（MCP / REST）で記録し、`list_cuts(since_revision=...)` で対象版以降の削除を `deleted_cuts` として返却。 |
| **R5** 不正な `fields` 型・空配列、欠落 `cut_numbers` の黙殺 | `fields` の型違い（文字列・数値要素等）・空配列 `[]` を `invalid_fields` エラーで明示拒否。`list_cuts` / `cut_details` / `sequence_edit(get)` で指定された `cut_numbers` / `cut_ids` に存在しない項目がある場合は `missing_cut_numbers` / `missing_cut_ids` を返却。 |
| **`project_review_summary` 軽量化** | JSON 形式の既定を `detail: "summary"`（件数・履歴 ID 一覧・指摘／修正歴のあるカット番号のみ）へ変更し、全文は `detail: "full"` または `cut_numbers` / `format: "markdown"` で明示取得する設計へ改善。 |
