# h3rust Studio MCP 利用マニュアル

## 1. 接続設定

- **トランスポート**: Streamable HTTP
- **エンドポイント URL**: `http://127.0.0.1:7860/mcp`（ホスト・ポート変更時は設定値に合わせる）

クライアント設定例：
```json
{
  "mcpServers": {
    "h3rust-studio": {
      "url": "http://127.0.0.1:7860/mcp"
    }
  }
}
```

---

## 2. 基本操作手順

1. **GPU・仮想キュー・モデル維持・エンハンサーの確認**
   - 他の PC 上の h3rust Studio を使う場合は、`register_virtual_queue` で仮想キューを登録し、`list_virtual_queues` で接続状態を確認します。
   - `list_gpus` で利用可能な GPU 一覧（ローカル GPU および仮想キュー GPU の `pci_bus`, 空き VRAM, ロード状態）を確認します。
   - `configure_runtime` で使用する `gpu_pci_bus`、`keep_model`、必要に応じて `rdna4_fast_mode`（AMD RDNA4 GPU 向け）を設定します。
   - プロンプト強化を使う場合は `get_enhancer_status` で接続状態（`connected`）を確認します。
2. **プロジェクトとカットの準備**
   - `list_projects` / `create_project` / `select_project` で対象プロジェクトを選択します。
   - `list_cuts` / `create_cut` / `select_cut` / `update_cut` / `delete_cut` でカットを管理します。
3. **生成設定と素材の登録**
   - `list_presets` でシステムプロンプト・自動プロファイル・利用可能モデル／LoRA 一覧を確認できます。
   - `configure_cut` で解像度・尺・FPS・プロンプト・ネガティブプロンプト・シード・CFG・自動／マニュアル設定を更新します。
   - `set_cut_materials` で開始／終了キーフレーム・参照画像・参照動画・音声を設定します。
4. **動画生成とキュー管理**
   - `generate_video` で生成を実行します（`mode: "queue"` は即時にキュー投入、`mode: "sync"` は完了まで進捗通知付きで待機）。
   - `get_queue` で各 GPU ごとの実行中・待機中・直近完了結果を確認し、`cancel_generation` でキャンセルします。
5. **履歴管理・ダウンロード・連続レンダリング**
   - `list_takes` で履歴一覧と当時の設定・出力 URL を取得します。
   - `select_take` で履歴からカットを選択・採用（設定復元・現在の GPU 選択は維持）し、`delete_takes` で不要な履歴を削除します。
   - `render_sequence` で `start_cut`〜`end_cut` を連続レンダリングし、`download_media` で動画・素材を保存または URL 取得します。

---

## 3. ツール一覧

### 3-1. GPU・仮想キュー・モデル維持・エンハンサー

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_gpus` | 利用可能なローカル／仮想キュー GPU 一覧、選択中 GPU、`keep_model`、`rdna4_fast_mode`、モデルロード状態を取得 | なし |
| `configure_runtime` | 使用 GPU 選択、`keep_model` / `rdna4_fast_mode` 設定、モデルの即時解放を実行 | `gpu_pci_bus`, `keep_model`, `rdna4_fast_mode`, `unload_now`, `unload_all` |
| `list_virtual_queues` | 登録済み仮想キュー（別 PC の h3rust Studio）一覧と接続状態・利用可能 GPU を取得 | `check_connection` (既定 `true`) |
| `register_virtual_queue` | 別 PC の h3rust Studio を仮想キューとして登録／更新 | `id` (必須), `url` (必須), `name`, `gpu_pci_bus`, `token`, `enabled`, `test_connection` (既定 `true`) |
| `remove_virtual_queue` | 仮想キューの登録を削除（実行中・待機中ジョブがある場合は不可） | `id` (必須) |
| `get_enhancer_status` | プロンプトエンハンサーの設定内容と接続可否（`connected`）を確認 | `check_connection` (既定 `true`) |
| `enhance_prompt` | プロンプト（およびネガティブ）を事前強化 | `project_id`, `cut_id`, `prompt`, `negative_prompt`, `system_prompt`, `enhance_style`, `apply_to_cut` |

- `keep_model: false` の場合、動画生成の完了ごとに GPU メモリが解放されます。
- `keep_model: true` の場合、別 GPU へ切り替えても他 GPU のモデルは解放されず、`keep_model: false` または `unload_now: true` の明示指定時に解放されます。
- 対象 GPU に実行中またはキュー待機中のジョブが残っている間は、その GPU の `keep_model` 解除およびモデル解放はできません（先に `cancel_generation` でキューを取り消してください）。
- `rdna4_fast_mode: true` を指定すると、AMD RDNA4 GPU 利用時に追加の高速化オプションを有効にします（既定 `false`、非対象 GPU では無視されます）。
- 仮想キューを登録すると、その GPU は `id@PCI` 形式（例: `pc-5070ti@01`）の `gpu_pci_bus` として `list_gpus` に表示され、ローカル GPU と同様に `configure_runtime` や `generate_video` で指定できます（素材と生成結果は呼び出し元 Studio 側で一元管理されます）。トークン認証を使わない場合は `token` を省略または空文字にして登録できます。

### 3-2. プロジェクト・カット管理

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_projects` | プロジェクト一覧と選択中プロジェクトを取得 | なし |
| `create_project` | プロジェクトを新規作成 | `name` (必須), `default_width`, `default_height`, `default_fps`, `select` |
| `select_project` | 操作対象プロジェクトを選択（軽量カットサマリー返却、`include_cuts: false` で省略可） | `project_id` (必須), `include_cuts` (既定 `true`) |
| `project_details` | プロジェクト詳細（プロジェクト名・作品名・コメント・脚本・脚本更新歴・プリビズ更新歴・全体レンダリング出力サイズ/FPS・カット既定・`revision`・作成/更新日時）をコンパクトに取得／部分更新 | `project_id`, `fields`, `expected_revision`, `expected_updated_at`, `name`, `work_title`, `comment`, `script`, `append_script_history`, `remove_script_history_id`, `append_previz_history`, `remove_previz_history_id`, `render_width`, `render_height`, `render_fps`, `default_width`, `default_height`, `default_fps` |
| `project_review_summary` | プロジェクトの脚本更新歴・プリビズ更新歴・全カットの修正内容歴＆指摘事項歴を取得（既定 `detail: "summary"` で件数・対象カット番号のみ軽量返却。全文は `detail: "full"` または `cut_numbers` / `format: "markdown"` を指定） | `project_id`, `detail` (`summary`\|`full`, 既定 `summary`), `sections` (`script`\|`script_history`\|`previz_history`\|`cuts`), `only_with_entries` (既定 `true`), `cut_filter` (`all`\|`review_notes`\|`revision_history`), `cut_numbers`, `format` (`json`\|`markdown`) |
| `backup_project` | プロジェクトのバックアップ ZIP ダウンロード URL を取得（任意でローカル保存も可） | `project_id`, `include_history` (既定 `true`), `include_renders` (既定 `false`), `save_to` |
| `delete_project` | プロジェクトを削除 | `project_id` (必須) |
| `list_cuts` | カット一覧を軽量サマリー（`settings`/長文除外）で昇順取得。シーン／採用状態／番号範囲／`since_revision` 差分取得・フィールド限定に対応 | `project_id`, `scene_number` (保存値完全一致・例 `"01"`), `adopted`, `start_cut`, `end_cut`, `cut_numbers`, `since_revision`, `since_updated_at`, `fields` |
| `create_cut` | カットを新規作成 | `project_id`, `number`, `name`, `scene_number`, `scene_name`, `adopted`, `select` |
| `select_cut` | 操作対象カットを選択し、現在の設定・解決済みプラン・採用テイクサマリーを取得 | `project_id`, `cut_id` または `cut_number` |
| `update_cut` | 互換用：カットの番号・名前を更新（新規利用は `cut_details` 推奨） | `project_id`, `cut_id` / `cut_number`, `expected_revision`, `expected_updated_at`, `number`, `name` |
| `cut_details` | カット詳細をコンパクトに取得／部分更新（`cut_numbers` / `cut_ids` / `filter_scene` は読み取り専用の一括取得。書き込み引数を混在させると `batch_read_only` エラー） | `project_id`, `cut_id` / `cut_number`, `cut_numbers`, `cut_ids`, `filter_scene` (保存値完全一致・例 `"01"`), `fields`, `expected_revision`, `expected_updated_at`, `number`, `name`, `scene_number`, `scene_name`, `script`, `dialogue`, `sound_effects`, `sfx_files`, `revision_history`, `append_revision`, `review_notes`, `append_review_note`, `comment`, `adopted` |
| `delete_cut` | カットを一覧から削除（生成済み履歴は保持） | `project_id`, `cut_id` / `cut_number` |

- `project_details` で `render_width` / `render_height` / `render_fps` を設定すると、連続レンダリング出力サイズ・FPS が決まると同時に、新規カットの既定サイズ（H3 用 32 倍数補正）・FPS も自動連動します。
- `project_details` / `cut_details` は、更新フィールドを省略すると読み取り、指定すると部分更新を行います。`fields` に非配列・空配列・文字列以外を渡すと `invalid_fields`、未定義キーが含まれる場合は `{"error":"unknown_fields","unknown_fields":[...],"allowed_fields":[...]}` を返します（`active_take_id` / `completed_take_count` / `settings` / `link_source` は `list_cuts` 側で取得）。また `cut_id` と `cut_number` が別のカットを指す場合や整数引数へ小数を渡した場合は保存前にエラーで拒否します。
- `cut_numbers`（および `cut_ids`）に存在しないカットが含まれていた場合、`list_cuts` / `cut_details` / `sequence_edit(action="get")` は `missing_cut_numbers` / `missing_cut_ids` で欠落を明示します。また `list_cuts(since_revision=...)` は指定版以降に削除されたカットがあれば `deleted_cuts` を併せて返却します。
- `scene_number` / `filter_scene` は保存値との完全一致です（UI 表示上の接頭辞 `S` を付けず、`"01"` 等 `list_cuts` が返す実値をそのまま指定してください）。
- `dialogue` は `[{"id":"D001","speaker":"話者","text":"セリフ","acting":"演技指示","timecode":"00:12+04","start_sec":12.167,"end_sec":14.5,"emotion_tags":["穏やか"],"style_tags":["ささやき"]}]` の構造化 JSON 配列を受け付けます（`start_sec` / `end_sec` はカット内相対秒・両端含む。カット内での `id` 重複、負値、`end_sec < start_sec` はエラーで拒否します）。
- **楽観ロック（`revision` 推奨）＆差分取得（`since_revision`）**：プロジェクトおよび各カットは更新ごとに必ず増加する単調増加整数 `revision` を持ちます（`select_take`・生成完了・テイク削除時も対象カットの `revision` と `updated_at` が更新されます）。更新系ツール（`project_details`, `cut_details`, `update_cut`, `configure_cut`, `set_cut_materials`, `select_take`, `sequence_edit`）に **`expected_revision`**（推奨。旧 `expected_updated_at` も継続対応）を渡すと、同一秒内の連続更新でも不一致時に `{"error":"conflict","current_revision":...,"current_updated_at":"..."}` を返します。差分取得も `list_cuts(since_revision=<前回の project_revision>)` が最も確実です（不正な `since_updated_at` は `invalid_timestamp` エラー）。

### 3-3. 生成設定・素材設定

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_presets` | システムプロンプト、自動プロファイル、モデル／LoRA 一覧、音声・強化モードを取得 | なし |
| `configure_cut` | カットの生成パラメーターを設定し、解決済み実行プランを取得 | `width`, `height`, `duration_mode` (`frames`\|`seconds`), `frames` (通常 `5..362`、Context Windows 有効時 `〜1569`), `duration_sec`, `fps`, `seed`, `cfg`, `system_prompt_id`, `system_prompt`, `prompt`, `negative_prompt`, `auto_enhance` (既定 `false`), `enhance_style`, `enhanced_prompt`, `enhanced_negative_prompt`, `audio_mode`, `param_mode` (`auto`\|`manual`), `priority` (`fastest`\|`speed`\|`balanced`\|`quality`\|`max_quality`), `model`, `lora`, `lora_strength`, `lora_mode`, `extra_lora`, `extra_lora_strength`, `extra_lora_mode`, `extra_loras`, `context_windows` (`off`\|`auto`\|`on`, 既定 `off`), `cw_length` (`209`), `cw_overlap` (`39`), `cw_carry` (`22`), `cw_seq_steps`, `cw_prompts`, `cw_windows` (`[{prompt, ref_images, ref_videos}]`), `guide_video_take_id`, `guide_video_frames` (`22`), `seed_manual_from_auto`, `manual_params` |
| `set_cut_materials` | キーフレーム（開始／終了／任意コマ `keys`）・参照画像・参照動画・音声を設定／追加／有効化・無効化／抽出／クリア | `slot` (`first_key`\|`last_key`\|`keys`\|`ref_images`\|`ref_videos`\|`audio`), `action` (`set`\|`add`\|`clear`\|`enable`\|`disable`\|`extract_prev_cut_last`\|`extract_next_cut_first`\|`extract_from_take`), `file_path`, `file_paths`, `asset_id`, `asset_ids`, `data_base64`, `filename`, `frame_idx`, `index`, `indices`, `strength` (既定 `1.0`), `keys`, `source_take_id`, `extract_mode`, `time_sec`, `audio_mode` |
| `asset_prompt` | キーフレーム／参照画像／効果音ごとの生成プロンプト・ネガティブプロンプトを取得／設定（省略で取得） | `project_id`, `asset_id` (必須), `prompt`, `negative_prompt` |

- `action: "enable"` / `"disable"` で、素材を削除せずに生成への利用 ON/OFF（画面のチェックボックスと共通）を切り替えられます。`keys` は `frame_idx` / `indices`、`ref_images` / `ref_videos` は `index` / `indices` / `asset_id` で個別指定（省略時はスロット全体）できます。

- `slot: "keys"` では 0 始まりの任意コマ番号 `frame_idx` に何枚でもキーフレームを配置できます（カットの実尺 `17k+5` コマ以上の `frame_idx` はエラー。同一 `frame_idx` の重複のみ禁止し、参照画像 `<Picture 1>` との同一画像併用は許可されます）。
- `param_mode: "auto"` のままでも、`model`（`"auto"` / `"ref2va"` / `"fl2va"` / `diffusion_models` 配下の任意の `.safetensors` ファイル名）、`lora`（`"auto"` / `"none"` / LoRA ファイル名）、`extra_lora` / `extra_loras`（Turbo LoRA に追加併用するスタイル／モーション系 LoRA）をトップレベルまたは `manual_params` で指定できます。利用可能なファイル名は `list_presets` で確認できます。
- 長尺の連続カットを撮る場合のみ `context_windows: "auto"` または `"on"` を指定します（既定 `"off"` で通常 362f 上限、有効時は 1569f まで対応。`cw_length`/`cw_overlap`/`cw_carry`/`cw_seq_steps`/`cw_prompts`、および窓ごとの `cw_windows: [{"prompt":"...","ref_images":[asset_id...],"ref_videos":[asset_id...]}]` で個別制御可能）。また `guide_video_take_id`（＋ `guide_video_frames` 既定 `22`）で前カットの完了テイク末尾の映像＋音声を連続アンカーとして引き継げます。
- `param_mode` を `"auto"` から `"manual"` へ切り替えると、現在の自動設定内容が `manual_params` の初期値に自動反映されます。
- `first_key` に `action: "extract_prev_cut_last"` を指定すると前カットの最終フレームを、`last_key` に `action: "extract_next_cut_first"` を指定すると次カットの先頭フレームを自動抽出して設定します。

### 3-4. 動画生成・GPU 別キュー・キャンセル

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `generate_video` | 動画生成を実行（同期待機または GPU 別キュー投入） | `project_id`, `cut_id` / `cut_number`, `mode` (`queue`\|`sync`, 既定 `queue`), `gpu_pci_bus`, `keep_model`, `rdna4_fast_mode`, `auto_enhance`, `enhance_style`, `seed`, `cfg`, `priority`, `model`, `lora`, `lora_strength`, `lora_mode`, `extra_lora`, `extra_lora_strength`, `extra_lora_mode`, `extra_loras`, `prompt`, `negative_prompt`, `timeout_sec` |
| `get_queue` | GPU ごとの実行中・待機中・完了報告一覧、または指定 `job_id` の詳細を取得（サーバー再起動後は永続テイクから `job_id` または `take_id` で照会可能。`resolved_by: "job_id" \| "take_id"` を明示し、旧データの未保存 `job_id` は `null` のまま返却） | `gpu_pci_bus`, `job_id` |
| `cancel_generation` | 指定ジョブのキャンセル、または待機中キューのキャンセル（`clear_waiting: true` 時は `gpu_pci_bus` または `all: true` が必須） | `job_id`, `clear_waiting`, `gpu_pci_bus`, `all` |

- キューは全プロジェクト共通で `gpu_pci_bus` ごとに独立して動作するため、異なる GPU へ投入したジョブは並列実行されます。
- 各ジョブには `project_name`・`started_at`（実行開始時刻）と、実行開始からのリアルタイム経過秒 `elapsed_sec` が返ります。

### 3-5. 履歴・ダウンロード・連続レンダリング

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_takes` | 生成履歴の一覧を取得（既定 `detail='summary'` で軽量サマリーのみ返却。詳細が必要な場合は `detail='full'` または `fields` / `take_id` を指定） | `project_id`, `take_id`, `cut_id` / `cut_number`, `status`, `detail` (`summary`\|`full`), `fields`, `limit` |
| `select_take` | 履歴から採用テイクを更新（既定ではカット設定を上書きしない。採用変更／設定復元時は対象カットの `revision`・`updated_at` も更新） | `project_id`, `take_id` (必須), `expected_revision`, `expected_updated_at`, `adopt` (既定 `true`), `restore_settings` (既定 `false`) |
| `upload_take_video` | 外部で補正・編集した動画ファイルを完了済みテイクとして登録し、任意でそのカットの採用動画に設定 | `project_id`, `cut_id` / `cut_number`, `file_path` / `data_base64`, `filename`, `adopt` (既定 `true`), `note`, `expected_revision` |
| `delete_takes` | 履歴を削除（採用中・実行中・待機中の履歴は自動保護） | `project_id`, `take_ids` (必須) |
| `download_media` | 生成動画・音声・サムネイル・素材・連続レンダリング動画を取得／ローカル保存 | `project_id`, `target` (`take_video_preview`\|`take_video_master`\|`take_audio`\|`take_thumb`\|`asset`\|`render`), `take_id` / `asset_id` / `render_id`, `save_to`, `include_base64` (10 MiB 以下のみ) |
| `sequence_edit` | 連続レンダリングのカット別トリム（開始・終了秒）・フィット方式（`pad` / `crop`）と外部動画差し込みを参照・編集（`action: "get"` でも `cut_id` / `cut_number` / `cut_numbers` 絞り込み対応） | `project_id`, `expected_revision`, `expected_updated_at`, `action` (`get`\|`set_cut`\|`add_insert`\|`update_insert`\|`remove_insert`), `cut_id` / `cut_number` / `cut_numbers`, `clear`, `insert_id`, `file_path` / `asset_id` / `data_base64`, `filename`, `name`, `position` (`opening`\|`after_cut`\|`ending`), `after_cut_id` / `after_cut_number`, `order`, `enabled`, `trim_start_sec`, `trim_end_sec`, `fit_mode` (`pad`\|`crop`) |
| `render_sequence` | `start_cut`〜`end_cut` の採用カットと有効な外部差し込み動画をプロジェクト出力サイズ・FPS・保存済みトリム／Pad・Crop 設定で連結（採用カットの動画欠損・未選択・原本欠損時はエラー停止。未撮影カットを飛ばす場合は `allow_unshot: true` を明示指定） | `project_id`, `start_cut` (必須), `end_cut` (必須), `name`, `include_inserts` (既定 `true`), `allow_unshot` (既定 `false`), `width`, `height`, `fps`, `out_overrides`, `save_to` |
| `list_renders` | 連続レンダリング済み動画の一覧・パス・ダウンロード URL を取得 | `project_id` |
| `delete_render` | 連続レンダリング済み動画を削除 | `project_id`, `render_id` (必須) |

### 3-6. 旧クライアントからの移行・安全な運用の注意
- **書き込み・生成・削除系ツールでの `project_id` 必須化**：別チャット・別タブのセッション誤爆を防ぐため、`create_cut` / `update_cut` / `delete_cut` / `configure_cut` / `set_cut_materials` / `generate_video` / `upload_take_video` / `select_take` / `delete_takes` / `render_sequence` / `delete_render`、および `project_details`・`cut_details`・`asset_prompt`・`sequence_edit` の書き込み時は明示的な `project_id` 指定が必須です（読み取り専用呼び出しは引き続きセッション選択プロジェクトへフォールバック可能）。
- **応答形式**：トークン削減のため `structuredContent` の重複送信は廃止されています。常に `result.content[0].text` を JSON としてパースしてください。
- **`list_cuts` の既定省略と `null` の違い**：既定の `list_cuts` は軽量化のため未撮影カットの `active_take_id` キー自体を省略し、`settings` も含みません（`fields` で明示指定した場合は未設定でも `null` を返します）。既存コードでは `cut.get("active_take_id")` を使うか、必要なキーを明示してください。
  - 例：`list_cuts(cut_numbers=[2,3], fields=["number","active_take_id","completed_take_count","settings","revision","updated_at"])`
- **`list_takes` の既定要約**：既定（`detail: "summary"`）では `download_urls` / `assets` / `prompt` を省略します。必要な場合は `detail: "full"` または `fields: ["status","download_urls","assets","prompt"]` を指定してください。
