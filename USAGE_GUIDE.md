# h3rust 利用手引き（パラメーター・運用リファレンス）

最終更新: 2026-12-07  
対象バイナリ: `C:\work\h3rust\target\release\h3rust.exe`（RTX 5090 / 5070 Ti / 5060 Ti `sm_120a`・RTX 4090 `sm_89` 両対応ファットバイナリ）

---

## 1. クイックスタート

### 環境確認（GPU ID・PCI バス ID 確認）
```powershell
C:\work\h3rust\target\release\h3rust.exe info
```

本機の GPU / PCI バス対応表：
| GPU | PCI バス (`--pci-bus`) | VRAM | 備考 |
|---|---|---:|---|
| **RTX 5090**（ComfyUI `8196`） | `02` | 32 GiB | Qwen3-VL・DiT とも全 50 層 VRAM 常駐（自動オフロード `0`） |
| **RTX 5090**（ComfyUI `8198`） | `04` | 32 GiB | Qwen3-VL・DiT とも全 50 層 VRAM 常駐（自動オフロード `0`） |
| **RTX 4090** | `07` | 24 GiB | Qwen 全常駐 / DiT 自動オフロード（INT8=`22` 層・W6A8=`8` 層・W4A8/NVFP4=`0` 層） |
| **RTX 5060 Ti** | `AF` | 16 GiB | Qwen3-VL (`30+20`)・DiT (`8+42` INT8 / `16+34` W6A8 / `24+26` NVFP4) とも自動ダブルバッファ非同期オフロード |

> **注意**: GPU 実行前に必ず `nvidia-smi` で対象 PCI バスの空きを確認してください。

### 最も標準的な実行例（キーフレーム＋参照画像＋プリビズ＋音声固定＋Phase 1 キャッシュ）
```powershell
$env:H3_COND_CACHE_DIR = "D:\work\h3_cond_cache"

C:\work\h3rust\target\release\h3rust.exe generate `
  --pci-bus 04 `
  --model ref2va `
  --lora "D:\AI\MiniMax-H3\ComfyUI_windows_portable\ComfyUI\models\loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors:1.0" `
  --width 1280 --height 704 --frames 288 --fps 24 `
  --ref-image char_face.png --ref-image char_full.png --ref-image room.png `
  --ref-video previz.mp4 `
  --guide-key "0:key_start.png" `
  --guide-key "-1:key_end.png" `
  --lock-audio-wav cut_audio.wav `
  --prompt-file prompt.txt `
  --express3 `
  --seed 3101 `
  --out output\cut_01
```
- **2 回目以降（シード違い・LoRA 変更・アテンション設定変更のリテイク）**は `H3_COND_CACHE_DIR` に保存されたキャッシュが自動ヒットし、**Phase 1（Video/Audio VAE エンコード＋Qwen3-VL-32B）が 0.1〜0.2 秒で完了**します。

---

## 2. 目的別おすすめパラメーター早見表（277〜294 コマ・1280×704・RTX 5090 実測）

プリビズ追随（横・縦・寄り 3 軸）・キーフレーム PSNR・参照画像・プロンプト拍の 4 軸評価（`cOS-R5` 居間 277f / `cOS-35` 夢だよな 294f、Qwen3-VL FP32 ViT＋FP32 LM 残差＋トークン完全一致版）に基づく推奨表です。

| 目的 | 追加するオプション | キャッシュなし（初回） | キャッシュあり（2 回目以降） | 特徴・使い分け |
|---|---|---:|---:|---|
| *参考：ComfyUI* | *既存 ComfyUI 実行（モデル読込済）* | *実測 654〜705 秒* | *—* | *比較基準（1280×704・277〜294 コマ・5090）* |
| **★ 万能・画質優先本番（B・既定／第 1 推奨）** | **追加不要（既定値そのまま）** *(明示：`--dense-fp8-hq --previz-scale 0.5 --video-vae-int8`)* | **実測 178〜187 秒** *(DiT 145s)* | **実測 161〜168 秒** | **ComfyUI の約 3.7〜4.2 倍高速**。Step 1〜2＝`FP8++` / 最終 Step 3＝厳密 `INT8-QK + BF16-PV`。居間カットのプリビズ追随で ComfyUI/E/D を上回り（縦 `0.161` vs ComfyUI `0.241`）、キー PSNR も最高水準（`30.9` / `28.8`）、プロンプト拍も ComfyUI と一致。迷ったらオプション指定なしでこれ |
| **★ 速度優先・最速ドラフト（A）** | `--dense-fp8` | **実測 157〜168 秒** *(DiT 115.5s)* | **実測 137〜142 秒** | **ComfyUI の約 4.5〜5.1 倍高速**。最終段も `FP8++` 化（B との差 PSNR 38.7〜41.2 dB・目視で見分け困難）。リテイク量産・構図確認向け |
| **★ プリビズ最忠実本番（F・第 1 推奨）** | `--dense-fp8 --previz-scale 0.75` | **実測 214〜227 秒** *(DiT 155〜169s)* | **実測 178〜195 秒** | **ComfyUI の約 2.7〜3.6 倍高速**。プリビズ `0.75` 倍＋100% Dense `FP8++`。**居間・夢だよな両カットのプリビズ 3 軸（横・縦・寄り）すべてで全設定中 1 位**（居間 `0.016 / 0.149 / 0.052` vs ComfyUI `0.031 / 0.241 / 0.083`、夢だよな `0.010 / 0.025 / 0.018`）。動きの大きいカット・カメラワーク重視の本命 |
| **原寸プリビズ・ComfyUI 互換（E）** | `--dense-fp8 --previz-scale 1.0` | **実測 312〜346 秒** *(DiT 256s)* | **実測 280〜304 秒** | **ComfyUI の約 2.1〜2.5 倍高速**。原寸プリビズ（1280×704）＋100% Dense `FP8++`。ComfyUI と同じ引き気味の画作り・完全同一のプリビズ解像度を再現したい場合に使用（D の 2 倍高速） |
| **原寸＋最終段厳密（E-HQ）** | `--previz-scale 1.0` | **約 420〜440 秒** | **約 355〜375 秒** | E の仕上げ最終段だけ厳密 `INT8-QK + BF16-PV` にした高精細版（FP16 VAE にする場合は `--no-video-vae-int8` を追加：+15〜20 秒） |
| **最高忠実度リファレンス（D）** | `--previz-scale 1.0 --no-fp8-pv --no-video-vae-int8` | **実測 583〜620 秒** | **実測 520〜560 秒** | **間引きゼロ・FP8 ゼロ・原寸プリビズ＋FP16 VAE**。ComfyUI との数値差を極限まで詰める比較基準用 |
| **限界最速（疎マスク下書き）** | `--fp8-attn --no-dense-first-step --sparse-tau 1.2 --previz-band-sec 1.5 --no-preview` | **実測 110〜114 秒** | **実測 89〜92 秒** | **ComfyUI の約 6.5〜8.1 倍高速**（5060 Ti で 10.4〜13.4 倍）。全 3 段疎アテンション（絵が変わるため下書き・当たり確認向け） |

> **精度メモ（Qwen3-VL-32B・`H3PC_V2`）**: プロンプト読み込み時の BOM 除去・CRLF→LF 正規化により ComfyUI / `Qwen2Tokenizer` とトークン ID が完全一致し、27 層 ViT・DeepStack・50 層 LM 残差ストリームを FP32 化しているため、プロンプト拍・参照画像追随とも純粋 FP32 基準に対して `mean_cos = 0.9993`（テキスト `0.99998` / Vision 中央値 `0.99995`）で動作します。

### 2-2. 16 GiB VRAM（RTX 5060 Ti / 5070 Ti）＆ 多形式量子化モデルの対応・実測

VRAM 16 GiB 環境では **Qwen3-VL-32B** と **MiniMax H3 DiT** の両方が空き VRAM に応じて自動で 2 スロット非同期ダブルバッファ・オフロードへ切り替わります（追加フラグ不要、RTX 4090 / 5090 側の挙動は一切変わりません）。また DiT チェックポイントはヘッダから量子化形式を自動判別します。

| モデル形式 | ファイル容量 | 自動オフロード（5090 / 4090 / 16 GiB） | 実機ベンチ（RTX 5060 Ti 16 GiB・Preset B） | 備考 |
|---|---:|---|---|---|
| **ComfyUI 標準 INT8 ConvRot**（既定） | 19.5 GiB | `0 / 22 / 42` 層 | `E03-10` 141f（参照 3＋プリビズ＋声）：**261.0 秒**（キャッシュ時 **約 224 秒**） | **16 GiB 最速・第 1 推奨**（CUTLASS INT8 TensorCore GEMM で PCIe 転送を隠蔽） |
| **公式 ComfyUI W6A8 ConvRot**（`--model ref2va-w6a8`） | 14.9 GiB | `0 / 8 / 34` 層 | FL2VA 39f＋Turbo LoRA：**44.0 秒**（16 層常駐＋34 層オフロード、目視検証済） | 公式 `Comfy-Org/MiniMax-H3` 配布。`setup_h3rust.bat --w6a8` で導入可。**RTX 4090 でも 42 層常駐**に改善 |
| **コミュニティ W4A8 ConvRot**（`asym_w4a8_int8`） | 約 10.5 GiB | `0 / 0 / 24` 層 | 自動判別・オンザフライ INT8 展開＋LoRA 再パック対応 | 4-bit Lloyd-Max LUT / カスタムコードブック対応（4090 で全 50 層常駐） |
| **ローカル NVFP4 SVDQuant**（`--model <local_path>`） | 12.0 GiB | `0 / 0 / 26` 層 | `E03-10` 141f：**363.2 秒**（5090 では **94.9 秒**） | 既存のローカル配置ファイルのみ自動判別（`setup_h3rust.bat` では自動取得しません）。BF16 GEMM 実行のため 16 GiB では INT8/W6A8 が高速 |

その他の頻出オプション：
| 目的 | 追加するオプション | 特徴・効果 |
|---|---|---|
| **リテイク最速化（必須推奨）** | `--cond-cache-dir <dir>`（または `H3_COND_CACHE_DIR`） | **完全無劣化**。シード・LoRA・アテンション設定変更のリテイク時に Phase 1（100〜150 秒）を **0.2 秒**に短縮 |
| **RTX 4090 で実行** | `--pci-bus 07` | 自動で最適層数をオフロード（INT8=`22` 層・W6A8=`8` 層、VRAM 約 17.6 GiB ピーク）。調整したい場合は `--offload-layers` |
| **RTX 5060 Ti / 5070 Ti（16 GiB）で実行** | `--pci-bus AF`（単 GPU 時は不要） | Qwen3-VL（`30+20`）と DiT（INT8=`8+42` / W6A8=`16+34`）が自動オフロード。プリセット **B**（`--dense-fp8-hq --previz-scale 0.5 --video-vae-int8`）推奨 |
| **台詞なしカット** | `--silence`（`--dialogue-wav` / `--lock-audio-wav` なし） | 無音をフレーム 0 に固定し、意図せず口が開くのを防止 |

> **ポイント**: `--sparse-tau 0.0` で完全 Dense にしても、既定の `--attn sparse`（SageAttention）のままなら **Attention の INT8 Q·Kᵀ 演算** と **DiT 線形層の ConvRot INT8 GEMM** の 2 つは両方そのまま有効です（Attention の INT8 まで切る場合のみ `--attn exact` を指定）。

---

## 3. 高速化と画質・ComfyUI 一致度のトレードオフ詳細

各パラメーターを変えたときの効果（RTX 5090・1280×704・288 コマ基準、画質への影響が小さい順）：

### 3-1. 画質影響 ゼロ（無劣化で速くなる設定）

| パラメーター | 変更内容 | 速度への効果 | 画質・絵への影響 |
|---|---|---|---|
| `--cond-cache-dir` / `H3_COND_CACHE_DIR` | Phase 1 の 2 段ディスクキャッシュを有効化 | リテイク時の Phase 1（100〜150 秒）が **0.2 秒**に短縮（**−100〜150 秒**） | **完全無劣化**（ビット同一）。シード・LoRA・アテンション設定を変えてもヒット |
| `run-manifest` | 複数カットを 1 プロセスで連続実行 | カット間のモデル再読込・GPU 初期化を削減（**約 −15〜25 秒/カット**） | **完全無劣化** |
| `--no-preview` | 確認用 8-bit 4:2:0 MP4 の同時出力を省略 | NVENC 負荷を軽減（**約 −3〜8 秒**） | **完全無劣化**（10-bit 4:4:4 原本はそのまま） |
| `--torch-rng`（既定 ON） | PyTorch CPU `MT19937` 初期ノイズ | **0 秒** | ComfyUI と初期ノイズを一致させる（画質差なし・再現性のみ） |

### 3-2. 画質影響 極小〜小（構図や動きはほぼ変わらず、質感・細部にわずかに効く）

| パラメーター | 変更内容 | 速度への効果（DiT 3 段） | 画質・絵への影響 |
|---|---|---|---|
| `--attn sparse`（既定） vs `exact` | INT8 SageAttention（Q·Kᵀ INT8） vs 純 BF16 FlashAttention | `sparse`（`tau=0.0` Dense 時）は `exact` 比で **約 1.8〜2.2 倍高速** | **極小**（PSNR ~45〜50 dB、ComfyUI で SageAttention 有効時とほぼ同等） |
| `--fp8-pv` / `--fp8-pv-step0`（既定） / `--no-fp8-pv` | P·V 行列積の精度（FP8 E4M3 vs BF16） | 全段 `--fp8-pv` にすると `--no-fp8-pv` 比で **約 −25〜28%**（Dense 1 段あたり約 −40〜85 秒） | **小**。Smooth-V＋2 段 FP32 累積付き。`--fp8-pv-step0`（既定）は細部を描く Step 2〜3 を BF16 に保つ折衷案 |
| `--pv-skip`（既定 `-10.0` / 無効 `-1000`） | 重み $2^{-10} \approx 0.001$ 未満のブロックの P·V 計算を動的スキップ（FP8-PV 時のみ有効） | FP8-PV からさらに **約 −5〜12%** | **極小〜小**。`-10.0` はほぼ不可視だが、`-6`〜`-8` に上げすぎると微細ノイズが増える |
| `--lora ...`（既定 ComfyUI 互換マージ） vs `:bypass` / `:merge` | LoRA を ComfyUI v0.42+ DynamicVRAM 互換（BF16 加算＋ConvRot INT8 確率的再量子化）で焼き込むか、BF16 バイパス（`:bypass`）または FP32 マージ（`:merge`）にするか | 既定の ComfyUI 互換マージは実行時オーバーヘッドゼロ（`:bypass` 比 **約 −3〜6%**） | **プリビズ追随性に直結（大）**。Turbo 4-step LoRA は既定の ComfyUI 互換 BF16 マージで ComfyUI と同等のプリビズ追随・構図一致を実現 |

### 3-3. 画質影響 中〜大（構図・カメラワーク・遠距離の整合性に直接効く）

| パラメーター | 変更内容 | 速度への効果（DiT 3 段） | 画質・絵への影響 |
|---|---|---|---|
| **`--sparse-tau`**（既定 `0.75` / Dense `0.0`） | Step 2〜3 で 64 トークン単位の粗スコアが低い遠距離ブロックを間引く | `0.0 → 0.75` で Step 2〜3 が **約 1.8〜2.1 倍高速**（3 段合計 **約 −30〜35%**）。`1.0〜1.2` でさらに −10% | **大（ComfyUI との絵・構図差の主因）**。目・キー・前後±2フレームは保護されるが、長距離の背景（ランプ等）やカメラ距離、数秒先の動作予兆が落ちやすく 3-step の軌道がズレる |
| **`--previz-band-sec`**（既定 `2.0` / 無効 `0`） | 疎ステップ時、フル尺プリビズの「現在時刻から ±N 秒より遠い部分」を間引く | `0 → 2.0` で Step 2〜3 が **約 −10〜18%**（プリビズ長尺時ほど効く） | **中**。時刻一致±1フレームと粗アンカーは残るが、シーン全体を通した背景・カメラ維持の参照は減る |
| **`--dense-first-step`**（既定 ON） vs `--no-dense-first-step` | Step 0（`sigma=1.0`）を Dense にするか Sparse にするか | OFF にすると Step 0 が **約 1.8 倍高速**（合計 **約 −20〜25%**） | **大**。Step 0 で全体の構図と動きが決まるため、OFF にすると破綻・跳びリスクが跳ね上がる（ドラフト専用） |
| **`--ref-image-size`**（既定 `match` / `max`） | 参照画像の解像度（出力面積に合わせるか、短辺 2048 上限か） | `max` は参照トークン増で **＋10〜30% 遅くなる** | **中**。小物の細部再現には有利だが VRAM も増える |
| **`--preset` / `--steps`**（既定 `express3` = 3 段） | ステップ数（3 / 4 / 8） | ステップ数にほぼ正比例（4 段は 3 段の約 1.33 倍） | **大**。モデル・LoRA 推奨（Express 3 / Turbo 4）に合わせるのが基本 |

---

## 4. サブコマンド一覧

| コマンド | 用途 |
|---|---|
| `h3rust info` | 認識している CUDA GPU・PCI バス ID・SM・空き VRAM を一覧表示 |
| `h3rust reset-gpu <--pci-bus <hex> \| --device <id>>` | 対象 GPU のみへ軽量カーネル＋同期＋`cudaDeviceReset()` を実行（強制終了後の 100% 張り付きを約 0.1 秒で解除） |
| `h3rust generate [options]` | 単発カット生成（Phase 1 → 2 → 3 一括実行） |
| `h3rust worker [--pci-bus <hex> \| --device <id>]` | **常駐ワーカーモード**（DiT＋LoRA を GPU に維持し、stdin/stdout 経由で複数ジョブを連続実行。Web Studio・LLM ハーネス／MCP 連携向け） |
| `h3rust run-manifest <project.json> [--device <id> \| --pci-bus <hex>] [--cancel-file <path>]` | 複数カット一括ウォーム実行（モデル再ロード 0 秒・共通参照自動キャッシュ） |
| `h3rust bench-attn [--pci-bus <hex> \| --device <id>]` | Exact BF16 / BF16-PV / FP8-PV / PV-Skip の精度・TF/s ベンチマーク |
| `h3rust bench-encode [options]` | Video VAE エンコーダ単体ベンチ（`H3_VAE_ENC_LEGACY=1` で旧版比較可） |
| `h3rust bench-load <safetensors_path> [device_id]` | Safetensors 8 並列 NVMe → VRAM 転送速度計測 |
| `h3rust bench-gemm` | CUTLASS INT8 GEMM スループット計測 |

---

## 5. `generate` 全パラメーターリファレンス

### 5-1. モデル・LoRA

| オプション | 引数 | 既定値 | 説明 |
|---|---|---|---|
| `--model` | `ref2va \| ref2va-w6a8 \| fl2va \| fl2va-w6a8 \| <path>` | `ref2va` | DiT チェックポイント（INT8 ConvRot・公式 W6A8・W4A8・ローカル NVFP4 を自動判別。`ref2va`/`fl2va` 指定時に INT8 が無く W6A8 があれば自動フォールバック） |
| `--qwen` | `<path>` | ComfyUI 既定パス | Qwen3-VL-32B NVFP4 safetensors |
| `--video-vae` | `<path>` | ComfyUI 既定パス | Video VAE FP16 safetensors |
| `--audio-vae` | `<path>` | ComfyUI 既定パス | Audio VAE FP32 safetensors |
| `--tokenizer` | `<dir>` | ComfyUI 既定パス | Qwen トークナイザディレクトリ |
| `--lora` | `<path>[:strength][:comfy\|:bypass\|:merge]` | なし（複数指定可） | LoRA を適用。既定（`:comfy`）は **ComfyUI v0.42+ DynamicVRAM 互換 BF16 焼き込みマージ**（プリビズ追随性・構図が ComfyUI と一致・実行時オーバーヘッドゼロ）。`:bypass` で BF16 バイパス、`:merge` で FP32 確率的丸めマージ |

### 5-2. プロンプト・解像度・尺

| オプション | 引数 | 既定値 | 説明 |
|---|---|---|---|
| `--id` | `<str>` | `cut_001` | ログ・ダンプ出力用のカット ID |
| `--prompt` | `<text>` | `""` | 生成プロンプト（`<Picture 1>`, `<Video 1>`, `<Audio 1>` 等のタグを使用） |
| `--prompt-file` | `<path>` | なし | UTF-8 テキストファイルからプロンプトを読み込み（日本語・改行のシェル崩れ回避） |
| `--negative-prompt` | `<text>` | なし | ネガティブプロンプト（`--cfg > 1.0` の場合に使用） |
| `--width` | `<px>` | `1280` | 出力幅（**32 の倍数**） |
| `--height` | `<px>` | `704` | 出力高さ（**32 の倍数**） |
| `--frames` | `<n>` | `124` | 出力フレーム数（24 fps 基準。モデル仕様の **`17k + 5` グリッド**へ自動切り上げ：通常 `〜362`、`--context-windows` 有効時は長尺連続生成に対応） |
| `--fps` | `<n>` | `24` | フレームレート（MiniMax H3 標準は `24`） |

### 5-3. 参照動画・参照画像・キーフレーム・音声

| オプション | 引数 | 既定値 | 説明 |
|---|---|---|---|
| `--ref-video` | `<path>` | なし（最大 3 本・複数可） | 参照動画 / グレープリビズ動画（24 fps・`17k+5` へ切り下げ整合） |
| `--ref-video-audio` | `<1-based-idx>:<path>` | なし（複数可） | 指定番号（1 始まり）の `--ref-video` に対応する音声トラック |
| `--ref-image` | `<path>` | なし（最大 9 枚・複数可） | 参照画像（キャラ全身・顔アップ・背景部屋等。プロンプトで `<Picture 1>..` として参照） |
| `--ref-image-size` | `match \| max` | `match` | 参照画像リサイズ方針（`match`＝出力面積に縮小合わせ、`max`＝短辺 2048px 上限・高精細だがトークン増） |
| `--ref-image-scale` | `<f32>` | `1.0` | `--ref-image` の Video VAE エンコード空間倍率（`0.25..=1.0`、既定 `1.0`＝変更なし）。Qwen3-VL の視覚入力は元の解像度を維持したまま、DiT 側の `RefImage` トークン数のみを削減（例：`0.5` で 1/4 トークン化）して参照過支配や色移りを緩和 |
| `--first-key` | `<path>` | なし | フレーム 0 の開始キーフレーム（`AddGuide`、参照画像とは別枠） |
| `--last-key` | `<path>` | なし | 最終フレームの終了キーフレーム（`AddGuide`） |
| `--guide-key` | `<frame_idx>:<path>` | なし（複数可） | 任意フレーム位置のキーフレーム固定（`MiniMaxH3AddGuide` 互換。負数は末尾からの指定、例 `-1:end.png`） |
| `--guide-video` | `<path>` | なし | 前カット動画の末尾 N フレーム（映像＋音声）をフレーム 0 の連続アンカー（マルチフレーム動画＋音声 latent ガイド）として引き継ぎ |
| `--guide-video-frames` | `<n>` | `22` | `--guide-video` で末尾から切り出すフレーム数（`17k+5` グリッド整合、既定 `22` = 約 0.92 秒） |
| `--dialogue-wav` | `<path>` | なし | フレーム 0 から固定する台詞 WAV（`AddGuide CondAudio`） |
| `--lock-audio-wav` | `<path>` | なし | ターゲット音声 latent を WAV に完全固定（`EP07H3LockAudio` 互換：`noise_mask=0, t_a=1.0`。`--dialogue-wav` / `--silence` と排他） |
| `--ref-audio` | `<path>` | なし（最大 3 本・複数可） | 独立参照音声（声質参照など） |
| `--silence` | フラグ | OFF | 無音をフレーム 0 へ固定（台詞なしカットで口を閉じたまま維持） |
| `--fl2va-mode` | フラグ | OFF | 参照アイテムなし時に `--first-key`/`--last-key` を FL2VA の `<Picture>` 視覚入力としても Qwen へ渡す |
| `--strict-ref-guard` | フラグ | OFF（`H3_STRICT_REF_GUARD=1` で ON） | `ref2va` モデル（特に `ref2v_turbo` LoRA 併用）を視覚参照ゼロ・キーフレームゼロの純 T2V で起動した場合、または `fl2va` と参照画像/`ref2v_turbo` を混在させた場合に GPU 初期化・モデル読込前にエラー終了（既定は `stderr` へ `[WARN]` 警告出力） |

> **注意（`ref2va` での `refs=0` 実行について）：** `ref2va` チェックポイント＋`ref2v_turbo` LoRA を視覚参照（`--ref-image` / `--ref-video`）もキーフレーム（`--first-key` / `--last-key` / `--guide-key` / `--guide-video`）も無しで実行すると、学習分布外（OOD）となり画面上端の帯・格子ノイズや縦筋が出やすくなります（`--silence` 等の音声条件のみでは防げません）。純 T2V では `--model fl2va` を使うか、`--first-key` / `--ref-image` を指定してください。自動化パイプラインでは `--strict-ref-guard` または `H3_STRICT_REF_GUARD=1` の有効化を推奨します。

### 5-4. サンプリングスケジュール・ノイズ

| オプション | 引数 | 既定値 | 説明 |
|---|---|---|---|
| `--preset` | `express3 \| turbo4 \| turbo8` | `express3` | プリセット切替（`express3`＝`ManualSigmas 1.0,0.96,0.706,0.0` + `euler`、`turbo4`/`turbo8`＝`res_multistep` + `simple`） |
| `--express3` | フラグ | 既定 ON | `--preset express3` のショートカット |
| `--sigmas` | `<list>` | `1.0,0.96,0.706,0.0` | 任意の `ManualSigmas` カンマ区切り指定（例 `"1.0,0.96,0.706,0.0"`） |
| `--steps` | `<n>` | `3` | ステップ数（`--sigmas` 未指定時に `express3` を上書きして通常スケジューラを使用） |
| `--sampler` | `euler \| res_multistep` | `euler` | サンプラー選択 |
| `--scheduler` | `simple \| beta \| normal` | `manual` | スケジューラ選択（`--sigmas` なし時に使用） |
| `--cfg` | `<f32>` | `1.0` | CFG スケール（Turbo / Express3 では `1.0`） |
| `--shift-video` | `<f64>` | `12.0` | 動画フローシフト（`ModelSamplingAV`） |
| `--shift-audio` | `<f64>` | `3.0` | 音声フローシフト（`ModelSamplingAV`） |
| `--denoise` | `<f64>` | `1.0` | デノイズ強度（`0.0..1.0`） |
| `--visual-cond-noise-aug` | `<f64>` | `0.999` | 映像条件ノイズ付加レベル（ComfyUI `VISUAL_COND_TIMESTEP` 準拠、`1.0` で無効） |
| `--ref-cond-noise-aug` | `<f64>` | 未指定（`--visual-cond-noise-aug` を継承） | `--ref-image` 専用の条件ノイズ付加レベル（`0.0..=1.0`）。`--first-key`（`CondVideo`）や `--ref-video` プリビズ（`RefVideo`）を `0.999` で鮮明に保ったまま、参照画像のコピー過多や色移りだけを緩和したい場合に `0.92〜0.96` 等を指定 |
| `--audio-cond-noise-aug` | `<f64>` | `1.0` | 音声条件ノイズ付加レベル（ComfyUI `AUDIO_COND_TIMESTEP` 準拠、`1.0` で無効） |
| `--ref-rope-t-gap` | `<f64>` | `0.0` | 実験的フラグ：参照ブロックとターゲット映像/音声・キーフレーム間の時間 RoPE 追加ギャップ（`0.0..=64.0`、既定 `0.0`＝完全互換）。中央配置の `--ref-image` がフレーム 0 中央へ空間コピーされる現象の緩和検証用（例：`2.0` / `4.0`） |
| `--no-cond-noise-aug` | フラグ | OFF | 映像・音声ともに条件ノイズ付加を無効化（両方 `1.0`） |
| `--seed` | `<u64>` | `42` | 乱数シード |
| `--torch-rng` | フラグ | **ON（既定）** | ComfyUI / PyTorch CPU `MT19937` 完全互換の初期ノイズ RNG を使用 |
| `--legacy-rng` | フラグ | OFF | 旧 SplitMix64 初期ノイズ RNG を使用 |

### 5-5. アテンション・高速化・画質制御

| オプション | 引数 | 既定値 | 説明 |
|---|---|---|---|
| `--attn` | `fp8-hq \| fp8 \| sparse \| exact` | `fp8-hq` | `fp8-hq`＝`--dense-fp8-hq`（既定・100% Dense FP8++＋最終段 BF16）、`fp8`＝全段 Dense FP8++、`sparse`＝INT8 SageAttention、`exact`＝Exact BF16 FlashAttention |
| `--dense-fp8` | フラグ | OFF | **100% Dense 全コマプリビズ＋全段 `mma_fp8.mma_fp8`**（`--fp8-attn --sparse-tau 0 --previz-band-sec 0 --pv-skip -1000` の一括指定） |
| `--dense-fp8-hq` | フラグ | **ON（既定）** | **100% Dense ハイブリッド HQ**：初期〜中間ステップを `mma_fp8.mma_fp8`、仕上げの最終ステップを厳密 `INT8-QK / BF16-PV` で実行（エッジ鮮鋭度 97〜99% 維持＋約 1.45 倍高速） |
| `--fp8-attn` | フラグ | OFF | 全ステップで **FP8 QK + FP8 PV（FP16 TensorCore 累算＋2段 FP32 累算、`mma_fp8.mma_fp8`）** を使用（`--sparse-tau` と併用可） |
| `--previz-scale` | `<f32>` | **`0.5`** | `--ref-video` プリビズの空間解像度倍率（アスペクト比歪みを最小化する 32px 倍数へ自動調整）。既定 `0.5`（640×352）で全コマを保持したまま 1/4 トークン化（原寸にする場合は `1.0`、最忠実 F は `0.75`） |
| `--video-vae-int8` / `--no-video-vae-int8` | フラグ | **ON（INT8）** | Phase 3 Video VAE デコーダ（ViT3D 36 層）を **融合 W8A8 CUTLASS INT8** で実行（既存 FP16 モデルから起動時 GPU 動的量子化・追加ファイル不要、FP16 比 34.5s → **18.9s**・PSNR **51.78 dB** / SSIM **0.9965**）。厳密 FP16 へ戻す場合は `--no-video-vae-int8` |
| `--sparse-tau` | `<f32>` | **`0.0`（Dense）** | ブロック疎マスクの閾値係数。**`0.0`（既定）で全ステップ完全密（Dense）**、`0.75` が高画質疎、`1.0〜1.2` で限界最速化 |
| `--dense-head-blocks` | `<n>` | `32` | 疎マスク有効時の先頭常時密ブロック数の最低保証（※`blk_meta == -2` により全 Text・全 RefImage・全 Keyframe・全 Audio・Target Video 前後±2潜在フレーム・時刻一致 Previz ±1潜在フレームが自動 100% 保護されます） |
| `--dense-first-step` | フラグ | **ON（既定）** | 疎マスク有効時（`--sparse-tau > 0`）、Step 0（`sigma=1.0`）を密（Dense）アテンションで実行し、構図・動きの破綻を防止 |
| `--no-dense-first-step` | フラグ | OFF | `--sparse-tau > 0` 時に Step 0 から疎アテンションを使用（限界最速・ドラフト向け） |
| `--fp8-pv-step0` | フラグ | OFF | 旧ハイブリッドモード：Step 0 のみ INT8-QK/FP8-PV、Step 2〜3 は厳密 BF16 PV |
| `--fp8-pv` | フラグ | OFF | 全ステップで INT8-QK + FP8 (`E4M3`) PV を使用 |
| `--no-fp8-pv` | フラグ | OFF | 全ステップで厳密 **INT8-QK + BF16 PV** を使用（最高忠実度リファレンス用） |
| `--pv-skip` | `<f32>` | **`-1000`（無効）** | SpargeAttn 動的 PV-Skip の log2 閾値（`--fp8-pv` / `--fp8-pv-step0` 時に `-10.0` 等で有効化。`-1000` で完全無効） |
| `--previz-band-sec` | `<f32>` | **`0.0`（無効）** | 案 3A Previz 時間帯疎マスクの片側幅（秒）。疎ステップ時に `1.5〜2.0` 等を指定して遠距離時間ブロックを間引く。既定 `0.0`（無効） |

### 5-5b. 長尺 Context Windows（任意・既定 OFF）

通常カット（5〜15 秒）は既定 OFF で従来どおり一括サンプリングします。長尺の連続ワンカット（15〜65 秒など）を撮る場合のみ `--context-windows` を有効化してください（独自クリーンルーム実装・Apache-2.0）。

| オプション | 引数 | 既定値 | 説明 |
|---|---|---|---|
| `--context-windows` / `--no-context-windows` | フラグ | **OFF** | スライディングウィンドウによる長尺連続生成を有効化（Phase 1: 窓ごとの逐次生成＋前窓クリーン `x0` 先頭アンカー＆キャリーロック・ランプブレンド → Phase 2: 全窓ピラミッド加重の協調 MultiDiffusion 仕上げ。参照動画 `--ref-video` の Qwen3-VL ビジョン入力と DiT latent、および指定コマキーフレーム `--guide-key` は自動で各窓の時間帯 `[f_start, f_end)` へスライスされます） |
| `--cw-length` | `<n>` | `209` | 各ウィンドウのフレーム長（`17k+5` 整合、既定 `209` = 8.71 秒 / 62 潜在フレーム） |
| `--cw-overlap` | `<n>` | `39` | 隣接ウィンドウ間のオーバーラップ長（`17k+5` 整合、既定 `39` = 1.63 秒 / 12 潜在フレーム。ストライド = `cw_length - cw_overlap` = `170`f = 17 の倍数で位相ズレゼロ） |
| `--cw-carry` | `<n>` | `22` | Phase 1 逐次生成で前窓から厳密キャリーロックする先頭フレーム数（既定 `22` = 7 潜在フレーム、残りの重なり区間は線形ランプブレンド） |
| `--cw-seq-steps` | `<n>` | 自動 | Phase 1 の逐次ステップ数（未指定時は総ステップ数に応じて自動決定：8 ステップ時は `5` 逐次＋`3` 協調仕上げ、16 ステップ時は `10`＋`6`）。推奨は `Turbo8`（8 ステップ）または 16 ステップ以上 |
| `--cw-prompt` | `<text>` | なし（複数可） | ウィンドウごとの個別プロンプト（指定回数＝窓番号順、不足時は最後のプロンプトを再利用） |
| `--cw-prompt-file` | `<path>` | なし（複数可） | `--cw-prompt` の UTF-8 ファイル指定版（複数指定可） |
| `--cw-config` | `<path.json>` | なし | ウィンドウ別の統合 JSON 設定（`[{"prompt":"...","ref_images":[...],"ref_videos":[...]}, ...]`）。未指定項目はグローバル設定／自動スライスへフォールバック |

### 5-6. キャッシュ・GPU・出力・デバッグ

| オプション | 引数 | 既定値 | 説明 |
|---|---|---|---|
| `--cond-cache-dir` | `<dir>` | 環境変数 `H3_COND_CACHE_DIR` | Phase 1 ディスクキャッシュ保存先（フル `PreparedCut` `.h3pc` ＋ アセット別 Video VAE latent `.h3ml` ＋ 無音 Audio VAE latent `.h3sa`） |
| `--out` | `<prefix>` | `output/h3_cut` | 出力ファイル接頭辞。`<prefix>_master_10bit444.mp4` / `<prefix>_preview_8bit420.mp4` / `<prefix>.wav` を書き出し |
| `--no-preview` | フラグ | OFF | 8-bit 4:2:0 H.264 プレビュー動画の書き出しを省略（10-bit 4:4:4 原本と WAV のみ出力） |
| `--video-only` | フラグ | OFF | Phase 3 の Audio VAE デコード、`.wav` 出力、MP4 への AAC 音声多重化を省略（映像のみ MP4 出力・VRAM 約 0.8–1.0 GiB 削減）。`--silence` + `--cond-cache-dir` 併用時は `.h3sa` 無音キャッシュにより 2 回目以降の Phase 1a Audio VAE 読込もスキップ |
| `--qc-sheet` | `<path\|auto>` | なし（OFF） | デコード済み RGB フレームからネイティブ QC コンタクトシートを書き出し（`.jpg`/`.png`/`.webp` 対応、`auto` で `<out>_qc_sheet.jpg`、`{id}` 展開対応、NVENC と並列出力） |
| `--qc-grid` | `<CxR>` | `4x2` | QC コンタクトシートのグリッド列数×行数（各 `1..=12`、最大 `64` タイル） |
| `--qc-tile-width` | `<px>` | `0`（自動） | 1 タイルの幅（`0`＝`min(width, 480)`、`>= 64` の偶数に自動丸め） |
| `--no-qc-labels` | フラグ | OFF（ラベル ON） | 各タイル左上の 5×7 フレーム番号・秒数ラベル（`f000 0.0s`）を非表示にする |
| `--device` | `<id>` | 自動（5090 優先） | CUDA デバイス番号を直接指定 |
| `--pci-bus` | `<hex>` | なし | PCI バス ID（16 進数：`02`, `04`, `07`, `AF` 等）で GPU を厳密ピン留め |
| `--cancel-file` | `<path>` | なし | 指定ファイルが作成されたら現在実行中の 1〜2 層を終えて `cudaDeviceReset()` で安全終了 |
| `--offload-layers` | `<n>` | 自動（形式・VRAM 別に最適決定） | DiT 50 層のうちピン留めホスト RAM へオフロードする末尾層数（INT8: 5090=`0`/4090=`22`/16GB=`42`、W6A8: `0`/`8`/`34`、W4A8: `0`/`0`/`24`） |
| `--init-noise-v` | `<bin>` | なし | f32 初期動画ノイズバイナリを外部注入（厳密 PSNR 検証用） |
| `--init-noise-a` | `<bin>` | なし | f32 初期音声ノイズバイナリを外部注入（厳密 PSNR 検証用） |
| `--dump-latent-dir` | `<dir>` | なし | 生成した video/audio latent とデコード RGB/WAV バイナリを保存 |
| `--skip-decode` | フラグ | OFF | DiT サンプリング完了後に停止（VAE デコード・FFmpeg 書き出しをスキップ） |

---

## 6. `run-manifest`（`project.json`）仕様

複数カットを 1 回の起動で連続処理する推奨モードです。プロジェクト共通設定をルートに書き、カット固有の上書きを `cuts[]` に記述します。

```json
{
  "model": "ref2va",
  "loras": [
    {
      "path": "D:\\AI\\MiniMax-H3\\ComfyUI_windows_portable\\ComfyUI\\models\\loras\\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
      "strength": 1.0,
      "merge": false
    }
  ],
  "width": 1280,
  "height": 704,
  "fps": 24,
  "preset": "express3",
  "dense_fp8_hq": true,
  "previz_scale": 0.5,
  "video_vae_int8": true,
  "torch_rng": true,
  "cond_cache_dir": "D:\\work\\h3_cond_cache",
  "shared_ref_images": ["char_face.png", "char_full.png", "room.png"],
  "cuts": [
    {
      "id": "cut01",
      "frames": 124,
      "seed": 3101,
      "prompt": "...",
      "ref_videos": ["previz_01.mp4"],
      "guide_keys": [[0, "cut01_start.png"], [-1, "cut01_end.png"]],
      "lock_audio_wav": "cut01.wav",
      "out_prefix": "output/cut01"
    }
  ]
}
```

- `fp8_pv_mode`（または `fp8_pv`）: `"fp8++_hq"`（既定・`--dense-fp8-hq`）/ `"fp8++"`（`--dense-fp8`）/ `"step0"`（旧ハイブリッド）/ `"all"`（または `true`）/ `"off"`（または `false`）
- `dense_fp8`: `true` で 100% Dense `mma_fp8.mma_fp8` を一括指定（`--dense-fp8` 相当）
- `dense_fp8_hq`: `true`（既定）で 100% Dense ハイブリッド HQ を一括指定（`--dense-fp8-hq` 相当）
- `previz_scale`: プリビズの空間解像度倍率（既定 `0.5`、`--previz-scale` 相当）
- `video_vae_int8`: `true`（既定）で Phase 3 Video VAE デコーダを融合 W8A8 CUTLASS INT8 実行（`false` で厳密 FP16）
- `video_only`: `true` で Phase 3 の Audio VAE デコード・`.wav` 出力・MP4 への AAC 音声多重化を省略（既定 `false`、`cuts[]` ごとの混在・上書きにも対応）
- `guide_keys`: `[frame_idx, path]`（または `[path, frame_idx]`）の配列
- `qc_sheet` / `qc_grid` / `qc_tile_width` / `qc_labels`: ネイティブ QC コンタクトシート出力設定（ルート指定時は全カットに適用；`"auto"` で `<out_prefix>_qc_sheet.jpg`、`{id}` テンプレート対応、複数カットで固定パス指定時は拡張子前に `_<cut.id>` を自動付与）
- `guide_video` / `guide_video_frames`: 継続アンカー動画（末尾 N フレーム＋音声、既定 `22` フレーム）
- `save_chain_frames`: `true`（または CLI `--save-chain-frames`）で、カット間で引き継いだフレームを `<prev.out_prefix>_chain_f<idx>.png` としても保存
- `cuts[]` 内で指定できるカット別上書き：`preset`, `width`, `height`, `frames`, `steps`, `sampler`, `scheduler`, `sigmas`, `dense_first_step`, `fp8_pv` / `fp8_pv_mode`, `dense_fp8`, `dense_fp8_hq`, `previz_scale`, `video_vae_int8`, `torch_rng`, `pv_skip_log2`, `previz_band_sec`, `cond_cache_dir`, `visual_cond_noise_aug`, `ref_cond_noise_aug`, `audio_cond_noise_aug`, `no_cond_noise_aug`, `ref_image_scale`, `ref_rope_t_gap`, `fl2va_mode`, `strict_ref_guard`, `seed`, `ref_images`（`shared_ref_images` に追加）, `ref_videos`, `ref_audios`, `first_key`, `last_key`, `guide_keys`, `guide_video`, `guide_video_frames`, `dialogue_wav`, `lock_audio_wav`, `silence`, `video_only`, `skip_decode`, `out_prefix`, `qc_sheet`, `qc_grid`, `qc_tile_width`, `qc_labels`（ルート既定値としても指定可能）

### 6-1. カット間ネイティブ連結（`cut:<id>:<selector>` + Wave Scheduling）

`cuts[]` 内の画像・動画パスに仮想参照 `cut:<id>:<selector>` を記述すると、`h3rust run-manifest` が **GPU 初期化前に DAG（依存グラフ）を静的検証**し、トポロジカルな Wave（波）単位で連続実行します。Wave 間では LoRA マージ済み DiT を pinned RAM スナップショットに保持して再利用するため、外部 FFmpeg 切り出しやプロセス再起動（約 15〜16 秒の DiT 再読込）なしでシームレスに連結できます。`cut:` 参照を含まない既存マニフェストは従来と完全に同じ 1 Wave 経路で実行されます。

| 参照構文 | 意味 | 指定可能フィールド |
|---|---|---|
| `cut:<id>:last` | 対象カットの最終デコードフレーム（`frame:-1` の別名） | `first_key`, `last_key`, `guide_keys`, `ref_images` |
| `cut:<id>:first` | 対象カットの先頭フレーム（`frame:0` の別名） | `first_key`, `last_key`, `guide_keys`, `ref_images` |
| `cut:<id>:frame:<isize>` | 0 始まりまたは負の末尾相対フレーム番号（`17k+5` 整列後フレーム範囲内） | `first_key`, `last_key`, `guide_keys`, `ref_images` |
| `cut:<id>:sec:<f64>` | 秒指定（`round(sec * prev.fps)`、負値・尺超過はエラー） | `first_key`, `last_key`, `guide_keys`, `ref_images` |
| `cut:<id>:master` | 書き出し済み `<prev.out_prefix>_master_10bit444.mp4` への参照 | `guide_video`, `ref_videos` |

```json
{
  "model": "ref2va-w6a8",
  "loras": ["turbo:1.0"],
  "width": 1280,
  "height": 704,
  "fps": 24,
  "cond_cache_dir": "D:\\work\\h3_cond_cache",
  "shared_ref_images": ["char_sheet.png"],
  "cuts": [
    {
      "id": "cut01",
      "frames": 124,
      "seed": 3101,
      "first_key": "shot01_start.png",
      "prompt": "Character opens the wooden door...",
      "out_prefix": "out/shot01"
    },
    {
      "id": "cut_broll",
      "frames": 73,
      "seed": 3102,
      "first_key": "broll_start.png",
      "prompt": "Close-up of glowing compass...",
      "out_prefix": "out/broll"
    },
    {
      "id": "cut02",
      "frames": 124,
      "seed": 3103,
      "first_key": "cut:cut01:last",
      "ref_images": ["cut:cut01:sec:0.30"],
      "prompt": "Continuing smoothly, character steps inside...",
      "out_prefix": "out/shot02"
    }
  ]
}
```

- 上記の例では `cut01` と独立な `cut_broll` が **Wave 0**、依存する `cut02` が **Wave 1** で実行されます。
- 循環参照・自己参照・未定義 ID・重複 ID・`skip_decode: true` カットへの参照・フレーム範囲外・`shared_ref_images` 内の `cut:` 参照は、CUDA 初期化前に即座にエラー終了します。

---

## 6-2. `worker` 常駐モード（GPU モデル維持・LLM ハーネス／MCP 連携）

`h3rust worker` は **1 プロセス常駐して LoRA マージ済み MiniMax H3 DiT モデルを GPU VRAM に保持**し、2 回目以降の DiT ディスク読込（約 7 秒）＋ LoRA 適用（約 8.5 秒）＝ **計約 15〜16 秒のオーバーヘッドを省く**ための常駐モードです。  
外部依存ゼロの **1 行テキスト＋JSON（stdin/stdout パイプ）プロトコル**で動作するため、`h3rust Web Studio` だけでなく Python / Node.js / Rust 製の **LLM エージェントハーネスや MCP サーバー**からもそのまま呼び出せます。

### 起動方法
```powershell
# 指定 PCI バスの GPU にピン留めして常駐起動（他 GPU の CUDA コンテキストは一切作成しません）
C:\work\h3rust\target\release\h3rust.exe worker --pci-bus 07

# またはデバイス番号指定
C:\work\h3rust\target\release\h3rust.exe worker --device 0
```
起動して GPU コンテキストの準備が整うと、stdout に以下の 1 行を出力してコマンド待ちに入ります。
```text
@@H3_WORKER_READY 0 NVIDIA GeForce RTX 4090
```

### stdin / stdout プロトコル仕様
1 コマンド = 1 行（UTF-8・改行＋flush）で送信します。

| stdin コマンド | 動作 | stdout 応答（終了マーカー） |
|---|---|---|
| `RUN <JSON配列>` | `h3rust generate` と同一の CLI 引数配列で 1 カット生成を実行（先頭の `"generate"` は省略可）。実行中は通常ログが逐次 stdout に出力される | `@@H3_JOB_DONE ok`<br>`@@H3_JOB_DONE cancelled`（`--cancel-file` 停止時）<br>`@@H3_JOB_DONE err <メッセージ>` |
| `UNLOAD` | 常駐中の DiT モデル全ウェイト（GPU VRAM＋オフロード層／退避ピン留め RAM）を即時解放し GPU 同期 | `@@H3_UNLOADED` |
| `PING` | ワーカーの死活確認 | `@@H3_PONG` |
| `QUIT`（または stdin EOF） | 全モデル解放 → `cudaDeviceSynchronize()` → **`cudaDeviceReset()`** を実行してプロセス終了 | プロセス終了（終了コード `0`） |

### モデルの維持・自動退避・モデル解放の仕組み
- **Phase 1 キャッシュヒット時（シード変更・ステップ調整等）**：Qwen3-VL を起動しないため、GPU 上の DiT を **0.000 秒でそのまま再利用**して即サンプリングを開始します。
- **イミュータブル・ピン留め RAM スナップショット＋遅延アンパーク（Lazy Unpark）**：
  - Phase 1 キャッシュミス時（新規プロンプト・画像変更）や VRAM 余裕が少ない Phase 3 デコード時（**INT8 VAE は空き VRAM 11.8 GiB 未満、FP16 VAE は空き VRAM 9.5 GiB 未満**で自動発動）は、LoRA マージ済み DiT の連続ウェイト領域（`arena.buf`）をピン留めホスト RAM へ退避して Qwen3-VL / VAE を安全に実行します。
  - 初回退避時にピン留め RAM 上へ不変スナップショットを 1 度作成して保持するため、**2 回目以降の再退避は GPU バッファ解放のみ（約 5〜60 ms）**で完了し、復帰も次の Phase 2 開始直前まで遅延（不要な往復コピーを排除）されます。
  - 復帰時の GPU メモリ確保（`GpuBuf::try_alloc`）に失敗した場合もクラッシュせず自動で退避バッファを破棄して通常読込へフォールバックするため、**RTX 5060 Ti (16 GiB) / RTX 4090 (24 GiB) / RTX 5090 (32 GiB) の全環境で OOM なく安全に連続稼働**します。
- **モデル／LoRA／`--offload-layers` を変えた場合**：キャッシュキー不一致を検出して古い DiT を自動アンロードし、新しいモデルをロード・常駐します。
- **明示的なモデル解放（`UNLOAD` と `QUIT` の使い分け）**：
  - **`UNLOAD`**：DiT の GPU VRAM（11〜20 GiB）およびピン留め RAM を `cudaFree` / `cudaFreeHost` で全解放します。同じ GPU で後ほど別ジョブを投げる前提で、CUDA コンテキスト（約 300〜500 MiB）のみ残します。
  - **`QUIT`（または stdin クローズ）**：ワーカープロセスごと終了し `h3_ctx_destroy()` → `cudaDeviceReset()` を実行するため、**CUDA コンテキストを含めて VRAM 0 MiB・WDDM P8（使用率 0%）まで完全に解放**します。別 GPU へ切り替える場合や他アプリへ GPU を完全に明け渡す場合は `QUIT` を使ってください（`h3rust Web Studio` で「モデルを維持する」を OFF にしたとき・GPU を切り替えたときは自動的に `QUIT` が実行されます）。
- **キャンセル後の再利用**：`--cancel-file <path>` でジョブを中断した場合も、キャンセルフラグはジョブ完了時に自動リセットされるため、ワーカーを再起動せず次の `RUN` をそのまま実行できます。

### Python（LLM ハーネス / MCP ツール）からの呼び出し例
```python
import json, subprocess

class H3Worker:
    def __init__(self, exe_path: str, pci_bus: str = "07"):
        self.proc = subprocess.Popen(
            [exe_path, "worker", "--pci-bus", pci_bus],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("@@H3_WORKER_READY"):
            raise RuntimeError(f"Worker startup failed: {ready}")

    def run(self, args: list[str]) -> list[str]:
        self.proc.stdin.write("RUN " + json.dumps(args, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        logs = []
        for line in self.proc.stdout:
            line = line.rstrip("\r\n")
            if line.startswith("@@H3_JOB_DONE "):
                if line != "@@H3_JOB_DONE ok":
                    raise RuntimeError(line)
                return logs
            logs.append(line)
        raise RuntimeError("Worker exited unexpectedly")

    def unload(self):
        self.proc.stdin.write("UNLOAD\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.strip() == "@@H3_UNLOADED":
                return

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)

# 使用例
w = H3Worker(r"C:\work\h3rust\target\release\h3rust.exe", pci_bus="07")
try:
    w.run([
        "--model", "ref2va", "--lora", "turbo:1.0",
        "--width", "1280", "--height", "704", "--frames", "124", "--fps", "24",
        "--prompt", "A cinematic anime shot...",
        "--cond-cache-dir", r"D:\work\h3_cond_cache",
        "--seed", "3101", "--out", r"output\cut01",
    ])
    # 2回目（シード違い等）は DiT 読込・LoRA 適用 0.0s で即開始！
    w.run([
        "--model", "ref2va", "--lora", "turbo:1.0",
        "--width", "1280", "--height", "704", "--frames", "124", "--fps", "24",
        "--prompt", "A cinematic anime shot...",
        "--cond-cache-dir", r"D:\work\h3_cond_cache",
        "--seed", "4202", "--out", r"output\cut01_v2",
    ])
finally:
    w.close()  # QUIT -> cudaDeviceReset() で VRAM 0 MiB まで完全解放
```

> **MCP クライアント／HTTP から利用する場合**：`h3rust-web.exe` を起動すると、**Streamable HTTP MCP（`http://127.0.0.1:7860/mcp`）** および HTTP REST API の両方から GPU 別独立キュー・モデル維持／明示解放・カット／履歴管理・連続レンダリングを利用できます。詳細は [web_studio/MCP_GUIDE.md](web_studio/MCP_GUIDE.md) および [web_studio/README_WEB.md](web_studio/README_WEB.md) を参照してください。

---

## 7. 環境変数一覧

| 環境変数 | 例 | 説明 |
|---|---|---|
| `H3_MODELS_DIR` | `D:\h3_models` | モデル格納ルートを明示指定（未指定時は `h3rust.exe` 隣の `.\models\` を自動検出し、無ければ従来の ComfyUI 既定パスへフォールバック） |
| `H3_TOKENIZER_DIR` | `D:\h3_models\tokenizer` | Qwen Tokenizer（`vocab.json` / `merges.txt`）を明示指定（未指定時は `.\models\tokenizer\` を自動検出） |
| `H3_COND_CACHE_DIR` | `D:\work\h3_cond_cache` | `--cond-cache-dir` の既定値として自動使用 |
| `H3_STRICT_REF_GUARD` | `1` | `--strict-ref-guard` を既定 ON にする（`ref2va` の `refs=0` 純 T2V 実行や `fl2va` 混在をモデル読込前にエラー終了） |
| `H3_OFFLOAD_LAYERS` | `22` / `0` | DiT のピン留めホスト RAM オフロード層数を強制指定（`--offload-layers` が優先） |
| `H3_QWEN_OFFLOAD_LAYERS` | `20` / `0` | Qwen3-VL-32B のピン留めホスト RAM オフロード層数を強制指定（未指定時は 16 GiB GPU で自動計算、24/32 GiB GPU は `0`） |
| `H3_FORCE_SPLIT_QKV` | `1` | 通常長（`S <= 48000`）でも 4 ヘッド分割 QKV パスを強制（デバッグ・検証用） |
| `H3_VAE_ENC_LEGACY` | `1` | Video VAE エンコーダを旧 im2col パスへ切替（CUTLASS Conv3D との比較用） |

---

## 8. 別 PC へのポータブル配布・ワンクリック環境構築（`setup_h3rust.bat`）

Python・PyTorch・CUDA Toolkit・Visual Studio は一切不要です。RTX 5090 / 5070 Ti / 5060 Ti / 4090（16 GiB VRAM 以上）と CUDA 13 対応 NVIDIA ドライバが入った Windows 10/11 PC に **`h3rust.exe` と `setup_h3rust.bat` の 2 ファイルだけ**を同じフォルダへコピーして実行すると、必要なランタイムとモデルがすべて自動構築されます。

```powershell
# 標準構築（cuBLAS 13 DLL 2枚 + FFmpeg/FFprobe + Tokenizer + Ref2VA INT8/Qwen/VAE/Turbo LoRA、計約 43 GiB）
.\setup_h3rust.bat

# 省容量 W6A8 構築（公式 ComfyUI W6A8 DiT 14.9 GiB を取得・16〜24 GiB GPU 推奨、計約 39 GiB）
.\setup_h3rust.bat --w6a8

# FL2VA モデルも追加取得する場合（+19.5 GiB、--w6a8 併用時は +14.9 GiB）
.\setup_h3rust.bat --with-fl2va

# DLL + FFmpeg + Tokenizer のみ導入する場合（モデルは H3_MODELS_DIR 等で既存共有）
.\setup_h3rust.bat --runtime-only
```

- 途中中断しても再実行すれば `curl -C -` で途中から再開し、完了済みファイルはバイトサイズ検証で自動スキップされます。
- 構築後は `h3rust.exe` が隣の `.\models\` と `.\ffmpeg.exe` を自動検出するため、モデルパス指定なしでそのまま実行できます（`--lora turbo:1.0` 省略指定や `--w6a8` の自動フォールバックにも対応）。

---

## 9. 運用メモ・トラブルシューティング

1. **Phase 1 キャッシュ（`--cond-cache-dir`）のヒット条件**
   - **フルヒット（Phase 1 ≒ 0.1〜0.2s）**: 同じプロンプト・同じ入力ファイル・同じ解像度/フレーム数で、`--seed` / `--lora` / `--sigmas` / `--steps` / `--attn` / `--fp8-pv*` / `--previz-band-sec` / `--out` / GPU を変えた場合。
   - **部分ヒット（Video VAE 再エンコード省略）**: プロンプト文だけ変えた場合でも、参照画像・キーフレーム・プリビズ動画はアセットキャッシュ（`media_*.h3ml`）から即読込され、Qwen3-VL のみ再実行されます。
   - **キャッシュ容量**: 362 コマ＋参照 9 枚のフルキャッシュ 1 件あたり約 300〜400 MB です。不要になったらディレクトリごと削除して問題ありません。
2. **表情・構図・ComfyUI 一致度が気になった場合の調整順**
   1. まず既定の **`--fp8-pv-step0`**（全参照＆前後±2フレーム保護＋Step 2〜3 BF16-PV）で確認。
   2. 遠距離の背景欠け・カメラ寄り・動作タイミングズレを抑えつつ高速にしたい場合は **`--sparse-tau 0.0 --fp8-pv --previz-band-sec 0`**（全 3 段 Dense INT8 QK + FP8 PV、間引きゼロ）。
   3. ComfyUI と最大限一致させたい場合は **`--sparse-tau 0.0 --no-fp8-pv --pv-skip -1000 --previz-band-sec 0`**（全 3 段 Dense INT8 QK + BF16 PV）。
3. **マルチ GPU 運用・安全な途中停止・終了時クリーンアップ**
   - `--pci-bus` による GPU 検索は他 GPU へ CUDA コンテキストを作成せず、FFmpeg NVENC も `-gpu <device_id>` で対象 GPU に固定されます。
   - **途中停止の方法**: `Ctrl+C` / `CTRL_BREAK` または `--cancel-file <path>` のファイル作成により、実行中の 1〜2 層を綺麗に終えて `cudaDeviceSynchronize()` → `cudaDeviceReset()` を踏んで安全終了します（強制終了 `Stop-Process -Force` / `taskkill /F` は極力避けてください）。
   - **万一、強制終了して `0 MiB / 100% / 約 118 W` で張り付いた場合**: ボード無効化も再起動も不要で、以下を実行すると約 0.1 秒で `0%` に戻ります（`ep03_h3_run.py` からは中断・異常終了時に自動実行されます）：
     ```powershell
     C:\work\h3rust\target\release\h3rust.exe reset-gpu --pci-bus 04
     ```
4. **出力ファイルの仕様**
   - `<out>_master_10bit444.mp4`: BT.709 10-bit 4:4:4（`yuv444p10le`・HEVC NVENC CQ12・原本編集用）
   - `<out>_preview_8bit420.mp4`: BT.709 8-bit 4:2:0（`yuv420p`・H.264 NVENC CQ16・軽量確認用、`--no-preview` で省略可）
   - `<out>.wav`: 32 kHz ステレオ 16-bit PCM
5. **ブラウザ UI（Web Studio）での素材登録**
   - `h3rust-web.exe` のマテリアル欄（**緑色の破線枠**：開始／終了／指定コマキーフレーム、参照画像、参照動画、音声ファイル）は、エクスプローラー等からの **ドラッグ＆ドロップによるアップロード**（参照画像・参照動画は複数同時ドロップ可）に対応しています。詳細は [web_studio/README_WEB.md](web_studio/README_WEB.md) を参照してください。
