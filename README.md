# h3rust — MiniMax H3 Image2Video, every feature intact, much faster

![Selen (one frame of h3rust output)](images/hero_selen.jpg)

h3rust runs MiniMax H3 video generation in Rust and CUDA. I built it for the anime adaptation of my novel, *Tears of the Doll*.

- **Models are switchable:** `--model ref2va` (reference images, keyframes, a reference video and voice), `--model fl2va` (first and last frames), their W6A8 builds, or a checkpoint path.
- **Persistent `worker` mode:** keeps the LoRA-merged DiT resident between runs (skipping reload/merge overhead) and releases VRAM cleanly when disabled or explicitly unloaded.
- **Optional Context Windows & 22f continuation anchor:** opt-in sliding-window generation (`--context-windows`, default OFF; up to 1,569 frames / 65 s in Studio & MCP) with clean-`x0` carry anchor, pyramid-weighted MultiDiffusion fusion, per-window sliced `<Video>` conditioning / prompts, plus `--guide-video` to carry the last 22 frames (video + audio) from a previous take as a seamless continuation anchor (clean-room Apache-2.0 implementation).
- **Web Studio & Streamable HTTP MCP (`/mcp`):** includes a standalone single-binary browser UI (`h3rust-web.exe`) and a Streamable HTTP MCP interface (`http://127.0.0.1:7860/mcp`) for AI clients such as Claude — featuring **per-GPU independent queues** for parallel multi-GPU rendering, **drag-and-drop upload** (highlighted with green dashed borders for keyframes, arbitrary frame-indexed keys, reference images, reference videos, and audio), per-material enable/disable checkboxes, **project & cut details** (work title, scene, script, dialogue, revision history, comments, timestamps) with compact MCP read/write tools (`project_details`, `cut_details`), **per-cut adopt checkboxes** to control sequence rendering inclusion, read-only history settings inspection & diff-guarded recall, multi-image vision prompt enhancement, sequence concatenation, ZIP64 project backup/restore, **4-step Turbo** defaults for Balanced/Quality, and **8-step Turbo** Max Quality mode (with 3-step Express for Speed/Fastest).
- **Every number below was measured with Ref2VA, everything on:** reference images, keyframes, a reference video (the previz, a rough 3D layout animation that fixes only the camera and blocking) and voice.
- The baseline is ComfyUI that is already sped up (Turbo LoRA + Express 3-step). Same inputs, same seed, 1280×704, 24 fps.

> Not available in the EU, UK, South Korea or the US (MiniMax H3 license).

---

## The promo shot: the camera pushes in on Selen's face

![Promo shot (E03-36b, h3rust B, RTX 5060 Ti)](images/promo_cut_E03-36b.gif)

The same shot as the picture above (84 frames, 3.5 s), rendered on a 16 GB RTX 5060 Ti with preset B. The camera moves in on Selen against the basement wall; her eyes open and the glyphs on the wall glow red.

| Setting | Net time (5060 Ti) |
|---|---:|
| B (`--dense-fp8-hq`) | 153 s |
| `--dense-fp8` | 133 s (−13%, PSNR vs. B 40.1 dB) |

Everything on: reference images (first keyframe, Selen's character sheet), first and last keyframes, and the previz for the push-in. Source video: [promo_cut_E03-36b.mp4](images/promo_cut_E03-36b.mp4)

![X card](images/card_en.png)

---

## 1. Speed vs. ComfyUI (RTX 5090 and RTX 5060 Ti)

![Speed comparison](images/speed_chart.png)

| Shot (frames) | GPU | ComfyUI | h3rust B (quality) | Speed priority `--dense-fp8` | Fastest | Fastest + cache |
|---|---|---:|---:|---:|---:|---:|
| Ceiling starts to crumble (158) | 5090 | 244 s | 75 s (3.3×) | 65 s (3.8×) | 51 s (4.8×) | **42 s (5.8×)** |
| | 5060 Ti | 1101 s | 286 s (3.8×) | 237 s (4.6×) | 187 s (5.9×) | **154 s (7.1×)** |
| Knees give way (158) | 5090 | 257 s | 82 s (3.1×) | 72 s (3.6×) | 56 s (4.6×) | **43 s (6.0×)** |
| | 5060 Ti | 1164 s | 315 s (3.7×) | 263 s (4.4×) | 209 s (5.6×) | **162 s (7.2×)** |
| Two characters, camera rises (192) | 5090 | 356 s | 108 s (3.3×) | 93 s (3.8×) | 69 s (5.2×) | **55 s (6.5×)** |
| | 5060 Ti | 1609 s | 424 s (3.8×) | 345 s (4.7×) | 261 s (6.2×) | **207 s (7.8×)** |
| The doll spins and bows (294) | 5090 | 721 s | 195 s (3.7×) | 162 s (4.5×) | 110 s (6.6×) | **89 s (8.1×)** |
| | 5060 Ti | 4513 s | 782 s (5.8×) | 609 s (7.4×) | 417 s (10.8×) | **337 s (13.4×)** |
| Shouts and chases the red thread (294) | 5090 | 736 s | 202 s (3.6×) | 168 s (4.4×) | 114 s (6.5×) | **92 s (8.0×)** |
| | 5060 Ti | 4506 s | 811 s (5.6×) | 638 s (7.1×) | 435 s (10.4×) | **346 s (13.0×)** |

- **Settings:** B = `--dense-fp8-hq --previz-scale 0.5 --video-vae-int8` (recommended, quality). Speed priority = B with the last step in FP8 too (no visible difference). Fastest = `--express3 --fp8-attn --no-dense-first-step --sparse-tau 1.2 --previz-scale 0.5 --previz-band-sec 1.5 --video-vae-int8 --no-preview` (the picture changes; for drafts, see section 3).
- **Cache:** the second run of the same shot (a retake with a different seed, LoRA or attention setting). Loading (Phase 1) drops from 10–23 s to 0.04–0.07 s on the 5090 and from 35–89 s to 0.04–0.07 s on the 5060 Ti (logs).

- **Net time:** for h3rust, load + sampling + decode (Phase 1–3 in its log); for ComfyUI, its own reported execution time. Except for the "fastest + cache" column, all are first runs without the cache. The h3rust numbers were re-shot on 2026-12-07 with the current build (d673da4).
- **Reproducible:** the same inputs gave a byte-identical video on two runs (RTX 5090).
- **VRAM:** on the 5090 the INT8 build peaks at 28.6 GB. On the 16 GB 5060 Ti, h3rust keeps some layers in RAM by itself (Qwen3-VL 30 + 20 layers; DiT 8 + 42 with INT8, 16 + 34 with W6A8). Peak use was 15.5–16.0 GB.
- The 5060 Ti was measured on PCIe 4.0 x4.

**On a 16 GB 5060 Ti, h3rust B comes close to ComfyUI on a 5090, and the fastest setting beats it.** The longer the shot, the bigger the gap, because offloading costs ComfyUI more.

---

## 2. Same settings and seed on the 5090 and the 5060 Ti

![5090 vs 5060 Ti](images/gpu_5090_vs_5060ti.jpg)

Top: two characters, camera rises (4 s). Bottom: shouts and chases the red thread (6 s). Left 5090, right 5060 Ti.

Composition, characters and props are the same. A different GPU changes the order of the arithmetic, so fine detail shifts slightly (mean pixel difference 2–7 out of 255; in the red-thread shot the camera sits a little further right).

---

## 3. How the settings change the speed (RTX 5060 Ti)

![Settings and speed](images/params_chart.png)

| Setting | What it does | 288 frames (12 s) | 158 frames | Picture vs. B (PSNR) |
|---|---|---:|---:|---|
| **B** (recommended) | `--dense-fp8-hq --previz-scale 0.5 --video-vae-int8` | 747 s | 286 s | — |
| **--dense-fp8** | B, but the last step in FP8 too | 583 s (−22%) | — | 38.7–41.2 dB (no visible difference) |
| **Fastest** | `--express3 --fp8-attn --no-dense-first-step --sparse-tau 1.2 --previz-scale 0.5 --previz-band-sec 1.5 --video-vae-int8 --no-preview` | 397 s (−47%) | 187 s (−35%) | 25.7–27.3 dB (a different video) |
| W6A8 model | `--model ref2va-w6a8` (otherwise B) | — | 284 s (±1%) | 3–8.6/255 difference |

![B, fp8 and fastest](images/params_E03-35_5060ti.jpg)

"Enough. Let me wake up now." (top 5 s, bottom 11 s). Left to right: B, `--dense-fp8`, fastest.

- **`--dense-fp8`:** only the last step gets shorter (315 s → 150 s). Across four shots I could not see a difference in any frame.
- **Fastest:** sparse attention speeds up all three steps. Composition, lighting and the final shout with hands on his head stay the same, but the expressions in between change, and one frame of the mouth blurs during the line. Good for drafts and test shots.
- **W6A8:** the 5060 Ti is compute-bound, so it is not faster. It keeps more layers in VRAM (8 → 16), which helps on GPUs with less VRAM.
- With the fastest setting, a 5060 Ti beats ComfyUI on a 5090 (158 frames: 187 s vs 244 s; 288 frames: 397 s vs 705 s).

---

## 4. Prompt and previz adherence hold up

Five shots, previz against ComfyUI and h3rust output (rows top to bottom: previz, ComfyUI INT8, h3rust INT8, h3rust W6A8, ComfyUI W6A8; RTX 5060 Ti).

![Ceiling starts to crumble](images/sheet_33b.jpg)
![Knees give way](images/sheet_38c.jpg)
![Two characters, camera rises](images/sheet_34a.jpg)
![The doll spins and bows](images/sheet_A3x.jpg)
![Shouts and chases the red thread](images/sheet_A2e.jpg)

**Camera adherence:** end error of the camera motion integrated from optical flow, against the same for the previz (lower is closer).

| Shot | ComfyUI INT8 | h3rust INT8 | h3rust W6A8 |
|---|---:|---:|---:|
| Ceiling starts to crumble | 0.022 | 0.012 | **0.010** |
| Knees give way | 0.445 | 0.737 | **0.438** |
| Two characters, camera rises | **0.290** | 0.382 | 0.366 |
| The doll spins and bows | 0.510 | 0.696 | **0.406** |
| Shouts and chases the red thread | 1.217 | 1.003 | **0.821** |

**Keyframe match** (PSNR at the keyframes): every engine and format was within 0.7 dB of the others.

**Prompt:** with the same prompt, every engine drew the same events in the same order — the ceiling crumbling, the knees giving way and being caught, the camera climbing the wall as glyphs light up, the doll spinning and bowing, the camera circling under the table after the red thread. (Checked by eye frame by frame; there is no numeric metric for this.)

Camera adherence goes either way between ComfyUI and h3rust depending on the shot; neither breaks down. In the doll's bow, every engine raised the camera later than the previz.

---

## Under the hood (for the curious)

h3rust is a single executable with no Python and no PyTorch: about 17.6k lines of Rust and 7.4k lines of CUDA C++20, built for `sm_120a` (Blackwell) and `sm_89` (Ada). It reads the same weight files as ComfyUI, read-only. Below, "implementation" is from the h3rust README; "seen in the logs" is what I confirmed in these measurements.

### Pipeline

| Phase | What happens | Time, 5060 Ti, 288 frames (logs) |
|---|---|---:|
| 1 | Video/Audio VAE encode (reference images, keyframes, previz, voice) + Qwen3-VL-32B (NVFP4) reads the prompt and images | 63 s (0.1–0.2 s from cache) |
| 2 | MiniMax H3 DiT (50 layers), 3 sampling steps (Express 3: `ManualSigmas 1.0, 0.96, 0.706, 0.0` + euler) | 278–629 s (depends on settings) |
| 3 | Video VAE decode (INT8-W8A8) + Audio VAE decode → BT.709 conversion on the GPU → NVENC | 54 s |

Sequence length was 59,111 tokens at 158 frames, 74,935 at 192, and 107,623–111,031 at 288–294 (logs). It supports up to 362 frames / 262,144 tokens (implementation).

### Implementation highlights

- **GEMM:** keeps ComfyUI's INT8 ConvRot weights (256-point normalized Hadamard rotation) and runs CUTLASS INT8 TensorCore GEMMs, with de-scaling, gating and the residual add fused into the epilogue.
- **Kernel fusion:** `RMSNorm + AdaLN + Hadamard + INT8 quant` and `SwiGLU + Hadamard + INT8 quant` are one kernel each; Blackwell PDL (`griddepcontrol`) hides launch latency.
- **Attention:** SageAttention2-style kernels written directly with PTX `mma.sync`. In the DiT (head_dim 128), `FP8++` is FP8 (E4M3) QKᵀ + FP8 PV with FP16 accumulation (`mma_fp8.mma_fp8`), and the exact step is INT8 QKᵀ + BF16 PV. The Video VAE (head_dim 64) uses INT8 QKᵀ + FP16 PV.
  - **Block-sparse:** `--sparse-tau` skips low-importance blocks. Text, reference-image, keyframe, audio and short reference-video tokens are always kept in full. A long previz covering the whole shot keeps its first and last frames, an anchor every 12 latent frames and ±1 latent frame aligned with each generated frame; the rest is thinned by `--previz-band-sec` and `tau`. ±2 latent frames around each generated frame are also kept (to protect eyes and expressions).
  - **PV-Skip:** dynamically skips PV blocks that contribute little (`--pv-skip`).
- **RNG:** initial noise comes from a PyTorch-CPU-compatible MT19937, so the same seed starts from the same noise as ComfyUI.
- **16 GiB support:** based on free VRAM, the last layers of Qwen3-VL and the DiT live in pinned host RAM and are streamed over PCIe into two GPU staging slots while the previous layer computes (double buffering).
- **Weight formats:** INT8 ConvRot, official W6A8, W4A8 and NVFP4 SVDQuant are detected from the file header.
- **LoRA:** by default merged at load time like ComfyUI (BF16 stochastic requantization into the INT8 ConvRot weights). `:bypass` gives an exact BF16 bypass and `:f32merge` an FP32-precision merge.
- **Loading:** 8 parallel readers and a pinned ring buffer (4 × 2 GiB with 20 GiB+ VRAM, 4 × 512 MiB below that) overlap NVMe reads with host-to-device copies (19.5 GiB DiT in about 1.7 s, per the implementation notes).
- **Cache:** Phase 1 results are stored on disk, keyed by prompt and media fingerprints. Retakes with a different seed, LoRA or attention setting skip Phase 1.
- **Output:** 10-bit 4:4:4 (HEVC NVENC, master) and 8-bit 4:2:0 (H.264, preview) are produced on the GPU at the same time.

### Attention mode and per-step time by setting (seen in the logs, RTX 5060 Ti, 288 frames)

| Setting | attn in the log | Step 1 | Step 2 | Step 3 |
|---|---|---:|---:|---:|
| B (`--dense-fp8-hq`) | `Dense(FP8++(Early)+BF16-Final)` | 150 s | 150 s | 315 s |
| `--dense-fp8` | `Dense(FP8++(mma_fp8.mma_fp8))` | 150 s | 150 s | 150 s |
| Fastest | `SageSparse(tau=1.2, FP8++, band=1.5s)` | 88 s | 89 s | 89 s |

B computes the last step exactly (INT8 QKᵀ + BF16 PV) and only that step, so that step takes about twice as long. `--dense-fp8` keeps that step in FP8 too. The fastest setting switches to sparse attention and shortens all three steps.

### Layer placement on 16 GiB (logs)

| Part | INT8 | W6A8 |
|---|---|---|
| Qwen3-VL-32B (50 layers) | VRAM 30 + RAM 20 | VRAM 30 + RAM 20 |
| DiT (50 layers) | VRAM 8 + RAM 42 | VRAM 16 + RAM 34 |
| Video VAE decode | INT8-W8A8 | INT8-W8A8 |

The 5060 Ti sat on PCIe 4.0 x4, yet doubling the VRAM-resident layers with W6A8 did not change the speed (±1%). That points to compute, not transfer, as the bottleneck.

---

## Test conditions

- Shots from Episode 3 of *Tears of the Doll*. MiniMax H3 Ref2VA (INT8 ConvRot / W6A8), Turbo LoRA (ref2v_turbo_4step v0.1, strength 1.0), euler, sigmas 1.0, 0.96, 0.706, 0.0, 1280×704, 24 fps, seed 3101.
- h3rust: every speed table uses d673da4 (adds automatic offload for 16 GiB GPUs). Only the 5090 frames in section 2 are from 43ec2ff (2026-12-06).
- ComfyUI: text encoder qwen3vl_32b NVFP4, video VAE fp16, audio VAE fp32.
- Measured 2026-12-06 to 07.
- ComfyUI W6A8 was not measured on the two 294-frame shots (too slow).

---

## Usage

- **Build & implementation notes:** [docs/BUILD.md](docs/BUILD.md)
- **Full CLI options, persistent GPU `worker` mode, manifest batch mode & setup guide:** [USAGE_GUIDE.md](USAGE_GUIDE.md)
- **Web Studio (standalone browser UI, per-GPU queues & local HTTP server):** [web_studio/README_WEB.md](web_studio/README_WEB.md)
- **Streamable HTTP MCP usage guide (`/mcp`):** [web_studio/MCP_GUIDE.md](web_studio/MCP_GUIDE.md)
- **Japanese README:** [README_ja.md](README_ja.md)
