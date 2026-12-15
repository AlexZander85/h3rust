mod cond_cache;
mod context_window;
mod cuda_mem;
mod dit;
mod ffi;
mod io_media;
mod json;
mod pipeline;
mod qwen3vl;
mod safetensors;
mod sampler;
mod tokenizer;
mod vae_audio;
mod vae_video;

use std::env;
use std::fs;
use std::time::Instant;

fn cmd_info() {
    let mut count: i32 = 0;
    ffi::cuda_check(
        unsafe { ffi::h3_get_device_count(&mut count) },
        "h3_get_device_count",
    );
    if cfg!(feature = "hip") {
        println!("h3rust (AMD RDNA4 ROCm/HIP) - {} HIP device(s):", count);
    } else {
        println!("h3rust (RTX 5090 sm_120a / RTX 4090 sm_89) - {} CUDA device(s):", count);
    }
    for id in 0..count {
        let mut info = std::mem::MaybeUninit::<ffi::H3DeviceInfo>::uninit();
        ffi::cuda_check(
            unsafe { ffi::h3_get_device_info(id, info.as_mut_ptr()) },
            "h3_get_device_info",
        );
        let info = unsafe { info.assume_init() };
        if cfg!(feature = "hip") {
            println!(
                "  [GPU {}] {} | PCI {:02x}:00 | GFX {}.{} | {} WGPs | VRAM {:.2} / {:.2} GiB",
                info.device_id,
                info.name_str(),
                info.pci_bus_id,
                info.major,
                info.minor,
                info.sm_count,
                info.free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                info.total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        } else {
            println!(
                "  [GPU {}] {} | PCI {:02x}:00 | SM {}.{} | {} SMs | VRAM {:.2} / {:.2} GiB",
                info.device_id,
                info.name_str(),
                info.pci_bus_id,
                info.major,
                info.minor,
                info.sm_count,
                info.free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                info.total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
    }
}

fn cmd_bench_load(path: &str, device: Option<i32>) {
    let ctx = cuda_mem::GpuContext::create(device);
    println!(
        "Selected GPU {}: {} (SM {}.{}, free VRAM {:.2} GiB)",
        ctx.device_id,
        ctx.device_name,
        ctx.sm_major,
        ctx.sm_minor,
        ctx.free_vram() as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let t_ring = Instant::now();
    let mut ring = safetensors::PinnedRingLoader::new_rtx5090_default();
    println!(
        "Allocated 4 x 2 GiB pinned ring buffer in {:.3}s",
        t_ring.elapsed().as_secs_f64()
    );

    let t0 = Instant::now();
    let st = safetensors::SafetensorsFile::open(path).expect("open safetensors");
    let t_hdr = t0.elapsed();
    let total_gb = st.total_data_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Parsed header ({} tensors, {:.2} GiB) in {:.2} ms",
        st.tensors.len(),
        total_gb,
        t_hdr.as_secs_f64() * 1000.0
    );

    let t_load = Instant::now();
    let arena = ring
        .load_safetensors_to_gpu(&st, ctx.transfer_stream(), |name, _| {
            !name.ends_with(".comfy_quant")
        })
        .expect("load_safetensors_to_gpu");
    ctx.sync_transfer();
    let dt = t_load.elapsed().as_secs_f64();
    let loaded_gb = arena.buf.bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Loaded {} tensors ({:.2} GiB) to GPU VRAM in {:.3}s ({:.2} GiB/s)",
        arena.tensors.len(),
        loaded_gb,
        dt,
        loaded_gb / dt
    );
}

fn read_f32_bin(path: &str) -> Vec<f32> {
    let bytes = fs::read(path).expect("read bin");
    assert_eq!(bytes.len() % 4, 0);
    let mut out = vec![0.0f32; bytes.len() / 4];
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
    }
    out
}

fn write_f32_bin(path: &str, data: &[f32]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    fs::write(path, bytes).expect("write bin");
}

fn cmd_test_vae(
    video_vae_path: &str,
    audio_vae_path: &str,
    vlat_path: &str,
    zt: usize,
    lh: usize,
    lw: usize,
    alat_path: &str,
    at: usize,
    out_dir: &str,
) {
    let ctx = cuda_mem::GpuContext::create(None);
    println!("Running test-vae on GPU {}: {}", ctx.device_id, ctx.device_name);
    let mut ring = safetensors::PinnedRingLoader::new_compact();

    // 1. Video VAE Decode + Encode round-trip test
    let t0 = Instant::now();
    let vvae = vae_video::VideoVae::load(&ctx, &mut ring, video_vae_path, true, true)
        .expect("load video vae");
    println!(
        "Loaded Video VAE ({} layers) in {:.3}s",
        vvae.num_decoder_layers,
        t0.elapsed().as_secs_f64()
    );

    let vlat = read_f32_bin(vlat_path);
    let t1 = Instant::now();
    let (vid_out, out_t, out_h, out_w) = vvae.decode_video(&ctx, &vlat, zt, lh, lw);
    println!(
        "Video VAE Decode ({}x{}x{} -> {} frames {}x{}) in {:.3}s",
        zt,
        lh,
        lw,
        out_t,
        out_w,
        out_h,
        t1.elapsed().as_secs_f64()
    );
    write_f32_bin(&format!("{}/vdec_rust.bin", out_dir), &vid_out);

    // Encode first frame [1, H, W, 3]
    let hw = out_h * out_w;
    let mut frame0_hwc = vec![0.0f32; hw * 3];
    for y in 0..out_h {
        for x in 0..out_w {
            let p = y * out_w + x;
            frame0_hwc[p * 3 + 0] = vid_out[0 * hw + p];
            frame0_hwc[p * 3 + 1] = vid_out[1 * hw + p];
            frame0_hwc[p * 3 + 2] = vid_out[2 * hw + p];
        }
    }
    let t2 = Instant::now();
    let (enc_z, elt, elh, elw) = vvae.encode_video(&ctx, &frame0_hwc, 1, out_h, out_w);
    println!(
        "Video VAE Encode (1 frame {}x{} -> {}x{}x{}) in {:.3}s",
        out_w,
        out_h,
        elt,
        elh,
        elw,
        t2.elapsed().as_secs_f64()
    );
    write_f32_bin(&format!("{}/venc_rust.bin", out_dir), &enc_z);
    drop(vvae);

    // 2. Audio VAE Decode + Encode round-trip
    let t3 = Instant::now();
    let avae = vae_audio::AudioVae::load(&ctx, &mut ring, audio_vae_path, true)
        .expect("load audio vae");
    println!("Loaded Audio VAE (enc+dec) in {:.3}s", t3.elapsed().as_secs_f64());
    let alat = read_f32_bin(alat_path);
    let t4 = Instant::now();
    let (left, right) = avae.decode_audio(&ctx, &alat, at);
    println!(
        "Audio VAE Decode ({} frames -> {} stereo samples @ 32kHz) in {:.3}s",
        at,
        left.len(),
        t4.elapsed().as_secs_f64()
    );
    let mut stereo = Vec::with_capacity(left.len() * 2);
    stereo.extend_from_slice(&left);
    stereo.extend_from_slice(&right);
    write_f32_bin(&format!("{}/adec_rust.bin", out_dir), &stereo);

    let t5 = Instant::now();
    let (aenc_z, aenc_t) = avae.encode_audio(&ctx, &left, &right);
    println!(
        "Audio VAE Encode ({} stereo samples -> [32, 2, {}]) in {:.3}s",
        left.len(),
        aenc_t,
        t5.elapsed().as_secs_f64()
    );
    write_f32_bin(&format!("{}/aenc_rust.bin", out_dir), &aenc_z);
}

fn cmd_test_qwen(
    qwen_path: &str,
    tok_dir: &str,
    prompt: &str,
    img_bin_path: Option<&str>,
    img_h: usize,
    img_w: usize,
    out_path: &str,
) {
    let ctx = cuda_mem::GpuContext::create(None);
    println!("Running test-qwen on GPU {}: {}", ctx.device_id, ctx.device_name);

    let t_tok = Instant::now();
    let tok = tokenizer::QwenTokenizer::load(tok_dir).expect("load tokenizer");
    println!("Loaded QwenTokenizer in {:.3}s", t_tok.elapsed().as_secs_f64());

    let mut ring = safetensors::PinnedRingLoader::new(4, 1024 * 1024 * 1024, 8);
    let t_load = Instant::now();
    let qwen = qwen3vl::Qwen3VL32B::load(&ctx, &mut ring, qwen_path).expect("load qwen3vl");
    println!(
        "Loaded Qwen3-VL-32B ({} LM layers, {} Vision layers) in {:.3}s",
        qwen.num_layers,
        qwen.vision_depth,
        t_load.elapsed().as_secs_f64()
    );

    let mut segs: Vec<qwen3vl::PromptSegment> = Vec::new();
    if let Some(ip) = img_bin_path {
        let frames_hwc = read_f32_bin(ip);
        segs.push(qwen3vl::PromptSegment::Text("<Picture 1>: ".to_string()));
        segs.push(qwen3vl::PromptSegment::Vision(qwen3vl::VisionBlockInput {
            frames_hwc,
            num_frames: 1,
            height: img_h,
            width: img_w,
        }));
    }
    let prompt_norm = if let Some(path) = prompt.strip_prefix('@') {
        let raw = fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("Failed to read prompt file {}: {}", path, e);
            std::process::exit(1);
        });
        tokenizer::normalize_prompt_text(&raw)
    } else {
        tokenizer::normalize_prompt_text(prompt)
    };
    segs.push(qwen3vl::PromptSegment::Text(prompt_norm));

    let t_enc = Instant::now();
    let cond = qwen.encode(&ctx, &tok, &segs);
    println!(
        "Qwen3-VL-32B encode (seq_len={}) in {:.3}s",
        cond.seq_len,
        t_enc.elapsed().as_secs_f64()
    );

    let n_u16 = cond.seq_len * 5120;
    let mut bf16_host = vec![0u16; n_u16];
    let dst_bytes = unsafe {
        std::slice::from_raw_parts_mut(bf16_host.as_mut_ptr() as *mut u8, n_u16 * 2)
    };
    cond.hidden_bf16.copy_to_host(dst_bytes, ctx.compute_stream());
    ctx.sync();
    let f32_out: Vec<f32> = bf16_host.into_iter().map(qwen3vl::bf16_bits_to_f32).collect();
    write_f32_bin(out_path, &f32_out);
    println!("Wrote {} floats to {}", f32_out.len(), out_path);
}

fn cmd_bench_gemm() {
    let ctx = cuda_mem::GpuContext::create(None);
    println!("CUTLASS INT8 EVT GEMM Benchmark on GPU {}: {}", ctx.device_id, ctx.device_name);
    let shapes = [
        ("qkv_proj (scaled)",      10080, 21504, 5376, false),
        ("out_proj (gated+res)",   10080,  5376, 7168, true),
        ("mlp.fc1  (scaled)",      10080, 28672, 5376, false),
        ("mlp.fc2  (gated+res)",   10080,  5376, 14336, true),
    ];
    for (name, m, n, k, with_res) in shapes {
        let a = cuda_mem::GpuBuf::alloc(m * k);
        let b = cuda_mem::GpuBuf::alloc(n * k);
        let xs = cuda_mem::GpuBuf::alloc(m * 4);
        let ws = cuda_mem::GpuBuf::alloc(n * 4);
        let d = cuda_mem::GpuBuf::alloc(m * n * 2);
        // Warmup
        for _ in 0..3 {
            if with_res {
                ffi::cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_res_bf16(
                            ctx.raw, a.ptr, b.ptr, xs.ptr as *const f32, ws.ptr as *const f32, d.ptr, d.ptr,
                            m as i32, n as i32, k as i32,
                        )
                    },
                    name,
                );
            } else {
                ffi::cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_bf16(
                            ctx.raw, a.ptr, b.ptr, xs.ptr as *const f32, ws.ptr as *const f32, d.ptr,
                            m as i32, n as i32, k as i32,
                        )
                    },
                    name,
                );
            }
        }
        ctx.sync();
        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters {
            if with_res {
                ffi::cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_res_bf16(
                            ctx.raw, a.ptr, b.ptr, xs.ptr as *const f32, ws.ptr as *const f32, d.ptr, d.ptr,
                            m as i32, n as i32, k as i32,
                        )
                    },
                    name,
                );
            } else {
                ffi::cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_bf16(
                            ctx.raw, a.ptr, b.ptr, xs.ptr as *const f32, ws.ptr as *const f32, d.ptr,
                            m as i32, n as i32, k as i32,
                        )
                    },
                    name,
                );
            }
        }
        ctx.sync();
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let ops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let tops = ops / (ms * 1e-3) / 1e12;
        println!(
            "  {:<24} [{}x{}x{}]: {:6.2} ms  |  {:6.1} TOPS",
            name, m, n, k, ms, tops
        );
    }
}

fn cmd_test_dit(
    dit_path: &str,
    lora_path: Option<&str>,
    ctx_bin: &str,
    text_len: usize,
    vlat_bin: &str,
    zt: usize,
    lh: usize,
    lw: usize,
    alat_bin: &str,
    at: usize,
    sigma: f64,
    out_dir: &str,
) {
    let ctx = cuda_mem::GpuContext::create(None);
    println!("Running test-dit on GPU {}: {}", ctx.device_id, ctx.device_name);
    let mut ring = safetensors::PinnedRingLoader::new(4, 1024 * 1024 * 1024, 8);
    let t0 = Instant::now();
    let mut model = dit::MiniMaxH3Dit::load(&ctx, &mut ring, dit_path).expect("load dit");
    println!(
        "Loaded MiniMax H3 DiT ({} blocks, {} refiner) in {:.3}s",
        model.num_layers,
        model.refiner_layers,
        t0.elapsed().as_secs_f64()
    );
    drop(ring);

    if let Some(lp) = lora_path {
        let tl = Instant::now();
        model
            .apply_loras(
                &ctx,
                &[dit::LoraSpec {
                    path: lp.to_string(),
                    strength: 1.0,
                    mode: dit::LoraMode::ComfyMerge,
                }],
            )
            .expect("apply lora");
        println!(
            "Applied BF16 bypass LoRA ({} layers) in {:.3}s",
            model.bypass_loras.len(),
            tl.elapsed().as_secs_f64()
        );
    }

    // Load Qwen text states [text_len, 5120] f32 -> bf16 GPU
    let qwen_f32 = read_f32_bin(ctx_bin);
    let qwen_bf16: Vec<u16> = qwen_f32.iter().map(|&v| qwen3vl::f32_to_bf16_bits(v)).collect();
    let qwen_gpu = cuda_mem::GpuBuf::alloc(qwen_bf16.len() * 2);
    qwen_gpu.copy_from_host(
        unsafe { std::slice::from_raw_parts(qwen_bf16.as_ptr() as *const u8, qwen_bf16.len() * 2) },
        ctx.compute_stream(),
    );

    let t_ref = Instant::now();
    let refined_text = model.preprocess_text_embeds(&ctx, &qwen_gpu, text_len);
    println!(
        "Preprocessed text embeds (len={}) in {:.3}s",
        text_len,
        t_ref.elapsed().as_secs_f64()
    );

    let vlat = read_f32_bin(vlat_bin);
    let alat = read_f32_bin(alat_bin);
    let layout = dit::PackedLayout::build(text_len, zt, lh, lw, at, &[], &[], 0.0);
    let rope_gpu = model.build_rope_table_gpu(&ctx, &layout);
    let tags = vec![1i32; text_len];

    let t_step = Instant::now();
    let (v_out, a_out) = model.forward_step(
        &ctx,
        &layout,
        &rope_gpu,
        &vlat,
        zt,
        lh,
        lw,
        &alat,
        at,
        &refined_text,
        &tags,
        None,
        None,
        sigma,
        12.0,
        3.0,
        false,
        false,
        dit::VISUAL_COND_TIMESTEP,
        None,
        dit::AUDIO_COND_TIMESTEP,
        &dit::DitAttentionMode::ExactBf16,
    );
    println!(
        "DiT 1-step forward (seq_len={}) in {:.3}s",
        layout.seq_len,
        t_step.elapsed().as_secs_f64()
    );
    write_f32_bin(&format!("{}/dit_v_rust.bin", out_dir), &v_out);
    write_f32_bin(&format!("{}/dit_a_rust.bin", out_dir), &a_out);
}

fn cmd_bench_attn(args: &[String]) {
    let mut device: Option<i32> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                i += 1;
                device = args.get(i).and_then(|s| s.parse().ok());
            }
            "--pci-bus" => {
                i += 1;
                let s = args.get(i).expect("missing value for --pci-bus");
                let bus = parse_pci_bus_hex(s).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    std::process::exit(1);
                });
                device = Some(cuda_mem::GpuContext::find_by_pci_bus(bus).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    std::process::exit(1);
                }));
            }
            _ => {}
        }
        i += 1;
    }
    let ctx = cuda_mem::GpuContext::create(device);
    let pdl: i32 = if !cfg!(feature = "hip") && ctx.sm_major >= 9 { 1 } else { 0 };
    println!(
        "Benchmarking & verifying SageAttention INT8 + FP8 PV + PV-Skip vs Exact FlashAttention on GPU {}: {} (SM {}.{}, pdl={})",
        ctx.device_id, ctx.device_name, ctx.sm_major, ctx.sm_minor, pdl
    );
    let stream = ctx.compute_stream();

    let compare_bf16 = |ref_bytes: &[u8], test_bytes: &[u8], n: usize| -> (f64, f64, f32) {
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut ns = 0.0f64;
        let mut mse = 0.0f64;
        let mut max_d = 0.0f32;
        for idx in 0..n {
            let a = qwen3vl::bf16_bits_to_f32(u16::from_le_bytes([ref_bytes[2 * idx], ref_bytes[2 * idx + 1]]));
            let b = qwen3vl::bf16_bits_to_f32(u16::from_le_bytes([test_bytes[2 * idx], test_bytes[2 * idx + 1]]));
            let diff = (a - b).abs();
            if diff > max_d { max_d = diff; }
            mse += (diff as f64) * (diff as f64);
            dot += (a as f64) * (b as f64);
            nr += (a as f64) * (a as f64);
            ns += (b as f64) * (b as f64);
        }
        let cos = dot / (nr.sqrt() * ns.sqrt() + 1e-12);
        let rmse = (mse / n as f64).sqrt();
        (cos, rmse, max_d)
    };

    // Test 1: Accuracy & Speed for D=128 BF16 (DiT)
    let mut rng = sampler::SeedRng::new(42);
    for &(s, h, iters) in &[(517usize, 56usize, 5usize), (4096, 56, 10), (10080, 56, 5), (20480, 56, 3)] {
        let d = 128usize;
        let n = s * h * d;
        // Generate realistic Q, K (with channel mean offset + clustered attention peaks to test PV-Skip!), V
        let mut q_f32 = rng.randn_vec(n);
        let mut k_f32 = rng.randn_vec(n);
        for tok in 0..s {
            let cluster = (tok / 256) % 16;
            for hd in 0..h {
                for c in 0..d {
                    let bias = ((hd * 7 + c * 3) % 19) as f32 * 0.25 - 2.0;
                    k_f32[(tok * h + hd) * d + c] += bias;
                    if c < 16 && (c == cluster) {
                        q_f32[(tok * h + hd) * d + c] += 4.5;
                        k_f32[(tok * h + hd) * d + c] += 4.5;
                    }
                }
            }
        }
        let v_f32 = rng.randn_vec(n);

        let to_bf16 = |src: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&qwen3vl::f32_to_bf16_bits(v).to_le_bytes());
            }
            out
        };
        let q_gpu = cuda_mem::GpuBuf::alloc(n * 2);
        let k_gpu = cuda_mem::GpuBuf::alloc(n * 2);
        let v_gpu = cuda_mem::GpuBuf::alloc(n * 2);
        let o_ref = cuda_mem::GpuBuf::alloc(n * 2);
        let o_sage = cuda_mem::GpuBuf::alloc(n * 2);
        q_gpu.copy_from_host(&to_bf16(&q_f32), stream);
        k_gpu.copy_from_host(&to_bf16(&k_f32), stream);
        v_gpu.copy_from_host(&to_bf16(&v_f32), stream);

        let scratch_bytes = unsafe { ffi::h3_sage_scratch_bytes(s as i32, h as i32, d as i32) };
        let scratch = cuda_mem::GpuBuf::alloc(scratch_bytes);
        let scale = (d as f32).powf(-0.5);
        let ss = (h * d) as i64;
        let sh = d as i64;
        let flops = 4.0 * (h as f64) * (s as f64) * (s as f64) * (d as f64);

        // 1) Exact FlashAttention BF16
        ffi::cuda_check(
            unsafe {
                ffi::h3_flash_attn_bf16(
                    ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_ref.ptr,
                    1, s as i32, s as i32, h as i32, h as i32, d as i32,
                    0, ss, sh, 0, ss, sh, 0, ss, sh, 0, ss, sh, scale, 0,
                )
            },
            "flash_attn warmup",
        );
        ctx.sync();
        let t0 = Instant::now();
        for _ in 0..iters {
            ffi::cuda_check(
                unsafe {
                    ffi::h3_flash_attn_bf16(
                        ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_ref.ptr,
                        1, s as i32, s as i32, h as i32, h as i32, d as i32,
                        0, ss, sh, 0, ss, sh, 0, ss, sh, 0, ss, sh, scale, 0,
                    )
                },
                "flash_attn bench",
            );
        }
        ctx.sync();
        let ms_exact = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let mut ref_bytes = vec![0u8; n * 2];
        let mut test_bytes = vec![0u8; n * 2];
        o_ref.copy_to_host(&mut ref_bytes, stream);
        ctx.sync();

        let mut bench_v2 = |tau: f32, use_fp8: i32, pv_skip: f32, label: &str| -> (f64, f64, f64, f32) {
            ffi::cuda_check(
                unsafe {
                    ffi::h3_sage_sparse_attn_d128_bf16_v2(
                        ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_sage.ptr,
                        s as i32, h as i32, ss, sh, ss, sh, ss, sh, ss, sh,
                        scale, tau, 32, std::ptr::null(), 0, std::ptr::null_mut(),
                        scratch.ptr, pdl, use_fp8, pv_skip, std::ptr::null(), 0,
                    )
                },
                label,
            );
            ctx.sync();
            let t = Instant::now();
            for _ in 0..iters {
                ffi::cuda_check(
                    unsafe {
                        ffi::h3_sage_sparse_attn_d128_bf16_v2(
                            ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_sage.ptr,
                            s as i32, h as i32, ss, sh, ss, sh, ss, sh, ss, sh,
                            scale, tau, 32, std::ptr::null(), 0, std::ptr::null_mut(),
                            scratch.ptr, pdl, use_fp8, pv_skip, std::ptr::null(), 0,
                        )
                    },
                    label,
                );
            }
            ctx.sync();
            let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            o_sage.copy_to_host(&mut test_bytes, stream);
            ctx.sync();
            let (cos, rmse, max_d) = compare_bf16(&ref_bytes, &test_bytes, n);
            (ms, cos, rmse, max_d)
        };

        let (ms_bf16_d, cos_bf16, rmse_bf16, max_bf16) = bench_v2(0.0, 0, -1000.0, "sage bf16 dense");
        let (ms_fp8_d, cos_fp8, rmse_fp8, max_fp8) = bench_v2(0.0, 1, -1000.0, "sage fp8 dense");
        let (ms_fp8_2_d, cos_fp8_2, rmse_fp8_2, max_fp8_2) = bench_v2(0.0, 2, -1000.0, "sage fp8++ dense");
        let (ms_fp8_2_sk, cos_fp8_2_sk, rmse_fp8_2_sk, max_fp8_2_sk) = bench_v2(0.0, 2, -10.0, "sage fp8++ pvskip");
        let (ms_fp8_sk, cos_sk, rmse_sk, max_sk) = bench_v2(0.0, 1, -10.0, "sage fp8 pvskip");
        let (ms_fp8_sp, _, _, _) = bench_v2(0.75, 1, -10.0, "sage fp8 sparse");

        println!("  [D=128 S={:5}, H={}] Exact={:6.2}ms", s, h, ms_exact);
        println!(
            "    BF16-PV Dense             : {:6.2}ms ({:5.1} TF/s, {:.2}x vs Exact | cos={:.6}, rmse={:.5}, max={:.4})",
            ms_bf16_d, flops / (ms_bf16_d * 1e-3) / 1e12, ms_exact / ms_bf16_d, cos_bf16, rmse_bf16, max_bf16
        );
        println!(
            "    FP8-PV  Dense             : {:6.2}ms ({:5.1} TF/s, {:.2}x vs BF16  | cos={:.6}, rmse={:.5}, max={:.4})",
            ms_fp8_d, flops / (ms_fp8_d * 1e-3) / 1e12, ms_bf16_d / ms_fp8_d, cos_fp8, rmse_fp8, max_fp8
        );
        println!(
            "    FP8++   Dense (F16acc)    : {:6.2}ms ({:5.1} TF/s, {:.2}x vs BF16  | cos={:.6}, rmse={:.5}, max={:.4})",
            ms_fp8_2_d, flops / (ms_fp8_2_d * 1e-3) / 1e12, ms_bf16_d / ms_fp8_2_d, cos_fp8_2, rmse_fp8_2, max_fp8_2
        );
        println!(
            "    FP8++   Dense + PV-Skip   : {:6.2}ms ({:5.1} TF/s, {:.2}x vs BF16  | cos={:.6}, rmse={:.5}, max={:.4})",
            ms_fp8_2_sk, flops / (ms_fp8_2_sk * 1e-3) / 1e12, ms_bf16_d / ms_fp8_2_sk, cos_fp8_2_sk, rmse_fp8_2_sk, max_fp8_2_sk
        );
        println!(
            "    FP8-PV  Dense + PV-Skip   : {:6.2}ms ({:5.1} TF/s, {:.2}x vs BF16  | cos={:.6}, rmse={:.5}, max={:.4})",
            ms_fp8_sk, flops / (ms_fp8_sk * 1e-3) / 1e12, ms_bf16_d / ms_fp8_sk, cos_sk, rmse_sk, max_sk
        );
        println!(
            "    FP8-PV  Sparse(0.75)+Skip : {:6.2}ms ({:5.1} eff TF/s, {:.2}x vs BF16)",
            ms_fp8_sp, flops / (ms_fp8_sp * 1e-3) / 1e12, ms_bf16_d / ms_fp8_sp
        );
    }

    // Test 2: D=64 FP16 (Video VAE ViT3D)
    {
        let s = 1285usize;
        let h = 24usize;
        let d = 64usize;
        let n = s * h * d;
        let q_f32 = rng.randn_vec(n);
        let k_f32 = rng.randn_vec(n);
        let v_f32 = rng.randn_vec(n);
        let to_f16 = |src: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&vae_video::f32_to_f16_bits(v).to_le_bytes());
            }
            out
        };
        let q_gpu = cuda_mem::GpuBuf::alloc(n * 2);
        let k_gpu = cuda_mem::GpuBuf::alloc(n * 2);
        let v_gpu = cuda_mem::GpuBuf::alloc(n * 2);
        let o_ref = cuda_mem::GpuBuf::alloc(n * 2);
        let o_sage = cuda_mem::GpuBuf::alloc(n * 2);
        q_gpu.copy_from_host(&to_f16(&q_f32), stream);
        k_gpu.copy_from_host(&to_f16(&k_f32), stream);
        v_gpu.copy_from_host(&to_f16(&v_f32), stream);
        let scratch = cuda_mem::GpuBuf::alloc(unsafe { ffi::h3_sage_scratch_bytes(s as i32, h as i32, d as i32) });
        let scale = (d as f32).powf(-0.5);
        let ss = (h * d) as i64;
        let sh = d as i64;

        ffi::cuda_check(
            unsafe {
                ffi::h3_flash_attn_f16(
                    ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_ref.ptr,
                    1, s as i32, s as i32, h as i32, h as i32, d as i32,
                    0, ss, sh, 0, ss, sh, 0, ss, sh, 0, ss, sh, scale, 0,
                )
            },
            "flash_attn_f16",
        );
        ctx.sync();
        let t0 = Instant::now();
        for _ in 0..20 {
            ffi::cuda_check(
                unsafe {
                    ffi::h3_flash_attn_f16(
                        ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_ref.ptr,
                        1, s as i32, s as i32, h as i32, h as i32, d as i32,
                        0, ss, sh, 0, ss, sh, 0, ss, sh, 0, ss, sh, scale, 0,
                    )
                },
                "flash_attn_f16 bench",
            );
        }
        ctx.sync();
        let ms_exact = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;

        ffi::cuda_check(
            unsafe {
                ffi::h3_sage_attn_d64_f16(
                    ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_sage.ptr,
                    s as i32, h as i32, ss, sh, ss, sh, ss, sh, ss, sh, scale, scratch.ptr,
                )
            },
            "sage_d64 warmup",
        );
        ctx.sync();
        let t1 = Instant::now();
        for _ in 0..20 {
            ffi::cuda_check(
                unsafe {
                    ffi::h3_sage_attn_d64_f16(
                        ctx.raw, q_gpu.ptr, k_gpu.ptr, v_gpu.ptr, o_sage.ptr,
                        s as i32, h as i32, ss, sh, ss, sh, ss, sh, ss, sh, scale, scratch.ptr,
                    )
                },
                "sage_d64 bench",
            );
        }
        ctx.sync();
        let ms_sage = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;

        let f16_to_f32 = |hbits: u16| -> f32 {
            let sign = ((hbits >> 15) & 1) as u32;
            let exp = ((hbits >> 10) & 0x1f) as i32;
            let mant = (hbits & 0x3ff) as u32;
            let bits = if exp == 0 {
                if mant == 0 { sign << 31 } else {
                    let mut m = mant;
                    let mut e = -14i32;
                    while (m & 0x400) == 0 { m <<= 1; e -= 1; }
                    m &= 0x3ff;
                    (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
                }
            } else if exp == 31 {
                (sign << 31) | (0xff << 23) | (mant << 13)
            } else {
                (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
            };
            f32::from_bits(bits)
        };
        let mut ref_bytes = vec![0u8; n * 2];
        let mut sage_bytes = vec![0u8; n * 2];
        o_ref.copy_to_host(&mut ref_bytes, stream);
        o_sage.copy_to_host(&mut sage_bytes, stream);
        ctx.sync();
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut ns = 0.0f64;
        let mut max_d = 0.0f32;
        for i in 0..n {
            let a = f16_to_f32(u16::from_le_bytes([ref_bytes[2 * i], ref_bytes[2 * i + 1]]));
            let b = f16_to_f32(u16::from_le_bytes([sage_bytes[2 * i], sage_bytes[2 * i + 1]]));
            max_d = max_d.max((a - b).abs());
            dot += (a as f64) * (b as f64);
            nr += (a as f64) * (a as f64);
            ns += (b as f64) * (b as f64);
        }
        let cos = dot / (nr.sqrt() * ns.sqrt() + 1e-12);
        println!(
            "  [D=64  FP16 S={:5}, H={}] Exact={:6.2}ms | SageD64={:6.2}ms ({:.2}x, cos={:.6}, max={:.4})",
            s, h, ms_exact, ms_sage, ms_exact / ms_sage, cos, max_d
        );
    }
}

fn print_usage() {
    #[cfg(feature = "hip")]
    let banner = "h3rust — MiniMax H3 Standalone Rust + HIP/ROCm C++20 Engine (AMD RDNA4 gfx1200/gfx1201)";
    #[cfg(not(feature = "hip"))]
    let banner = "h3rust — MiniMax H3 Standalone Rust + CUDA C++20 Engine (RTX 5090 sm_120a)";
    println!(
        r#"{}

Commands:
  h3rust info
  h3rust reset-gpu <--pci-bus <hex> | --device <id>>
  h3rust generate [options]
  h3rust run-manifest <project.json> [--device <id> | --pci-bus <hex>] [--cancel-file <path>] [--save-chain-frames]
  h3rust bench-load <safetensors_path> [device_id]
  h3rust bench-gemm
  h3rust bench-attn

Generate Options (Ref2VA + AddGuide / FL2VA):
  --model <ref2va|fl2va|path>       DiT checkpoint (default: ref2va)
  --qwen <path>                     Qwen3-VL-32B NVFP4 safetensors
  --video-vae <path>                Video VAE FP16 safetensors
  --audio-vae <path>                Audio VAE FP32 safetensors
  --tokenizer <dir>                 Qwen tokenizer dir
  --lora <path|turbo>[:str][:mode]  Repeatable LoRA ('turbo' = bundled Turbo 4-step LoRA; mode: comfy [default], bypass, f32merge)
  --prompt <text>                   Generation prompt (use <Picture i>, <Video k>, <Audio j>)
  --prompt-file <path>              Read UTF-8 generation prompt from file (avoids shell escaping)
  --negative-prompt <text>          Negative prompt (used when --cfg > 1.0)
  --width <px>                      Output width, multiple of 32 (default: 1280)
  --height <px>                     Output height, multiple of 32 (default: 704)
  --frames <n>                      Frame count at 24 fps, aligned to 17k+5 (default: 124)
  --fps <n>                         FPS (default: 24)
  --ref-video <path>                Repeatable gray previz video (up to 3, 24fps, 17k+5)
  --ref-video-audio <idx:path>      Optional soundtrack for 1-based ref-video index
  --ref-image <path>                Repeatable reference image (up to 9: character, face, room, start key)
  --ref-image-size <match|max>      Reference image sizing policy (default: match)
  --ref-image-scale <f32>           Spatial scale for --ref-image Video-VAE encoding (default: 1.0; 0.25..=1.0; Qwen keeps full res)
  --first-key <path>                Start keyframe anchored at frame 0 (separate from ref-images)
  --last-key <path>                 Optional end keyframe anchored at last frame
  --guide-key <frame_idx:path>      Repeatable arbitrary AddGuide keyframe (negative resolves from end)
  --guide-video <path>              Continuation anchor video (encodes last N frames + tail audio at frame 0)
  --guide-video-frames <n>          Number of tail frames for --guide-video (default: 22 = 17*1+5)
  --context-windows                 Enable optional sliding-window generation for long cuts (>15s / >cw-length)
  --cw-length <n>                   Context window length in frames, 17k+5 (default: 209)
  --cw-overlap <n>                  Context window overlap in frames, 17k+5 (default: 39)
  --cw-carry <n>                    Carried video anchor frames during sequential phase, 17k+5 (default: 22)
  --cw-seq-steps <n>                Sequential carry steps before joint pyramid fusion (default: auto)
  --cw-prompt <text>                Repeatable per-window prompt for --context-windows (W0, W1, ...)
  --cw-prompt-file <path>           Repeatable per-window prompt file for --context-windows
  --cw-config <path.json>           Per-window JSON config ([{{prompt, ref_images, ref_videos}}, ...])
  --dialogue-wav <path>             Dialogue WAV anchored at frame 0 (AddGuide CondAudio)
  --lock-audio-wav <path>           Lock target audio latent to WAV (EP07H3LockAudio: noise_mask=0, t_a=1.0)
  --ref-audio <path>                Repeatable standalone reference audio (up to 3)
  --silence                         Anchor digital silence at frame 0 (non-dialogue cut, mouth stays closed)
  --fl2va-mode                      Treat first/last keyframes as FL2VA <Picture> vision inputs
  --strict-ref-guard                Fail fast before GPU/model load on Ref2VA with 0 visual anchors or FL2VA/Ref2VA mismatch (also H3_STRICT_REF_GUARD=1)
  --preset <express3|turbo4|turbo8> Schedule preset (default: express3 = ManualSigmas 1.0,0.96,0.706,0 + euler)
  --express3                        Shortcut for Express 3-step (ManualSigmas 1.0,0.96,0.706,0.0 + euler)
  --sigmas <list>                   Custom ManualSigmas (e.g. "1.0,0.96,0.706,0.0")
  --steps <n>                       Sampling steps (overrides default Express 3 unless --sigmas is given)
  --sampler <euler|res_multistep>   Sampler (default: euler for express3)
  --scheduler <simple|beta|normal>  Scheduler (used when --sigmas is not set)
  --cfg <f32>                       CFG scale (default: 1.0 for Turbo/Express3/Pika/DMAD)
  --shift-video <f64>               Video flow shift (default: 12.0)
  --shift-audio <f64>               Audio flow shift (default: 3.0)
  --no-cond-noise-aug               Disable condition noise augmentation (sets visual/audio aug=1.0)
  --visual-cond-noise-aug <f64>     Visual condition noise aug level (default: 0.999)
  --ref-cond-noise-aug <f64>        Noise aug level specifically for --ref-image (default: inherit --visual-cond-noise-aug; 0.0..=1.0)
  --audio-cond-noise-aug <f64>      Audio condition noise aug level (default: 1.0)
  --ref-rope-t-gap <f64>            Experimental extra temporal RoPE gap after Ref blocks (default: 0.0; 0.0..=64.0)
  --seed <u64>                      Random seed (default: 42)
  --attn <fp8-hq|fp8|sparse|exact>  Attention kernel (default: fp8-hq = 100% Dense FP8++ early + BF16 final; fp8 = all-step Dense FP8++)
  --sparse-tau <f32>                Block-sparse tau (default: 0.0 = 100% Dense; e.g. 0.75–1.2 for sparse acceleration)
  --dense-head-blocks <n>           Always-dense prefix blocks when sparse is enabled (default: 32)
  --dense-first-step                Run step 0 (sigma=1.0) dense when sparse is enabled (default: on)
  --no-dense-first-step             Disable dense step 0 (use sparse attention on all steps when --sparse-tau > 0)
  --fp8-pv-step0                    Hybrid INT8-QK/FP8-PV on Step 0 + BF16-PV on detail steps 2+
  --fp8-pv                          Use INT8-QK + FP8-PV (FP32 acc) TensorCore MMA on all steps
  --fp8-attn                        Use FP8-QK + FP8-PV (FP16 acc, mma_fp8.mma_fp8) on all steps (compatible with --sparse-tau)
  --dense-fp8                       100% Dense full-previz mma_fp8.mma_fp8 (--fp8-attn --sparse-tau 0 --previz-band-sec 0 --pv-skip -1000)
  --dense-fp8-hq                    100% Dense hybrid: mma_fp8.mma_fp8 on early steps + exact INT8-QK/BF16-PV on final detail step (default)
  --no-fp8-pv                       Use exact BF16 PV TensorCore MMA on all steps (highest fidelity)
  --pv-skip <log2_thresh>           SpargeAttn dynamic PV-Skip threshold in log2 space (default: -1000 disabled; e.g. -12.0 ultra-safe)
  --rdna4-pv-skip                   RDNA4 HIP opt-in: enable ultra-safe Wave32 PV-Skip (-12.0 = 2^-12) on FP8++ early steps (or set H3_RDNA4_PV_SKIP=1/-12/-10)
  --previz-band-sec <sec>           Previz temporal-band half-width in seconds for sparse steps (default: 0 disabled; e.g. 1.5–2.0 for sparse)
  --previz-scale <f32>              Spatial scale for --ref-video previz encoding (default: 0.5 = half W/H, keeps all frames; 1.0 = native)
  --video-vae-int8                  Enable fast W8A8 CUTLASS INT8 Video VAE decoder (default: on, PSNR 51.78 dB)
  --no-video-vae-int8               Force exact FP16 Video VAE decoder
  --torch-rng                       Use ComfyUI/PyTorch-exact CPU MT19937 initial noise RNG (default: on)
  --legacy-rng                      Use legacy SplitMix64 initial noise RNG
  --cond-cache-dir <dir>            Disk cache dir for Phase 1 conditioning & media latents (also env H3_COND_CACHE_DIR)
  --out <prefix>                    Output prefix (writes _master_10bit444.mp4, _preview_8bit420.mp4, .wav)
  --no-preview                      Skip 8-bit 4:2:0 H.264 preview stream
  --video-only                      Skip Audio VAE decode, .wav export, and MP4 audio muxing (video-only output)
  --qc-sheet <path|auto>            Export native QC contact sheet (.jpg/.png/.webp, or 'auto' -> <out>_qc_sheet.jpg)
  --qc-grid <CxR>                   Contact sheet grid cols x rows (default: 4x2; 1..=12 each, max 64 tiles)
  --qc-tile-width <px>              Contact sheet tile width in px (default: 0 = auto min(width, 480); >= 64)
  --no-qc-labels                    Disable 5x7 frame/time label overlay on QC contact sheet tiles
  --device <id>                     CUDA device index (default: auto RTX 5090)
  --pci-bus <hex>                   Pin GPU by PCI bus ID hex (e.g. 02/04 for 5090, 07 for 4090)
  --cancel-file <path>              Gracefully stop after current GPU layer & reset device when file appears
  --offload-layers <n>              DiT blocks offloaded to pinned host RAM (default: auto; 0 on 5090, 22 on 4090)
  --init-noise-v <bin>              Inject f32 initial video noise binary (for PSNR verification)
  --init-noise-a <bin>              Inject f32 initial audio noise binary (for PSNR verification)
  --dump-latent-dir <dir>           Dump sampled latents & decoded RGB/audio binaries
  --skip-decode                     Stop after sampling (skip VAE decode & FFmpeg)"#,
        banner
    );
}

fn parse_pci_bus_hex(s: &str) -> Result<i32, String> {
    let trimmed = s.trim();
    let hex_part = if let Some(rest) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        rest
    } else if trimmed.contains(':') {
        let parts: Vec<&str> = trimmed.split(':').collect();
        if parts.len() >= 3 {
            parts[1]
        } else {
            parts[0]
        }
    } else {
        trimmed
    };
    i32::from_str_radix(hex_part, 16)
        .map_err(|_| format!("invalid --pci-bus hex value '{}'", s))
}

struct ParsedGenerate {
    models: pipeline::ModelPaths,
    loras: Vec<dit::LoraSpec>,
    req: pipeline::CutRequest,
    device: Option<i32>,
    offload_override: i32,
    cancel_file: Option<String>,
    show_help: bool,
}

fn parse_generate_args(args: &[String]) -> Result<ParsedGenerate, String> {
    let mut models = pipeline::ModelPaths::default();
    let mut loras: Vec<dit::LoraSpec> = Vec::new();
    let mut req = pipeline::CutRequest::default();
    let mut device: Option<i32> = None;
    let mut offload_override: i32 = -1;
    let mut cancel_file: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("Missing value for {}", name))
        };
        match flag {
            "--model" => models.dit_path = pipeline::resolve_model_path(&next(&mut i, flag)?),
            "--qwen" => models.qwen_path = next(&mut i, flag)?,
            "--video-vae" => models.video_vae_path = next(&mut i, flag)?,
            "--audio-vae" => models.audio_vae_path = next(&mut i, flag)?,
            "--tokenizer" => models.tokenizer_dir = next(&mut i, flag)?,
            "--lora" => {
                let s = next(&mut i, flag)?;
                loras.push(pipeline::parse_lora_spec(&s)?);
            }
            "--id" => req.id = next(&mut i, flag)?,
            "--prompt" => req.prompt = tokenizer::normalize_prompt_text(&next(&mut i, flag)?),
            "--prompt-file" => {
                let p = next(&mut i, flag)?;
                let raw = fs::read_to_string(&p)
                    .map_err(|e| format!("Failed to read --prompt-file {}: {}", p, e))?;
                req.prompt = tokenizer::normalize_prompt_text(&raw);
            }
            "--negative-prompt" => {
                req.negative_prompt = Some(tokenizer::normalize_prompt_text(&next(&mut i, flag)?));
            }
            "--width" => {
                let s = next(&mut i, flag)?;
                req.width = s.parse().map_err(|_| format!("invalid --width '{}'", s))?;
            }
            "--height" => {
                let s = next(&mut i, flag)?;
                req.height = s.parse().map_err(|_| format!("invalid --height '{}'", s))?;
            }
            "--frames" => {
                let s = next(&mut i, flag)?;
                req.frames = s.parse().map_err(|_| format!("invalid --frames '{}'", s))?;
            }
            "--fps" => {
                let s = next(&mut i, flag)?;
                req.fps = s.parse().map_err(|_| format!("invalid --fps '{}'", s))?;
            }
            "--ref-video" => req.ref_videos.push(next(&mut i, flag)?),
            "--ref-video-audio" => {
                let v = next(&mut i, flag)?;
                let colon = v
                    .find(':')
                    .ok_or_else(|| "--ref-video-audio expects <1-based-idx>:<path>".to_string())?;
                let idx: usize = v[..colon]
                    .parse()
                    .map_err(|_| format!("bad ref-video index in '{}'", v))?;
                req.ref_video_audios.push((idx, v[colon + 1..].to_string()));
            }
            "--ref-image" => req.ref_images.push(next(&mut i, flag)?),
            "--ref-image-size" => req.ref_image_size = next(&mut i, flag)?,
            "--ref-image-scale" => {
                let s = next(&mut i, flag)?;
                req.ref_image_scale = s.parse().map_err(|_| format!("invalid --ref-image-scale '{}'", s))?;
            }
            "--first-key" => req.first_key = Some(next(&mut i, flag)?),
            "--last-key" => req.last_key = Some(next(&mut i, flag)?),
            "--guide-key" => {
                let v = next(&mut i, flag)?;
                let colon = v
                    .find(':')
                    .ok_or_else(|| format!("--guide-key expects <frame_idx>:<path>, got '{}'", v))?;
                let idx: isize = v[..colon]
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid frame_idx in --guide-key '{}'", v))?;
                req.guide_keys.push((idx, v[colon + 1..].to_string()));
            }
            "--guide-video" => req.guide_video = Some(next(&mut i, flag)?),
            "--guide-video-frames" => {
                let s = next(&mut i, flag)?;
                req.guide_video_frames = s
                    .parse()
                    .map_err(|_| format!("invalid --guide-video-frames '{}'", s))?;
            }
            "--context-windows" => req.context_windows = true,
            "--no-context-windows" => req.context_windows = false,
            "--cw-length" => {
                let s = next(&mut i, flag)?;
                req.cw_length = s.parse().map_err(|_| format!("invalid --cw-length '{}'", s))?;
            }
            "--cw-overlap" => {
                let s = next(&mut i, flag)?;
                req.cw_overlap = s.parse().map_err(|_| format!("invalid --cw-overlap '{}'", s))?;
            }
            "--cw-carry" => {
                let s = next(&mut i, flag)?;
                req.cw_carry_frames = s.parse().map_err(|_| format!("invalid --cw-carry '{}'", s))?;
            }
            "--cw-seq-steps" => {
                let s = next(&mut i, flag)?;
                req.cw_seq_steps = Some(
                    s.parse()
                        .map_err(|_| format!("invalid --cw-seq-steps '{}'", s))?,
                );
            }
            "--cw-prompt" => req.cw_prompts.push(next(&mut i, flag)?),
            "--cw-prompt-file" => {
                let p = next(&mut i, flag)?;
                let txt = fs::read_to_string(&p)
                    .map_err(|e| format!("read --cw-prompt-file {}: {}", p, e))?;
                req.cw_prompts.push(txt);
            }
            "--cw-config" => {
                let p = next(&mut i, flag)?;
                let txt = fs::read_to_string(&p)
                    .map_err(|e| format!("read --cw-config {}: {}", p, e))?;
                let jv = json::parse_json(&txt)
                    .map_err(|e| format!("parse --cw-config {}: {}", p, e))?;
                let arr = jv
                    .as_array()
                    .or_else(|| jv.get("windows").and_then(|w| w.as_array()))
                    .ok_or_else(|| format!("--cw-config {} must be a JSON array or {{\"windows\":[...]}}", p))?;
                req.cw_windows.clear();
                for item in arr {
                    let prompt = item
                        .get("prompt")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .filter(|s| !s.trim().is_empty());
                    let ref_images = item
                        .get("ref_images")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str())
                                .filter(|s| !s.trim().is_empty())
                                .map(|s| s.to_string())
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    let ref_videos = item
                        .get("ref_videos")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str())
                                .filter(|s| !s.trim().is_empty())
                                .map(|s| s.to_string())
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    req.cw_windows.push(pipeline::CwWindowOverride {
                        prompt,
                        ref_images,
                        ref_videos,
                    });
                }
            }
            "--dialogue-wav" => req.dialogue_wav = Some(next(&mut i, flag)?),
            "--lock-audio-wav" => req.lock_audio_wav = Some(next(&mut i, flag)?),
            "--ref-audio" => req.ref_audios.push(next(&mut i, flag)?),
            "--silence" => req.silence = true,
            "--fl2va-mode" => req.is_fl2va_mode = true,
            "--strict-ref-guard" => req.strict_ref_guard = true,
            "--no-strict-ref-guard" => req.strict_ref_guard = false,
            "--preset" => {
                let p = next(&mut i, flag)?;
                req.apply_preset(&p)?;
            }
            "--express3" => {
                req.apply_preset("express3")?;
            }
            "--sigmas" => {
                let s = next(&mut i, flag)?;
                let ms = pipeline::parse_sigmas_str(&s)?;
                req.steps = ms.len() - 1;
                req.manual_sigmas = Some(ms);
                req.scheduler = "manual".to_string();
            }
            "--steps" => {
                let s = next(&mut i, flag)?;
                req.steps = s.parse().map_err(|_| format!("invalid --steps '{}'", s))?;
                req.manual_sigmas = None;
                if req.scheduler == "manual" {
                    req.scheduler = "simple".to_string();
                }
            }
            "--sampler" => req.sampler = next(&mut i, flag)?,
            "--scheduler" => {
                req.scheduler = next(&mut i, flag)?;
                if req.scheduler != "manual" {
                    req.manual_sigmas = None;
                }
            }
            "--cfg" => {
                let s = next(&mut i, flag)?;
                req.cfg = s.parse().map_err(|_| format!("invalid --cfg '{}'", s))?;
            }
            "--shift-video" => {
                let s = next(&mut i, flag)?;
                req.shift_video = s.parse().map_err(|_| format!("invalid --shift-video '{}'", s))?;
            }
            "--shift-audio" => {
                let s = next(&mut i, flag)?;
                req.shift_audio = s.parse().map_err(|_| format!("invalid --shift-audio '{}'", s))?;
            }
            "--no-cond-noise-aug" => {
                req.visual_cond_noise_aug = 1.0;
                req.audio_cond_noise_aug = 1.0;
            }
            "--visual-cond-noise-aug" => {
                let s = next(&mut i, flag)?;
                req.visual_cond_noise_aug = s.parse().map_err(|_| format!("invalid --visual-cond-noise-aug '{}'", s))?;
            }
            "--ref-cond-noise-aug" => {
                let s = next(&mut i, flag)?;
                req.ref_cond_noise_aug = Some(
                    s.parse()
                        .map_err(|_| format!("invalid --ref-cond-noise-aug '{}'", s))?,
                );
            }
            "--audio-cond-noise-aug" => {
                let s = next(&mut i, flag)?;
                req.audio_cond_noise_aug = s.parse().map_err(|_| format!("invalid --audio-cond-noise-aug '{}'", s))?;
            }
            "--ref-rope-t-gap" => {
                let s = next(&mut i, flag)?;
                req.ref_rope_t_gap = s.parse().map_err(|_| format!("invalid --ref-rope-t-gap '{}'", s))?;
            }
            "--denoise" => {
                let s = next(&mut i, flag)?;
                req.denoise = s.parse().map_err(|_| format!("invalid --denoise '{}'", s))?;
            }
            "--seed" => {
                let s = next(&mut i, flag)?;
                req.seed = s.parse().map_err(|_| format!("invalid --seed '{}'", s))?;
            }
            "--attn" => {
                let m = next(&mut i, flag)?;
                match m.as_str() {
                    "exact" => req.use_sparse_attn = false,
                    "fp8" | "fp8++" | "dense-fp8" => {
                        req.use_sparse_attn = true;
                        req.fp8_pv_mode = pipeline::Fp8PvMode::Fp8QkPv;
                        req.sparse_tau = 0.0;
                        req.previz_band_sec = 0.0;
                    }
                    "fp8-hq" | "fp8++_hq" | "dense-fp8-hq" | "fp8_hq" => {
                        req.use_sparse_attn = true;
                        req.fp8_pv_mode = pipeline::Fp8PvMode::Fp8QkPvDetailBf16;
                        req.sparse_tau = 0.0;
                        req.previz_band_sec = 0.0;
                    }
                    _ => req.use_sparse_attn = true,
                }
            }
            "--sparse-tau" => {
                let s = next(&mut i, flag)?;
                req.sparse_tau = s.parse().map_err(|_| format!("invalid --sparse-tau '{}'", s))?;
            }
            "--dense-head-blocks" => {
                let s = next(&mut i, flag)?;
                req.dense_head_blocks = s.parse().map_err(|_| format!("invalid --dense-head-blocks '{}'", s))?;
            }
            "--dense-first-step" => req.dense_first_step = true,
            "--no-dense-first-step" => req.dense_first_step = false,
            "--fp8-pv-step0" => req.fp8_pv_mode = pipeline::Fp8PvMode::Step0Only,
            "--fp8-pv" => req.fp8_pv_mode = pipeline::Fp8PvMode::All,
            "--fp8-attn" => req.fp8_pv_mode = pipeline::Fp8PvMode::Fp8QkPv,
            "--dense-fp8" => {
                req.use_sparse_attn = true;
                req.fp8_pv_mode = pipeline::Fp8PvMode::Fp8QkPv;
                req.sparse_tau = 0.0;
                req.previz_band_sec = 0.0;
            }
            "--dense-fp8-hq" => {
                req.use_sparse_attn = true;
                req.fp8_pv_mode = pipeline::Fp8PvMode::Fp8QkPvDetailBf16;
                req.sparse_tau = 0.0;
                req.previz_band_sec = 0.0;
            }
            "--no-fp8-pv" => req.fp8_pv_mode = pipeline::Fp8PvMode::Off,
            "--pv-skip" => {
                let s = next(&mut i, flag)?;
                req.pv_skip_log2 = s.parse().map_err(|_| format!("invalid --pv-skip '{}'", s))?;
            }
            "--rdna4-pv-skip" => {
                // Ultra-safe RDNA4 Wave32 PV-Skip (2^-12 = 0.024% threshold on FP8++ early steps;
                // final BF16-PV detail step always remains exact).
                req.pv_skip_log2 = -12.0;
            }
            "--previz-band-sec" => {
                let s = next(&mut i, flag)?;
                req.previz_band_sec = s.parse().map_err(|_| format!("invalid --previz-band-sec '{}'", s))?;
            }
            "--previz-scale" => {
                let s = next(&mut i, flag)?;
                req.previz_scale = s.parse().map_err(|_| format!("invalid --previz-scale '{}'", s))?;
            }
            "--video-vae-int8" => req.video_vae_int8 = true,
            "--no-video-vae-int8" => req.video_vae_int8 = false,
            "--torch-rng" => req.use_torch_rng = true,
            "--legacy-rng" => req.use_torch_rng = false,
            "--cond-cache-dir" => req.cond_cache_dir = Some(next(&mut i, flag)?),
            "--out" => req.out_prefix = next(&mut i, flag)?,
            "--no-preview" => req.export_preview = false,
            "--video-only" => req.video_only = true,
            "--qc-sheet" => req.qc_sheet_path = Some(next(&mut i, flag)?),
            "--qc-grid" => {
                let s = next(&mut i, flag)?;
                req.qc_grid = io_media::parse_qc_grid(&s)?;
            }
            "--qc-tile-width" => {
                let s = next(&mut i, flag)?;
                req.qc_tile_width = s
                    .parse()
                    .map_err(|_| format!("invalid --qc-tile-width '{}'", s))?;
            }
            "--no-qc-labels" => req.qc_labels = false,
            "--device" => {
                let s = next(&mut i, flag)?;
                device = Some(s.parse().map_err(|_| format!("invalid --device '{}'", s))?);
            }
            "--offload-layers" => {
                let s = next(&mut i, flag)?;
                offload_override = s
                    .parse()
                    .map_err(|_| format!("invalid integer for --offload-layers '{}'", s))?;
            }
            "--pci-bus" => {
                let s = next(&mut i, flag)?;
                let bus = parse_pci_bus_hex(&s)?;
                device = Some(cuda_mem::GpuContext::find_by_pci_bus(bus)?);
            }
            "--cancel-file" => {
                cancel_file = Some(next(&mut i, flag)?);
            }
            "--init-noise-v" => req.init_noise_v_path = Some(next(&mut i, flag)?),
            "--init-noise-a" => req.init_noise_a_path = Some(next(&mut i, flag)?),
            "--dump-latent-dir" => req.dump_latent_dir = Some(next(&mut i, flag)?),
            "--skip-decode" => req.skip_decode = true,
            "--help" | "-h" => {
                return Ok(ParsedGenerate {
                    models,
                    loras,
                    req,
                    device,
                    offload_override,
                    cancel_file,
                    show_help: true,
                });
            }
            other => {
                return Err(format!("Unknown option '{}'", other));
            }
        }
        i += 1;
    }

    Ok(ParsedGenerate {
        models,
        loras,
        req,
        device,
        offload_override,
        cancel_file,
        show_help: false,
    })
}

fn cmd_generate(args: &[String]) {
    let parsed = match parse_generate_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{}", e);
            std::process::exit(1);
        }
    };
    if parsed.show_help {
        print_usage();
        return;
    }
    dit::OFFLOAD_LAYERS_OVERRIDE.store(parsed.offload_override, std::sync::atomic::Ordering::Relaxed);
    cuda_mem::set_cancel_file(parsed.cancel_file);

    if let Err(e) = pipeline::run_cuts(&parsed.models, &parsed.loras, &[parsed.req], parsed.device) {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

/// Persistent GPU worker mode (`h3rust worker [--pci-bus <hex> | --device <id>]`).
/// Keeps MiniMax H3 DiT + LoRAs resident across jobs via a line-based stdin/stdout protocol:
///   - `RUN <json-array-of-cli-args>` -> runs one job and emits `@@H3_JOB_DONE ok|cancelled|err ...`
///   - `UNLOAD` -> drops resident DiT weights and emits `@@H3_UNLOADED`
///   - `PING` -> emits `@@H3_PONG`
///   - `QUIT` (or stdin EOF) -> drops GPU context cleanly and exits
fn cmd_worker(args: &[String]) {
    use std::io::{BufRead, Write};

    let mut device: Option<i32> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                let s = args.get(i + 1).expect("missing value for --device");
                device = Some(s.parse().expect("invalid --device"));
                i += 2;
            }
            "--pci-bus" => {
                let s = args.get(i + 1).expect("missing value for --pci-bus");
                let bus = parse_pci_bus_hex(s).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    std::process::exit(1);
                });
                device = Some(
                    cuda_mem::GpuContext::find_by_pci_bus(bus).unwrap_or_else(|e| {
                        eprintln!("{}", e);
                        std::process::exit(1);
                    }),
                );
                i += 2;
            }
            other => {
                eprintln!("Unknown option '{}' for worker", other);
                std::process::exit(1);
            }
        }
    }

    let ctx = cuda_mem::GpuContext::create(device);
    let total_vram_gib = ctx.total_vram as f64 / (1024.0 * 1024.0 * 1024.0);
    let mut ring = if total_vram_gib < 20.0 {
        safetensors::PinnedRingLoader::new_compact()
    } else {
        safetensors::PinnedRingLoader::new_rtx5090_default()
    };
    let mut dit_cache: Option<pipeline::PersistentDitCache> = None;

    println!("@@H3_WORKER_READY {} {}", ctx.device_id, ctx.device_name);
    let _ = std::io::stdout().flush();

    let stdin = std::io::stdin();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "QUIT" {
            break;
        }
        if trimmed == "PING" {
            println!("@@H3_PONG");
            let _ = std::io::stdout().flush();
            continue;
        }
        if trimmed == "UNLOAD" {
            dit_cache = None;
            ctx.sync();
            println!("@@H3_UNLOADED");
            let _ = std::io::stdout().flush();
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("RUN ") {
            let parsed_res: Result<ParsedGenerate, String> = (|| {
                let jv = json::parse_json(rest)?;
                let arr = jv.as_array().ok_or("RUN payload must be JSON array")?;
                let mut cli_args: Vec<String> = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or("RUN arg must be string")?;
                    cli_args.push(s.to_string());
                }
                let slice = if cli_args.first().map(|s| s.as_str()) == Some("generate") {
                    &cli_args[1..]
                } else {
                    &cli_args[..]
                };
                parse_generate_args(slice)
            })();

            match parsed_res {
                Err(e) => {
                    let one_line = e.replace('\r', " ").replace('\n', " ");
                    eprintln!("Error: {}", one_line);
                    println!("@@H3_JOB_DONE err {}", one_line);
                    let _ = std::io::stdout().flush();
                }
                Ok(parsed) => {
                    dit::OFFLOAD_LAYERS_OVERRIDE
                        .store(parsed.offload_override, std::sync::atomic::Ordering::Relaxed);
                    cuda_mem::reset_cancel_state(parsed.cancel_file);
                    let res = pipeline::run_cuts_with_cache(
                        &ctx,
                        &mut ring,
                        &mut dit_cache,
                        &parsed.models,
                        &parsed.loras,
                        &[parsed.req],
                        true,
                    );
                    let was_cancelled = cuda_mem::is_cancelled();
                    cuda_mem::reset_cancel_state(None);
                    match res {
                        Ok(()) => {
                            println!("@@H3_JOB_DONE ok");
                        }
                        Err(_) if was_cancelled => {
                            ctx.sync();
                            println!("@@H3_JOB_DONE cancelled");
                        }
                        Err(e) => {
                            ctx.sync();
                            let one_line = e.replace('\r', " ").replace('\n', " ");
                            eprintln!("Error: {}", one_line);
                            println!("@@H3_JOB_DONE err {}", one_line);
                        }
                    }
                    let _ = std::io::stdout().flush();
                }
            }
        }
    }

    drop(dit_cache);
    ctx.sync();
}

/// bench-encode: run only the Video VAE encoder on real inputs and dump latents.
/// Env H3_VAE_ENC_LEGACY=1 runs the original pre-optimization encoder path for A/B verification.
fn cmd_bench_encode(args: &[String]) {
    let mut vae_path = pipeline::ModelPaths::default().video_vae_path;
    let mut device: Option<i32> = None;
    let mut ref_video: Option<String> = None;
    let mut frames = 277usize;
    let mut fps = 24usize;
    let mut width = 1280usize;
    let mut height = 704usize;
    let mut images: Vec<String> = Vec::new();
    let mut ref_images: Vec<String> = Vec::new();
    let mut out_dir = String::from(".");
    let mut i = 0usize;
    while i < args.len() {
        let v = |i: usize| {
            args.get(i + 1).cloned().unwrap_or_else(|| {
                eprintln!("missing value for {}", args[i]);
                std::process::exit(1)
            })
        };
        match args[i].as_str() {
            "--pci-bus" => {
                let bus = parse_pci_bus_hex(&v(i)).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    std::process::exit(1)
                });
                device = Some(cuda_mem::GpuContext::find_by_pci_bus(bus).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    std::process::exit(1)
                }));
            }
            "--device" => device = v(i).parse().ok(),
            "--video-vae" => vae_path = v(i),
            "--ref-video" => ref_video = Some(v(i)),
            "--frames" => frames = v(i).parse().unwrap(),
            "--fps" => fps = v(i).parse().unwrap(),
            "--width" => width = v(i).parse().unwrap(),
            "--height" => height = v(i).parse().unwrap(),
            "--image" => images.push(v(i)),
            "--ref-image" => ref_images.push(v(i)),
            "--out-dir" => out_dir = v(i),
            other => {
                eprintln!("bench-encode: unknown flag {}", other);
                std::process::exit(1);
            }
        }
        i += 2;
    }
    fs::create_dir_all(&out_dir).expect("create out dir");
    let legacy = env::var("H3_VAE_ENC_LEGACY")
        .map(|s| s == "1")
        .unwrap_or(false);
    let ctx = cuda_mem::GpuContext::create(device);
    println!(
        "bench-encode on GPU {}: {} | path={}",
        ctx.device_id,
        ctx.device_name,
        if legacy { "legacy" } else { "new" }
    );
    let mut ring = safetensors::PinnedRingLoader::new_compact();
    let t0 = Instant::now();
    let vvae = vae_video::VideoVae::load(&ctx, &mut ring, &vae_path, true, false)
        .expect("load video vae");
    println!(
        "Loaded Video VAE encoder in {:.3}s",
        t0.elapsed().as_secs_f64()
    );
    let mut total_enc = 0.0f64;
    let mut summary = String::new();

    let run = |name: &str,
                   rgb: &[f32],
                   t: usize,
                   h: usize,
                   w: usize,
                   total_enc: &mut f64,
                   summary: &mut String| {
        ctx.sync();
        let te = Instant::now();
        let (z, zt, zh, zw) = vvae.encode_video(&ctx, rgb, t, h, w);
        ctx.sync();
        let dt = te.elapsed().as_secs_f64();
        *total_enc += dt;
        let line = format!(
            "{}: {} frames {}x{} -> latent [24,{},{},{}] encode {:.3}s",
            name, t, w, h, zt, zh, zw, dt
        );
        println!("{}", line);
        summary.push_str(&line);
        summary.push('\n');
        write_f32_bin(&format!("{}/{}.bin", out_dir, name), &z);
    };

    for (k, p) in ref_images.iter().enumerate() {
        let (ow, oh) = io_media::probe_image_size(p).expect("probe");
        let scale = (((width * height) as f64 / (ow * oh) as f64).sqrt()).min(1.0);
        let tw = 32usize.max((ow as f64 * scale / 32.0).round() as usize * 32);
        let th = 32usize.max((oh as f64 * scale / 32.0).round() as usize * 32);
        let (rgb, rw, rh) =
            io_media::load_image_rgb_f32(p, Some(tw), Some(th), false).expect("load ref image");
        run(
            &format!("refimg{}", k),
            &rgb,
            1,
            rh,
            rw,
            &mut total_enc,
            &mut summary,
        );
    }
    for (k, p) in images.iter().enumerate() {
        let (rgb, rw, rh) =
            io_media::load_image_rgb_f32(p, Some(width), Some(height), true).expect("load image");
        run(
            &format!("key{}", k),
            &rgb,
            1,
            rh,
            rw,
            &mut total_enc,
            &mut summary,
        );
    }
    if let Some(vp) = ref_video {
        let (frame_count, _, _) = pipeline::temporal_shape(frames, fps);
        let (vw, vh) = io_media::probe_image_size(&vp).expect("probe video");
        let (mut cw, mut ch) = pipeline::adapt_canvas(vw, vh);
        if vw * vh < cw * ch {
            cw = 32usize.max((vw as f64 / 32.0).round() as usize * 32);
            ch = 32usize.max((vh as f64 / 32.0).round() as usize * 32);
        }
        let tl = Instant::now();
        let (mut rgb, raw_n) =
            io_media::load_video_rgb_f32_fps(&vp, cw, ch, fps as f64, frame_count, false)
                .expect("load video");
        let n = pipeline::align_frame_count_down(raw_n.min(frame_count));
        rgb.truncate(n * cw * ch * 3);
        println!(
            "Loaded ref video ({} frames {}x{}) in {:.3}s",
            n,
            cw,
            ch,
            tl.elapsed().as_secs_f64()
        );
        run("refvideo", &rgb, n, ch, cw, &mut total_enc, &mut summary);
    }
    let line = format!(
        "TOTAL encode {:.3}s ({})",
        total_enc,
        if legacy { "legacy" } else { "new" }
    );
    println!("{}", line);
    summary.push_str(&line);
    summary.push('\n');
    fs::write(format!("{}/summary.txt", out_dir), summary).expect("write summary");
}

fn cmd_reset_gpu(args: &[String]) {
    let mut dev: Option<i32> = None;
    let mut label = String::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                let s = args.get(i + 1).expect("missing value for --device");
                let id: i32 = s.parse().expect("invalid integer for --device");
                dev = Some(id);
                label = format!("GPU {}", id);
                i += 2;
            }
            "--pci-bus" => {
                let s = args.get(i + 1).expect("missing value for --pci-bus");
                let bus = parse_pci_bus_hex(s).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    std::process::exit(1);
                });
                let id = cuda_mem::GpuContext::find_by_pci_bus(bus).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    std::process::exit(1);
                });
                dev = Some(id);
                label = format!("GPU {} (PCI {:02x}:00)", id, bus);
                i += 2;
            }
            other => {
                eprintln!("Unknown option '{}' for reset-gpu", other);
                std::process::exit(1);
            }
        }
    }
    let dev_id = dev.unwrap_or_else(|| {
        eprintln!("Usage: h3rust reset-gpu <--pci-bus <hex> | --device <id>>");
        std::process::exit(1);
    });
    let t0 = Instant::now();
    if let Err(e) = cuda_mem::GpuContext::reset_device(dev_id) {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
    println!(
        "Reset {} cleanly in {:.1} ms (tiny kernel + sync + cudaDeviceReset)",
        label,
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

#[cfg(feature = "hip")]
fn init_rocm_portable_env() {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            if env::var_os("ROCBLAS_TENSILE_LIBPATH").is_none() {
                for rel in ["rocblas\\library", "lib\\rocblas\\library"] {
                    let cand = dir.join(rel);
                    if cand.is_dir() {
                        unsafe {
                            env::set_var("ROCBLAS_TENSILE_LIBPATH", &cand);
                        }
                        break;
                    }
                }
            }
            if env::var_os("HIPBLASLT_TENSILE_LIBPATH").is_none() {
                for rel in ["hipblaslt\\library", "lib\\hipblaslt\\library"] {
                    let cand = dir.join(rel);
                    if cand.is_dir() {
                        unsafe {
                            env::set_var("HIPBLASLT_TENSILE_LIBPATH", &cand);
                        }
                        break;
                    }
                }
            }
        }
    }
}

fn main() {
    #[cfg(feature = "hip")]
    init_rocm_portable_env();
    cuda_mem::install_ctrl_handler();
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }
    match args[1].as_str() {
        "help" | "--help" | "-h" => print_usage(),
        "info" => cmd_info(),
        "reset-gpu" => cmd_reset_gpu(&args[2..]),
        "generate" => cmd_generate(&args[2..]),
        "worker" => cmd_worker(&args[2..]),
        "run-manifest" => {
            let path = args.get(2).expect("usage: h3rust run-manifest <project.json> [--device <id> | --pci-bus <hex>] [--cancel-file <path>] [--save-chain-frames]");
            let mut dev: Option<i32> = None;
            let mut save_chain_frames = false;
            let mut i = 3usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--device" => {
                        dev = args.get(i + 1).and_then(|s| s.parse().ok());
                        i += 2;
                    }
                    "--pci-bus" => {
                        let s = args.get(i + 1).expect("missing value for --pci-bus");
                        let bus = parse_pci_bus_hex(s).unwrap_or_else(|e| {
                            eprintln!("{}", e);
                            std::process::exit(1);
                        });
                        dev = Some(
                            cuda_mem::GpuContext::find_by_pci_bus(bus).unwrap_or_else(|e| {
                                eprintln!("{}", e);
                                std::process::exit(1);
                            }),
                        );
                        i += 2;
                    }
                    "--cancel-file" => {
                        let p = args.get(i + 1).expect("missing value for --cancel-file").clone();
                        cuda_mem::set_cancel_file(Some(p));
                        i += 2;
                    }
                    "--save-chain-frames" => {
                        save_chain_frames = true;
                        i += 1;
                    }
                    other => {
                        eprintln!("Unknown option '{}' for run-manifest", other);
                        std::process::exit(1);
                    }
                }
            }
            if let Err(e) = pipeline::run_manifest_with_opts(path, dev, save_chain_frames) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        "bench-load" => {
            let path = args.get(2).expect("usage: h3rust bench-load <safetensors_path>");
            let dev = args.get(3).and_then(|s| s.parse::<i32>().ok());
            cmd_bench_load(path, dev);
        }
        "bench-gemm" => cmd_bench_gemm(),
        "bench-encode" => cmd_bench_encode(&args[2..]),
        "bench-attn" => cmd_bench_attn(&args[2..]),
        "test-vae" => {
            cmd_test_vae(
                &args[2],
                &args[3],
                &args[4],
                args[5].parse().unwrap(),
                args[6].parse().unwrap(),
                args[7].parse().unwrap(),
                &args[8],
                args[9].parse().unwrap(),
                &args[10],
            );
        }
        "test-qwen" => {
            let img_arg = if args[5] == "none" { None } else { Some(args[5].as_str()) };
            cmd_test_qwen(
                &args[2],
                &args[3],
                &args[4],
                img_arg,
                args[6].parse().unwrap(),
                args[7].parse().unwrap(),
                &args[8],
            );
        }
        "test-dit" => {
            let lora = if args[3] == "none" { None } else { Some(args[3].as_str()) };
            cmd_test_dit(
                &args[2],
                lora,
                &args[4],
                args[5].parse().unwrap(),
                &args[6],
                args[7].parse().unwrap(),
                args[8].parse().unwrap(),
                args[9].parse().unwrap(),
                &args[10],
                args[11].parse().unwrap(),
                args[12].parse().unwrap(),
                &args[13],
            );
        }
        other => {
            eprintln!("Unknown command '{}'", other);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(slice: &[&str]) -> Vec<String> {
        slice.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parse_generate_args_video_only_defaults_false_and_combines_cleanly() {
        let default_parsed = parse_generate_args(&to_args(&[])).unwrap();
        assert!(!default_parsed.req.video_only);

        let vo_silence = parse_generate_args(&to_args(&[
            "--video-only",
            "--silence",
            "--no-preview",
        ]))
        .unwrap();
        assert!(vo_silence.req.video_only);
        assert!(vo_silence.req.silence);
        assert!(!vo_silence.req.export_preview);

        let vo_dialogue = parse_generate_args(&to_args(&[
            "--video-only",
            "--dialogue-wav",
            "voice.wav",
        ]))
        .unwrap();
        assert!(vo_dialogue.req.video_only);
        assert_eq!(vo_dialogue.req.dialogue_wav.as_deref(), Some("voice.wav"));

        let vo_lock = parse_generate_args(&to_args(&[
            "--video-only",
            "--lock-audio-wav",
            "lock.wav",
        ]))
        .unwrap();
        assert!(vo_lock.req.video_only);
        assert_eq!(vo_lock.req.lock_audio_wav.as_deref(), Some("lock.wav"));
    }

    #[test]
    fn parse_generate_args_qc_sheet_flags() {
        let def = parse_generate_args(&[]).unwrap();
        assert!(def.req.qc_sheet_path.is_none());
        assert_eq!(def.req.qc_grid, (4, 2));
        assert_eq!(def.req.qc_tile_width, 0);
        assert!(def.req.qc_labels);

        let args = to_args(&[
            "--qc-sheet",
            "auto",
            "--qc-grid",
            "3X2",
            "--qc-tile-width",
            "320",
            "--no-qc-labels",
        ]);
        let parsed = parse_generate_args(&args).unwrap();
        assert_eq!(parsed.req.qc_sheet_path.as_deref(), Some("auto"));
        assert_eq!(parsed.req.qc_grid, (3, 2));
        assert_eq!(parsed.req.qc_tile_width, 320);
        assert!(!parsed.req.qc_labels);

        let bad_grid = to_args(&["--qc-grid", "10x10"]);
        assert!(parse_generate_args(&bad_grid).is_err());
    }

    #[test]
    fn parse_generate_args_parses_ref_guard_and_ref_tuning_flags() {
        let args = to_args(&[
            "--prompt",
            "hello",
            "--strict-ref-guard",
            "--ref-cond-noise-aug",
            "0.92",
            "--ref-image-scale",
            "0.5",
            "--ref-rope-t-gap",
            "4.0",
        ]);
        let parsed = parse_generate_args(&args).unwrap();
        assert!(parsed.req.strict_ref_guard);
        assert_eq!(parsed.req.ref_cond_noise_aug, Some(0.92));
        assert!((parsed.req.ref_image_scale - 0.5).abs() < 1e-6);
        assert!((parsed.req.ref_rope_t_gap - 4.0).abs() < 1e-12);
    }
}
