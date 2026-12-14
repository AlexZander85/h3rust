#![allow(dead_code)]

use crate::ffi;
use std::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    F8E4M3,
    I32,
    I64,
}

impl DType {
    pub fn from_safetensors(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "I8" => Ok(DType::I8),
            "U8" => Ok(DType::U8),
            "F8_E4M3" => Ok(DType::F8E4M3),
            "I32" => Ok(DType::I32),
            "I64" => Ok(DType::I64),
            _ => Err(format!("unsupported safetensors dtype '{}'", s)),
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::U8 | DType::F8E4M3 => 1,
            DType::I64 => 8,
        }
    }
}

pub struct GpuContext {
    pub raw: *mut ffi::H3Context,
    pub device_id: i32,
    pub device_name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub total_vram: u64,
}

impl GpuContext {
    /// Find CUDA device index matching a PCI bus ID (e.g. 0x02 for 8196, 0x04 for 8198).
    /// Uses ONLY `cudaGetDeviceProperties` so it NEVER initializes CUDA contexts on non-target GPUs!
    pub fn find_by_pci_bus(pci_bus_id: i32) -> Result<i32, String> {
        let mut dev_id: i32 = -1;
        let rc = unsafe { ffi::h3_find_device_by_pci_bus(pci_bus_id, &mut dev_id) };
        if rc == 0 && dev_id >= 0 {
            Ok(dev_id)
        } else {
            Err(format!("No CUDA device found at PCI bus 0x{:02x}", pci_bus_id))
        }
    }

    /// Run a tiny 1-thread compute op + synchronize + `cudaDeviceReset()` on ONLY `device_id`.
    /// Recovers Windows WDDM Blackwell GPUs stuck at 0 MiB / 100% / ~118 W after an abrupt kill.
    pub fn reset_device(device_id: i32) -> Result<(), String> {
        let rc = unsafe { ffi::h3_reset_device(device_id) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("h3_reset_device(GPU {}) failed with CUDA error {}", device_id, rc))
        }
    }

    /// Automatically selects the first RTX 5090 (SM 12.0, >= 120 SMs), or a user-specified device ID.
    pub fn create(preferred_device: Option<i32>) -> Self {
        let mut count: i32 = 0;
        ffi::cuda_check(
            unsafe { ffi::h3_get_device_count(&mut count) },
            "h3_get_device_count",
        );
        assert!(count > 0, "no CUDA devices detected");

        let mut chosen: Option<ffi::H3DeviceInfo> = None;
        if let Some(id) = preferred_device {
            let mut info = std::mem::MaybeUninit::<ffi::H3DeviceInfo>::uninit();
            ffi::cuda_check(
                unsafe { ffi::h3_get_device_info(id, info.as_mut_ptr()) },
                "h3_get_device_info",
            );
            chosen = Some(unsafe { info.assume_init() });
        } else if cfg!(feature = "hip") {
            // Prefer RDNA4 (GFX 12.x) with most free VRAM; fall back to any HIP GPU with most free VRAM.
            let mut best_free: u64 = 0;
            for id in 0..count {
                let mut info = std::mem::MaybeUninit::<ffi::H3DeviceInfo>::uninit();
                ffi::cuda_check(
                    unsafe { ffi::h3_get_device_info(id, info.as_mut_ptr()) },
                    "h3_get_device_info",
                );
                let info = unsafe { info.assume_init() };
                if info.major >= 12 && (chosen.is_none() || info.free_vram > best_free) {
                    best_free = info.free_vram;
                    chosen = Some(info);
                }
            }
            if chosen.is_none() {
                for id in 0..count {
                    let mut info = std::mem::MaybeUninit::<ffi::H3DeviceInfo>::uninit();
                    ffi::cuda_check(
                        unsafe { ffi::h3_get_device_info(id, info.as_mut_ptr()) },
                        "h3_get_device_info",
                    );
                    let info = unsafe { info.assume_init() };
                    if chosen.is_none() || info.free_vram > best_free {
                        best_free = info.free_vram;
                        chosen = Some(info);
                    }
                }
            }
        } else {
            // Prefer RTX 5090 (SM 12.0, >= 120 SMs) with most free VRAM; fall back to RTX 4090 (SM 8.9, >= 100 SMs)
            let mut best_free: u64 = 0;
            for id in 0..count {
                let mut info = std::mem::MaybeUninit::<ffi::H3DeviceInfo>::uninit();
                ffi::cuda_check(
                    unsafe { ffi::h3_get_device_info(id, info.as_mut_ptr()) },
                    "h3_get_device_info",
                );
                let info = unsafe { info.assume_init() };
                if info.major == 12 && info.minor == 0 && info.sm_count >= 120 {
                    if chosen.is_none() || info.free_vram > best_free {
                        best_free = info.free_vram;
                        chosen = Some(info);
                    }
                }
            }
            if chosen.is_none() {
                for id in 0..count {
                    let mut info = std::mem::MaybeUninit::<ffi::H3DeviceInfo>::uninit();
                    ffi::cuda_check(
                        unsafe { ffi::h3_get_device_info(id, info.as_mut_ptr()) },
                        "h3_get_device_info",
                    );
                    let info = unsafe { info.assume_init() };
                    if info.major == 8 && info.minor == 9 && info.sm_count >= 100 {
                        if chosen.is_none() || info.free_vram > best_free {
                            best_free = info.free_vram;
                            chosen = Some(info);
                        }
                    }
                }
            }
        }

        let info = chosen.expect("No compatible GPU found! Pass --device <id> or --pci-bus <hex> to override.");
        let mut raw: *mut ffi::H3Context = std::ptr::null_mut();
        ffi::cuda_check(
            unsafe { ffi::h3_ctx_create(info.device_id, &mut raw) },
            "h3_ctx_create",
        );

        Self {
            raw,
            device_id: info.device_id,
            device_name: info.name_str().to_string(),
            sm_major: info.major,
            sm_minor: info.minor,
            total_vram: info.total_vram,
        }
    }

    pub fn compute_stream(&self) -> *mut c_void {
        unsafe { ffi::h3_ctx_compute_stream(self.raw) }
    }

    pub fn transfer_stream(&self) -> *mut c_void {
        unsafe { ffi::h3_ctx_transfer_stream(self.raw) }
    }

    pub fn sync(&self) {
        ffi::cuda_check(unsafe { ffi::h3_ctx_sync(self.raw) }, "h3_ctx_sync");
    }

    pub fn sync_transfer(&self) {
        ffi::cuda_check(
            unsafe { ffi::h3_ctx_sync_transfer(self.raw) },
            "h3_ctx_sync_transfer",
        );
    }

    pub fn free_vram(&self) -> u64 {
        let mut info = std::mem::MaybeUninit::<ffi::H3DeviceInfo>::uninit();
        ffi::cuda_check(
            unsafe { ffi::h3_get_device_info(self.device_id, info.as_mut_ptr()) },
            "h3_get_device_info",
        );
        unsafe { info.assume_init() }.free_vram
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = ffi::h3_ctx_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct GpuBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for GpuBuf {}
unsafe impl Sync for GpuBuf {}

/// Clear thread-local sticky CUDA/HIP error after a recoverable `try_alloc` failure
/// so subsequent kernel launches calling `cudaGetLastError()` do not panic on a stale error.
fn clear_last_gpu_error() {
    #[cfg(not(feature = "hip"))]
    unsafe {
        unsafe extern "C" {
            fn cudaGetLastError() -> i32;
        }
        let _ = cudaGetLastError();
    }
    #[cfg(feature = "hip")]
    unsafe {
        unsafe extern "C" {
            fn hipGetLastError() -> i32;
        }
        let _ = hipGetLastError();
    }
}

impl GpuBuf {
    pub fn alloc(bytes: usize) -> Self {
        Self::try_alloc(bytes).expect("h3_cuda_malloc")
    }

    pub fn try_alloc(bytes: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            });
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { ffi::h3_cuda_malloc(&mut ptr, bytes) };
        if rc != 0 || ptr.is_null() {
            clear_last_gpu_error();
            return Err(format!(
                "h3_cuda_malloc({:.2} GiB) failed with CUDA error {}",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                rc
            ));
        }
        Ok(Self { ptr, bytes })
    }

    pub fn alloc_zeroed(bytes: usize, stream: *mut c_void) -> Self {
        let buf = Self::alloc(bytes);
        if bytes > 0 {
            ffi::cuda_check(
                unsafe { ffi::h3_cuda_memset_async(buf.ptr, 0, bytes, stream) },
                "h3_cuda_memset_async",
            );
        }
        buf
    }

    pub fn copy_from_host(&self, src: &[u8], stream: *mut c_void) {
        assert!(src.len() <= self.bytes);
        if src.is_empty() {
            return;
        }
        ffi::cuda_check(
            unsafe {
                ffi::h3_cuda_memcpy_h2d_async(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream,
                )
            },
            "h3_cuda_memcpy_h2d_async",
        );
    }

    pub fn copy_to_host(&self, dst: &mut [u8], stream: *mut c_void) {
        assert!(dst.len() <= self.bytes);
        if dst.is_empty() {
            return;
        }
        ffi::cuda_check(
            unsafe {
                ffi::h3_cuda_memcpy_d2h_async(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    dst.len(),
                    stream,
                )
            },
            "h3_cuda_memcpy_d2h_async",
        );
    }

    pub fn offset_ptr(&self, byte_offset: usize) -> *mut c_void {
        assert!(byte_offset <= self.bytes);
        unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void }
    }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::h3_cuda_free(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct PinnedBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
    is_pinned: bool,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> Self {
        Self::try_alloc(bytes).expect("h3_cuda_malloc_host")
    }

    pub fn try_alloc(bytes: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                bytes: 0,
                is_pinned: true,
            });
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { ffi::h3_cuda_malloc_host(&mut ptr, bytes) };
        if rc != 0 || ptr.is_null() {
            clear_last_gpu_error();
            return Err(format!(
                "h3_cuda_malloc_host({:.2} GiB) failed with CUDA error {}",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                rc
            ));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            bytes,
            is_pinned: true,
        })
    }

    fn try_alloc_pageable(bytes: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                bytes: 0,
                is_pinned: false,
            });
        }
        let layout = std::alloc::Layout::from_size_align(bytes, 256)
            .map_err(|e| format!("pageable host alloc layout failed: {}", e))?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(format!(
                "pageable host alloc({:.2} GiB) failed",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        Ok(Self {
            ptr,
            bytes,
            is_pinned: false,
        })
    }

    /// Allocate host buffer for parked snapshots / one-shot Qwen offload:
    /// On Windows ROCm/HIP (WDDM), total `hipHostMalloc` pinned memory across the process
    /// faults `hipMemcpyAsync` with error 719 past ~23 GiB. On Windows CUDA (16 GiB GPUs with
    /// heavy DiT layer offload), `cudaMallocHost` can hit the WDDM pinned-memory cap when parking
    /// an extra snapshot — falling back to 256B-aligned pageable host memory preserves the warm
    /// LoRA-merged snapshot across waves without dropping the cached DiT.
    pub fn try_alloc_cold(bytes: usize) -> Result<Self, String> {
        #[cfg(all(feature = "hip", windows))]
        {
            Self::try_alloc_pageable(bytes)
        }
        #[cfg(not(all(feature = "hip", windows)))]
        {
            Self::try_alloc(bytes).or_else(|_| Self::try_alloc_pageable(bytes))
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if self.is_pinned {
                unsafe {
                    let _ = ffi::h3_cuda_free_host(self.ptr as *mut c_void);
                }
            } else if let Ok(layout) = std::alloc::Layout::from_size_align(self.bytes, 256) {
                unsafe {
                    std::alloc::dealloc(self.ptr, layout);
                }
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct CudaEvent {
    pub raw: *mut c_void,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new() -> Self {
        let mut raw: *mut c_void = std::ptr::null_mut();
        ffi::cuda_check(unsafe { ffi::h3_event_create(&mut raw) }, "h3_event_create");
        Self { raw }
    }

    pub fn record(&self, stream: *mut c_void) {
        ffi::cuda_check(
            unsafe { ffi::h3_event_record(self.raw, stream) },
            "h3_event_record",
        );
    }

    pub fn sync(&self) {
        ffi::cuda_check(unsafe { ffi::h3_event_sync(self.raw) }, "h3_event_sync");
    }

    pub fn stream_wait(&self, stream: *mut c_void) {
        ffi::cuda_check(
            unsafe { ffi::h3_stream_wait_event(stream, self.raw) },
            "h3_stream_wait_event",
        );
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = ffi::h3_event_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

// ============================================================================
// Graceful Cancellation (Windows Ctrl+C / CTRL_BREAK handler + --cancel-file)
// Lets h3rust finish the active GPU layer (1-2s), sync streams, and call
// cudaDeviceReset() via Drop instead of leaving Windows WDDM stuck at 100%!
// ============================================================================

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

static CANCEL_REQUESTED: AtomicBool = AtomicBool::new(false);
static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
static CANCEL_FILE: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

pub fn set_cancel_file(path: Option<String>) {
    let cell = CANCEL_FILE.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = cell.lock() {
        *g = path.map(PathBuf::from);
    }
}

pub fn reset_cancel_state(path: Option<String>) {
    CANCEL_REQUESTED.store(false, Ordering::SeqCst);
    set_cancel_file(path);
}

pub fn request_cancel() {
    CANCEL_REQUESTED.store(true, Ordering::SeqCst);
}

pub fn is_cancelled() -> bool {
    if CANCEL_REQUESTED.load(Ordering::Relaxed) {
        return true;
    }
    if let Some(cell) = CANCEL_FILE.get() {
        if let Ok(g) = cell.try_lock() {
            if let Some(ref p) = *g {
                if p.exists() {
                    CANCEL_REQUESTED.store(true, Ordering::SeqCst);
                    return true;
                }
            }
        }
    }
    false
}

pub fn check_cancelled(stage: &str) -> Result<(), String> {
    if is_cancelled() {
        Err(format!("Cancelled cleanly at {} (GPU synced & reset)", stage))
    } else {
        Ok(())
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn SetConsoleCtrlHandler(
        handler: Option<unsafe extern "system" fn(u32) -> i32>,
        add: i32,
    ) -> i32;
}

#[cfg(windows)]
unsafe extern "system" fn h3_console_ctrl_handler(ctrl_type: u32) -> i32 {
    // 0 = CTRL_C_EVENT, 1 = CTRL_BREAK_EVENT, 2 = CTRL_CLOSE_EVENT
    if ctrl_type <= 2 {
        let prev = SIGNAL_COUNT.fetch_add(1, Ordering::SeqCst);
        CANCEL_REQUESTED.store(true, Ordering::SeqCst);
        if prev == 0 {
            let msg = b"\n[h3rust] Interrupt received; finishing current GPU layer & resetting device cleanly (press Ctrl+C again to force exit)...\n";
            let _ = std::io::Write::write_all(&mut std::io::stderr(), msg);
            return 1; // TRUE: handled gracefully so Drop + cudaDeviceReset() run!
        }
        // Second Ctrl+C: let OS terminate immediately
        return 0;
    }
    0
}

pub fn install_ctrl_handler() {
    #[cfg(windows)]
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(h3_console_ctrl_handler), 1);
    }
}
