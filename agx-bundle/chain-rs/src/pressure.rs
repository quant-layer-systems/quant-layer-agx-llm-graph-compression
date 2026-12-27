//! macOS Native OS Memory-Pressure Watcher & Uncached File Eviction (pure std Rust, 0 crates).
//!
//! Ported from Magnitude (`seismic/discovery/src/pressure.rs` & `seismic/io/src/disk/platform.rs`):
//!   - Registers `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` (WARN | CRITICAL) via `libSystem` FFI so
//!     `agx-chain` detects OS RAM pressure between stages and forces immediate zero-residue recycle!
//!   - Evicts unloaded `.safetensors` shards from the macOS file cache (`F_NOCACHE`) so streaming
//!     multi-GB bundles never bloat OS page cache or trigger swap growth.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[cfg(target_os = "macos")]
mod macos {
    use super::*;
    use std::ffi::c_void;
    use std::os::unix::io::AsRawFd;

    #[repr(C)]
    struct DispatchSourceType {
        _priv: [u8; 0],
    }

    extern "C" {
        static _dispatch_source_type_memorypressure: DispatchSourceType;
        fn dispatch_queue_create(label: *const i8, attr: *const c_void) -> *mut c_void;
        fn dispatch_source_create(
            kind: *const DispatchSourceType,
            handle: usize,
            mask: usize,
            queue: *mut c_void,
        ) -> *mut c_void;
        fn dispatch_set_context(obj: *mut c_void, ctx: *mut c_void);
        fn dispatch_source_set_event_handler_f(src: *mut c_void, f: extern "C" fn(*mut c_void));
        fn dispatch_source_set_cancel_handler_f(src: *mut c_void, f: extern "C" fn(*mut c_void));
        fn dispatch_resume(obj: *mut c_void);
        fn dispatch_source_cancel(src: *mut c_void);
        fn dispatch_release(obj: *mut c_void);
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }

    /// `DISPATCH_MEMORYPRESSURE_WARN (0x2) | DISPATCH_MEMORYPRESSURE_CRITICAL (0x4)`.
    const PRESSURE_WARN_CRIT: usize = 0x2 | 0x4;
    /// macOS `F_NOCACHE` (`fcntl.h`).
    const F_NOCACHE: i32 = 48;

    extern "C" fn on_pressure(ctx: *mut c_void) {
        let flag = unsafe { &*(ctx as *const AtomicBool) };
        flag.store(true, Ordering::Release);
    }

    extern "C" fn on_cancel(ctx: *mut c_void) {
        drop(unsafe { Arc::from_raw(ctx as *const AtomicBool) });
    }

    pub struct PressureGuard {
        flag: Arc<AtomicBool>,
        source: *mut c_void,
    }

    impl PressureGuard {
        pub fn start() -> Self {
            let flag = Arc::new(AtomicBool::new(false));
            let source = unsafe {
                let label = b"agx.chain.mempressure\0".as_ptr() as *const i8;
                let queue = dispatch_queue_create(label, std::ptr::null());
                let src = dispatch_source_create(
                    &_dispatch_source_type_memorypressure,
                    0,
                    PRESSURE_WARN_CRIT,
                    queue,
                );
                dispatch_release(queue);
                dispatch_set_context(src, Arc::into_raw(flag.clone()) as *mut c_void);
                dispatch_source_set_event_handler_f(src, on_pressure);
                dispatch_source_set_cancel_handler_f(src, on_cancel);
                dispatch_resume(src);
                src
            };
            Self { flag, source }
        }

        pub fn take_triggered(&self) -> bool {
            self.flag.swap(false, Ordering::AcqRel)
        }
    }

    impl Drop for PressureGuard {
        fn drop(&mut self) {
            unsafe {
                dispatch_source_cancel(self.source);
                dispatch_release(self.source);
            }
        }
    }

    pub fn evict_bundle_cache(bundle_dir: &Path) -> usize {
        let mut count = 0;
        if let Ok(entries) = fs::read_dir(bundle_dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    if let Ok(file) = fs::File::open(&p) {
                        unsafe {
                            let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1i32);
                        }
                        count += 1;
                    }
                }
            }
        }
        count
    }
}

#[cfg(not(target_os = "macos"))]
mod macos {
    use super::*;
    pub struct PressureGuard;
    impl PressureGuard {
        pub fn start() -> Self {
            Self
        }
        pub fn take_triggered(&self) -> bool {
            false
        }
    }
    pub fn evict_bundle_cache(_bundle_dir: &Path) -> usize {
        0
    }
}

pub use macos::{evict_bundle_cache, PressureGuard};
