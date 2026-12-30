# Lynx C bindings for Rust

`purrfec-lynx-sys` exposes the 40 functions of the [Lynx C11 API](https://github.com/catid/lynx/blob/main/include/lynx/lynx.h) as raw Rust FFI. For owned plans, borrowed schedules and checked buffer lengths, use [`purrfec-lynx`](https://crates.io/crates/purrfec-lynx).

## Can I inspect a stripe without creating a plan?

Yes. Ask `lynx_describe` about a `10+6` stripe with 64 KiB shards. Check the return code before reading any output.

```rust
use purrfec_lynx_sys as sys;
use std::mem::MaybeUninit;

fn main() {
    let cfg = sys::lynx_config_t {
        profile: sys::LYNX_PROFILE_SHARED16_R6,
        k: 10,
        r: 6,
        shard_bytes: 65536,
        ..Default::default()
    };
    let mut info = MaybeUninit::<sys::lynx_info_t>::uninit();
    // Both pointers remain valid and disjoint for this synchronous call.
    let rc = unsafe { sys::lynx_describe(&cfg, sys::LYNX_ISA_AUTO, info.as_mut_ptr()) };
    assert_eq!(rc, sys::LYNX_SUCCESS);
    // Success initializes the result.
    let info = unsafe { info.assume_init() };
    assert_eq!((info.n, info.alpha, info.subpacket_bytes), (16, 16, 4096));
}
```

## Who owns the memory?

Save `info.wire` with the stripe. `lynx_plan_from_wire` creates a plan and `lynx_plan_destroy` releases it. Destroy schedules before the plan they use.

With placement initialization you own the aligned storage. Keep it alive through destruction and free it yourself.

Call `lynx_requirements` for each operation. Supply an exclusive, aligned workspace for the duration of the call and keep buffer descriptors and payloads valid. The [integration guide](https://github.com/catid/lynx/blob/main/docs/USAGE.md) describes aliasing, scheduling and integrity checks.

## How is the library built?

The [build script](https://github.com/catid/lynx/blob/main/bindings/rust/lynx-sys/build.rs) uses `cc` and a C++20 compiler without CMake. The published crate includes native sources in `_csrc`. A repository build can find the surrounding checkout or use `LYNX_SRC_DIR`.

Use Rust 1.77 or newer. Run `cargo test -p purrfec-lynx-sys` in the Rust workspace to check the low-level crate.
