# Lynx for Rust

In a `10+6` stripe with 64 KiB shards, Shared16 can restore a failed drive from **56 sectors**. A conventional ten-shard read takes 160. The `purrfec-lynx` crate gives you the byte ranges so you can decide how and when to fetch them.

Use Rust 1.77 or newer and a C++20 compiler. The [FFI crate](https://crates.io/crates/purrfec-lynx-sys) builds the native sources with `cc`. Add the safe wrapper to a Cargo project with `cargo add purrfec-lynx`.

## How do I use a repair schedule?

This program encodes sixteen shards, saves the wire descriptor, then reopens the stripe. Borrowed slices stand in for reads from your storage service.

```rust
use purrfec_lynx::{Config, Isa, Plan, ReadPolicy, RepairRequest, Workspace};

fn main() -> purrfec_lynx::Result<()> {
    let mut ws = Workspace::new();
    let mut shards = vec![vec![0u8; 65536]; 16];
    let wire = {
        let writer = Plan::new(&Config::shared6(10, 65536), Isa::Auto)?;
        let (data, parity) = shards.split_at_mut(10);
        for (i, shard) in data.iter_mut().enumerate() {
            shard.fill((i + 1) as u8);
        }
        writer.encode(data, parity, &mut ws)?;
        writer.info()?.wire
    };

    let original = std::mem::take(&mut shards[0]);
    let plan = Plan::from_wire(&wire, Isa::Auto)?.with_workers(4)?;
    let req = RepairRequest::new(&[0], &[0])?;
    let job = plan.prepare_repair(&req, ReadPolicy::Device(4096))?;
    let sources: Vec<_> = job.sources().iter().map(|s| {
        let start = s.off as usize;
        &shards[s.node as usize][start..start + s.len as usize]
    }).collect();
    let mut outputs = vec![vec![0u8; plan.shard_bytes()]];
    job.repair_into(&sources, &mut outputs, &mut ws)?;
    assert_eq!(outputs[0], original);
    assert_eq!(job.physical_bytes(), 56 * 4096);
    Ok(())
}
```

`RepairRequest::new` takes the unavailable nodes first and the wanted subset second. For several outputs, allocate buffers of the lengths in `job.outputs()` in that order. If whole shards are already available, `job.repair_shards(&shards, &mut outputs, &mut ws)` selects the required ranges.

## What can I reuse?

| Value | Lifetime and ownership |
| --- | --- |
| `WireDescriptor` | Persist its 64 bytes (`wire.0`) with the stripe. Reopen with `Plan::from_wire`. |
| `Plan` | Owns the native plan and optional worker pool. One worker is the default. `with_workers` takes 1–256 including the caller. |
| `Schedule<'_>` | Borrows its plan. `rebind_io` builds another schedule with the same `recipe()` and its own source list. |
| `Workspace` | Reuse across sequential calls. Give concurrent calls separate mutable workspaces and outputs. |

For new stripes, choose `Config::clay4`, `shared6`, `flat6`, `wide16`, `wide16_diagonal`, `lrc_mr`, `lrc_mr2` or `lrc_mr3`. See [geometries and layouts](https://github.com/catid/lynx/blob/main/docs/USAGE.md).

Use `cfg.round_shard_bytes(requested)?` to find a legal size and `plan.plane_info(node, plane)?` to inspect a plane.

## How do I check the result in production?

The example compares against the original bytes for testing. The ordinary schedule trusts its inputs.

To require verification, declare `req` with `let mut`, set `req.trust = purrfec_lynx::REQUIRE_LEAVES` before preparation and call `repair_into_authenticated` or `repair_shards_authenticated` with `Some(LeafAuth::targets(...))`.

Use `plan.leaf_digest` while the data is trusted. For `LeafAuth::helpers_and_targets`, order leaves by `job.exact()` followed by `job.outputs()`. Device rounding can make a fetched buffer larger than the exact range covered by a leaf.

For whole shards, `NodeMask::try_from_nodes` builds a checked mask for `recover_erasures`. To locate or correct unknown errors use `locate` or `correct_errors`.

In `EcMode::BoundedDistance` a zero budget allows known erasures only and `MAX_RADIUS` requests the supported radius. `EcMode::AuthPmds` needs a trusted `StripeAuth`.

<details>
<summary>How do I test the checkout?</summary>

From `bindings/rust` run the workspace tests, lint checks and [demo](https://github.com/catid/lynx/blob/main/bindings/rust/examples/demo.rs).

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run --example demo
```

</details>

[Scalar guide](https://github.com/catid/lynx/blob/main/codec_details.md) · [SIMD and threading](https://github.com/catid/lynx/blob/main/simd_details.md) · [Rust API](https://docs.rs/purrfec-lynx)
