# Lynx Rust bindings

`purrfec-lynx-sys` builds the 40-export `LYNX_2.0` C API from source with `cc`. The safe `purrfec-lynx` crate owns plans and schedules. Stored wire descriptors remain v1.

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run --example demo
```

Choose `Config::clay4`, `shared6`, `flat6`, `wide16`, `lrc_mr`, `lrc_mr2`, or `lrc_mr3`. Use `cfg.round_shard_bytes(requested)?` to find a bindable size and `plan.plane_info(node, plane)?` to locate a plane.

The seven production profiles use these byte grids `(minimum, multiple)`. Clay4 (101) and Wide16 (230) use `(1024, 1024)`, Shared6 (105) uses `(2048, 2048)`, Flat6 (106) uses `(4096, 512)`, and the three MR-LRCs (300, 311, 312) use `(64, 64)`. Pad to `b * ceil(max(requested, m) / b)` for minimum `m` and multiple `b`. Flat6 reports `gcd(L6, L4)` as its plane quantum. [Shard sizing](https://github.com/catid/lynx/blob/main/docs/math/01-distributed-storage-repair-io.md) explains padding and Flat6 plane sizes.

`StripeAuth` expects a V2 stripe digest. Recompute older roots from the ordered data shards. The [C integrity schemes](https://github.com/catid/lynx/blob/main/docs/math/05-vtc-integrity-and-references.md) include helper and target leaves for partial repairs. The high-level repair methods use trusted inputs.

```rust
let cfg = Config::shared6(10, 1 << 20);
let plan = Plan::new(&cfg, Isa::Auto)?.with_workers(4)?;
let mut workspace = Workspace::new();
let req = RepairRequest::new(&[0], &[0])?;
let schedule = plan.prepare_repair(&req, ReadPolicy::Exact)?;
let sources = schedule.sources().iter().map(|s| {
    &shards[s.node as usize][s.off as usize..(s.off + s.len) as usize]
}).collect::<Vec<_>>();
let mut outputs = vec![vec![0u8; plan.shard_bytes()]];
schedule.repair_into(&sources, &mut outputs, &mut workspace)?;
```

A schedule borrows its plan. Reuse both and provide an exclusive workspace per concurrent call. Plans default to one worker. A pool of up to 256 workers includes the calling thread. `ReadPolicy::Device(4096)` requests device rounding capped at shard alignment. `schedule.recipe()` returns the logical recipe hash, which survives `rebind_io`.

Use `NodeMask::try_from_nodes` for checked node IDs and `recover_erasures` for known losses. The explicit budget in `locate` and `correct_errors` permits zero unknown errors at `0` and the full bounded-distance radius at `MAX_RADIUS`. Authenticated PMDS needs a trusted stripe digest.
