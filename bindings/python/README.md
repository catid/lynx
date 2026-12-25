# PurrFEC Lynx Python Bindings (`purrfec-lynx` 2.0.1)

Self-contained Python bindings (`lynx`) for **Lynx** (`LYNX_2.0`, 40 C99 ABI exports and wire format v1) storage-native sub-packetized MSR/Clay and Maximally Recoverable LRC erasure coding.

## Install

```bash
pip install purrfec-lynx
```

From a repository checkout, you can also run `python3 setup.py build_ext --inplace` (or `python3 build_native.py`), `pytest -v`, and `python3 demo.py`. Alternatively, set `LYNX_LIB_PATH` or `LYNX_LIB_DIR` to point to a prebuilt shared library. Native worker pools run without the GIL (`1..256` workers including the caller; create a new parallel plan after `os.fork()`).

## Profiles & Geometry

Choose `Config.clay4`, `shared6`, `flat6`, `wide16`, `lrc_mr`, `lrc_mr2`, or `lrc_mr3`. Use `cfg.round_shard_bytes(requested)` and `plan.plane_info(node, plane)` to query geometry.

The seven production profiles use these byte grids `(minimum, multiple)`: Clay4 (`101`) and Wide16 (`230`) use `(1024, 1024)`, Shared6 (`105`) uses `(2048, 2048)`, Flat6 (`106`) uses `(4096, 512)`, and the three MR-LRCs (`300`, `311`, `312`) use `(64, 64)`. Pad to `b * ceil(max(requested, m) / b)` for minimum `m` and multiple `b`. Flat6 reports `gcd(L6, L4)` as its plane quantum. [Shard sizing](https://github.com/catid/lynx/blob/main/docs/math/01-distributed-storage-repair-io.md) explains padding and Flat6 plane sizes.

`StripeAuth` expects a V2 stripe digest. Recompute older roots from the ordered data shards. The [C integrity schemes](https://github.com/catid/lynx/blob/main/docs/math/05-vtc-integrity-and-references.md) include helper and target leaves for partial repairs. The high-level repair methods use trusted inputs.

## Quick Start

```python
import lynx

cfg = lynx.Config.lrc_mr(12, groups=2, globals=2, shard_bytes=64)
with lynx.Plan(cfg, workers=4) as plan, lynx.Workspace() as ws:
    data = [bytes([i]) * 64 for i in range(12)]
    shards = data + plan.encode(data, ws)
    req = lynx.RepairRequest([0], [0])
    with plan.prepare_repair(req, lynx.ExactReads()) as sched:
        sources = [shards[r.node][r.off:r.off + r.length] for r in sched.sources()]
        outputs = [bytearray(r.length) for r in sched.outputs()]
        sched.repair_into(sources, outputs, ws)
        assert outputs == [data[0]]
        assert sched.physical_bytes() == 384
```

`DeviceReads(4096)` requests sector rounding capped at shard alignment. `recipe()` returns the logical recipe hash, which survives `rebind_io`. For whole shards, `sched.repair_shards(shards, ws)` selects source extents directly. Use `encode_into`, `repair_into`, or `repair_flat_into` to reuse writable buffers. Keep all buffers contiguous and avoid modifying them during a call.

Use `recover_erasures(shards, erased)` for known losses. Pass `error_budget=0` to `locate` or `correct_errors` for erasures only, or `error_budget=lynx.MAX_RADIUS` for the full bounded-distance radius. Authenticated PMDS requires a trusted stripe digest.

See the [Lynx repository](https://github.com/catid/lynx) and [PurrFEC suite overview](https://purrfec.com) for full documentation and benchmarks.
