# Lynx Python bindings

CPython bindings use the 40-export `LYNX_2.0` ABI and wire format v1.

```bash
python3 build_native.py
pytest -v
python3 demo.py
```

Alternatively, set `LYNX_LIB_PATH` or `LYNX_LIB_DIR` to use a prebuilt shared library. The first parallel plan compiles a private pthread adapter with `cc` in a temporary directory if `build_native.py` has not built it. Serial plans need only the shared library. The native callback runs without the GIL. Workers include the caller and range from 1 (default) to 256. Create a new parallel plan after a fork.

Choose `Config.clay4`, `shared6`, `flat6`, `wide16`, `lrc_mr`, or `lrc_cauchy`. Use `cfg.round_shard_bytes(requested)` and `plan.plane_info(node, plane)` to query geometry.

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

`DeviceReads(4096)` requests sector rounding capped at shard alignment. `recipe()` returns the logical recipe hash, which survives `rebind_io`. For whole shards, `sched.repair_shards(shards, ws)` selects source extents directly. Use `encode_into`, `repair_into` or `repair_flat_into` to reuse writable buffers. Keep all buffers contiguous and avoid modifying them during a call.

Use `recover_erasures(shards, erased)` for known losses. Pass `error_budget=0` to `locate` or `correct_errors` for erasures only, or `error_budget=lynx.MAX_RADIUS` for the full bounded-distance radius. Authenticated PMDS needs a trusted stripe digest.
