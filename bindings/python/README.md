# Lynx for Python

Lose data shard 0 in a `(10, 3, 3)` stripe. Its three data neighbors and local XOR are enough to rebuild it. With 4 KiB shards you can fetch **16 KiB** and check the result against a saved digest.

Install the `purrfec-lynx` distribution and import `lynx`. The package requires Python 3.9 or newer.

```bash
python3 -m pip install purrfec-lynx
```

## How do I repair one shard?

This example uses memory as the storage service. It computes a target digest while the data is known to be good, empties node 0, and uses only the requested slices to restore it.

```python
import lynx

cfg = lynx.Config.lrc_mr3(10, globals=3, shard_bytes=4096)
wire = lynx.describe(cfg).wire
request = lynx.RepairRequest([0], [0], trust=lynx.Trust.REQUIRE_LEAVES)

with lynx.Plan.from_wire(wire, workers=4) as plan, lynx.Workspace() as ws:
    shards = [bytes([i + 1]) * 4096 for i in range(plan.k)]
    shards.extend(plan.encode(shards, ws))

    with plan.prepare_repair(request, lynx.DeviceReads(4096)) as job:
        target = job.outputs()[0]
        digest = plan.leaf_digest(shards[0], 42, 7, target, ws)
        auth = lynx.LeafAuth(42, 7, [lynx.Leaf(7, digest)])
        shards[0] = b""

        sources = [
            memoryview(shards[s.node])[s.off:s.off + s.length]
            for s in job.sources()
        ]
        outputs = [bytearray(r.length) for r in job.outputs()]
        job.repair_into(sources, outputs, ws, auth=auth)
        assert outputs[0] == bytes([1]) * 4096
        assert job.physical_bytes() == 16384
```

Store the 64 bytes of `wire` with the stripe. Keep the trusted digest, stripe ID (42) and generation (7) in reliable metadata.

The example uses one target leaf. To check helpers too, use `IntegrityScheme.HELPER_AND_TARGET_SHA256` and supply leaves in `job.exact()` order followed by `job.outputs()` order.

## Which buffers should I pass?

| What you have | Call |
| --- | --- |
| Data shards | `plan.encode(data, ws)` returns a list of parity buffers |
| Writable parity buffers | `plan.encode_into(data, parity, ws)` fills them |
| A full list indexed by node | `job.repair_shards(shards, ws, auth=auth)` selects the ranges and returns outputs |
| One buffer per source and output | `job.repair_into(sources, outputs, ws, auth=auth)` |
| Two packed buffers in schedule order | `job.repair_flat_into(src, dst, ws, auth=auth)` |
| Several stripes with the same schedule | `job.repair_batch(jobs)` takes `BatchJob` instances |

Use contiguous byte buffers and writable outputs. Keep the data stable until the call returns.

Reuse a `Workspace` to avoid repeated native allocations. Python containers and the convenience methods that return new buffers still allocate.

`ExactReads()` selects exact ranges. `DeviceReads(4096)` requests sector rounding where the shard alignment permits it. Both accept `resident=` ranges for cached bytes.

`job.rebind_io(policy)` returns another schedule with the same `recipe()`. Fetch its own `sources()` before use.

## What does `repair_batch` return?

Pass a sequence of `lynx.BatchJob` objects to `job.repair_batch(jobs)`. Each job supplies its own output buffers. The return value is a tuple of integer statuses in input order, with 0 for success. Two successful jobs return `(0, 0)`. An empty batch returns `()`.

- With `check=True` (the default), a failed job raises `lynx.LynxError`. Catch it as `exc` to read the first failure in `exc.code` and all job statuses in `exc.statuses`.
- With `check=False`, per-job failures stay in the returned tuple. For example, `(0, -18)` means the first job succeeded and the second failed integrity verification. Use only the outputs of successful jobs.

Both settings still raise on whole-batch validation errors. For example, two jobs sharing an output buffer raise `lynx.LynxError` for `LYNX_OVERLAP` before repairs run. In this case the zero-initialized status slots do not indicate successful jobs.

## How do I choose a plan?

Use `Config.clay4`, `shared6`, `flat6`, `wide16`, `wide16_diagonal`, `lrc_mr`, `lrc_mr2` or `lrc_mr3`. For a new stripe, `recommend_profile` can resolve `Config.auto`. Use `cfg.round_shard_bytes(requested)` before padding and `plan.plane_info(node, plane)` for actual extents.

The [integration guide](https://github.com/catid/lynx/blob/main/docs/USAGE.md) lists sizes and supported geometries. A plan defaults to one worker and supports up to 256 including the caller.

Close all schedules before their plan. After a fork, create a fresh plan in the child for parallel execution.

## What if I know only that something is wrong?

- With all shards available, call `plan.verify(shards, auth, ws)`. For a trusted stripe check, build `StripeAuth` from a previously recorded `plan.stripe_digest(data, stripe_id, generation, ws)`.
- For known erasures and writable whole shards, use `plan.recover_erasures(shards, erased, ws)`.
- For unknown errors, `plan.locate` reports suspects and `plan.correct_errors` writes corrections. In `EcMode.BOUNDED_DISTANCE`, `error_budget=0` allows only known losses and `lynx.MAX_RADIUS` requests the supported radius. `EcMode.AUTH_PMDS` requires a trusted stripe digest.

Ordinary repair trusts the supplied bytes by default. Use `REQUIRE_LEAVES` as above to require verification. By default a failed native operation raises `lynx.LynxError` with a numeric `code`.

<details>
<summary>How do I run the tests from a checkout?</summary>

From `bindings/python` with a C++20 compiler and pytest installed, run the native build, tests and demo.

```bash
python3 build_native.py
python3 -m pytest -q
python3 demo.py
```

`LYNX_SRC_DIR` selects a source tree. To load a compatible shared library, set `LYNX_LIB_PATH` to its file or `LYNX_LIB_DIR` to its directory before importing the package.

</details>

[How the codes work](https://github.com/catid/lynx/blob/main/codec_details.md) · [Source and examples](https://github.com/catid/lynx/tree/main/bindings/python) · [PurrFEC](https://purrfec.com)
