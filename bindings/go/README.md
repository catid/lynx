# Lynx for Go

One drive fails in a `10+6` stripe. With 64 KiB shards, Shared16 asks for **224 KiB** spread over thirteen helpers. The Go package describes those reads and rebuilds the missing 64 KiB from the slices you supply.

## How do I build it?

Use Go 1.21 or newer with cgo enabled, a C++20 compiler and pthreads. The native build script also uses Bash, Python 3 and `ar`. From `bindings/go` run the native builder and the [demo](cmd/demo/main.go).

```bash
./build_native.sh
go run ./cmd/demo
```

The [build script](build_native.sh) rebuilds `native/` with the static library and header. Set `LYNX_SRC_DIR` to select a checkout. For a custom build use `-tags lynx_custom_cgo` and supply include and link options through `CGO_CFLAGS` and `CGO_LDFLAGS`.

## How do I restore a shard?

Save this as `rebuild.go` under `bindings/go` and run `go run rebuild.go`. Here the slices come from memory. In a storage service, read the same node, offset and length for each source.

```go
package main

import (
    "bytes"
    "fmt"
    "log"

    "github.com/catid/lynx/bindings/go/lynx"
)

func run() error {
    cfg := lynx.Shared6Config(10, 65536)
    info, err := lynx.Describe(cfg, lynx.ISAAuto)
    if err != nil {
        return err
    }
    plan, err := lynx.NewPlanFromWire(info.Wire, lynx.ISAAuto, lynx.ExecOptions{Workers: 4})
    if err != nil {
        return err
    }
    defer plan.Close()
    ws := lynx.NewWorkspace()
    defer ws.Close()

    shards := make([][]byte, plan.TotalShards())
    for i := range shards {
        shards[i] = bytes.Repeat([]byte{byte(i + 1)}, plan.ShardBytes())
    }
    k := plan.DataShards()
    if err := plan.Encode(shards[:k], shards[k:], ws); err != nil {
        return err
    }
    original := shards[0]
    shards[0] = nil

    req := lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}
    job, err := plan.PrepareRepair(req, lynx.DeviceReads(4096))
    if err != nil {
        return err
    }
    defer job.Close()

    var sources [][]byte
    for _, s := range job.Sources() {
        sources = append(sources, shards[s.Node][s.Off:s.Off+s.Len])
    }
    outputs := [][]byte{make([]byte, plan.ShardBytes())}
    if err := job.RepairInto(sources, outputs, ws); err != nil {
        return err
    }
    if !bytes.Equal(outputs[0], original) {
        return fmt.Errorf("repaired bytes differ")
    }
    fmt.Println(job.PhysicalBytes(), "bytes read")
    return nil
}

func main() {
    if err := run(); err != nil {
        log.Fatal(err)
    }
}
```

Expect `229376 bytes read`. Save `info.Wire` with the stripe so you can reopen it even if the host CPU or workload changes.

## Which objects can I keep?

- A plan defaults to serial execution. `ExecOptions.Workers` supports 1–256 workers including the caller. Close all schedules before closing the plan.
- Reuse a workspace between calls. Give overlapping operations separate workspaces and writable buffers. After `Close` the workspace returns `ErrClosed` on reuse.
- `ExactReads()` requests exact ranges. `DeviceReads(4096)` rounds where shard alignment permits. After `RebindIO`, use the new schedule's source list even though `Recipe()` stays the same.
- `RepairShards` takes a full node-indexed list and `RepairInto` takes the source list in order. For several losses use the sizes and order in `Outputs()`. `RepairBatch` returns per-job errors and the batch result.

For new stripes, start with `Clay4Config`, `Shared6Config`, `Flat6Config`, `Wide16Config`, `Wide16DiagonalConfig`, `LrcMRConfig`, `LrcMR2Config` or `LrcMR3Config`. Use `cfg.RoundShardBytes(requested)` to size buffers and `plan.PlaneInfo(node, plane)` to locate a plane. See [supported geometries](../../docs/USAGE.md#which-geometries-fit).

## How do I check the bytes?

The example trusts its sources. To require verification, set `RepairRequest.Trust` to `lynx.RequireLeaves` and supply `*lynx.LeafAuth` to `RepairIntoAuth`, `RepairShardsAuth` or `RepairFlatAuth`.

Compute digests from known-good ranges with `plan.LeafDigest`. Use `LeafSha256` for outputs, or `HelperAndTargetSha256` for `Exact()` ranges followed by `Outputs()`.

For whole-shard erasures use `plan.RecoverErasures`. `Locate` reports unknown errors and `CorrectErrors` applies corrections.

In `EcBoundedDistance` a zero error budget means erasures only and `MaxRadius` requests the supported radius. `EcAuthPMDS` requires a trusted `StripeAuth`. See [integrity and recovery](../../docs/USAGE.md#how-do-i-check-the-bytes).

<details>
<summary>How do I run the binding tests?</summary>

```bash
go vet ./...
go test -race ./...
GOEXPERIMENT=cgocheck2 go test -count=1 ./...
```

The [cgo annotations](lynx/noescape.go) for Go 1.24 and newer let the compiler keep eligible synchronous call data on the stack.

</details>

[How the codes work](../../codec_details.md) · [SIMD and workers](../../simd_details.md) · [Go API](lynx/lynx.go)
