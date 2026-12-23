# Lynx Go bindings

The cgo package uses the 40-export `LYNX_2.0` ABI and wire format v1. Build with Go 1.21 or newer, a C++20 compiler and pthreads. Go 1.24 and newer support keeping synchronous cgo descriptor tables on the stack.

```bash
./build_native.sh
go vet ./...
go test -v -race ./...
GOEXPERIMENT=cgocheck2 go test -count=1 ./...
go run ./cmd/demo
```

Set `LYNX_SRC_DIR` to select the source tree. To use an existing build, supply `-tags lynx_custom_cgo`, `CGO_CFLAGS` and `CGO_LDFLAGS`.

Choose `Clay4Config`, `Shared6Config`, `Flat6Config`, `Wide16Config`, `LrcMRConfig`, `LrcMR2Config`, or `LrcMR3Config`. Use `cfg.RoundShardBytes(requested)` and `plan.PlaneInfo(node, plane)` to query geometry.

The seven production profiles use these byte grids `(minimum, multiple)`. Clay4 (101) and Wide16 (230) use `(1024, 1024)`, Shared6 (105) uses `(2048, 2048)`, Flat6 (106) uses `(4096, 512)`, and the three MR-LRCs (300, 311, 312) use `(64, 64)`. Pad to $`b\lceil\max(S_{\mathrm{req}},m)/b\rceil`$ for minimum $`m`$ and multiple $`b`$. Flat6 reports $`\gcd(L_6,L_4)`$ as its plane quantum. [Shard sizing](../../docs/math/01-distributed-storage-repair-io.md) explains padding and Flat6 plane sizes.

`StripeAuth` expects a V2 stripe digest. Recompute older roots from the ordered data shards. The [C integrity schemes](../../docs/math/05-vtc-integrity-and-references.md) include helper and target leaves for partial repairs. The high-level repair methods use trusted inputs.

```go
plan, err := lynx.NewPlan(lynx.Shared6Config(10, 1<<20), lynx.ISAAuto, lynx.ExecOptions{Workers: 4})
if err != nil { return err }
defer plan.Close()
ws := lynx.NewWorkspace()
defer ws.Close()
req := lynx.RepairRequest{Unavailable: []uint32{0}, Wanted: []uint32{0}}
sched, err := plan.PrepareRepair(req, lynx.ExactReads())
if err != nil { return err }
defer sched.Close()
var sources [][]byte
for _, r := range sched.Sources() {
    sources = append(sources, shards[r.Node][r.Off:r.Off+r.Len])
}
outputs := [][]byte{make([]byte, plan.ShardBytes())}
return sched.RepairInto(sources, outputs, ws)
```

Plans default to serial execution. A pool of up to 256 workers includes the calling thread. Reuse a workspace for successive operations. Closing it is final and reuse returns `ErrClosed`.

`DeviceReads(4096)` requests sector rounding capped at shard alignment. `Recipe()` returns the logical recipe hash, which survives `RebindIO`. `MaskFromNodesChecked` and plan operations reject out-of-range nodes. Use `RecoverErasures` for known losses. In `Locate` and `CorrectErrors`, use budget `0` for erasures only or `MaxRadius` for the full bounded-distance radius. Authenticated PMDS needs a trusted stripe digest.
