# Lynx Go (`cgo`) Bindings

Zero-external-dependency Go (`cgo`) bindings wrapping Lynx's frozen `47`-export C11 ABI (`LYNX_1.0`).

## Quick Start

```bash
# Build native static liblynx.a without CMake (auto-detects ../../ or set LYNX_SRC_DIR)
./build_native.sh

# Test (including race detector and Go cgocheck2) + runnable demo
go vet ./...
go test -v -race ./...
GOEXPERIMENT=cgocheck2 go test -count=1 ./...
go run ./cmd/demo
```

To link against an existing CMake build (`liblynx.so` or `liblynx.a`), pass `-tags lynx_custom_cgo` with `CGO_CFLAGS`/`CGO_LDFLAGS`.
