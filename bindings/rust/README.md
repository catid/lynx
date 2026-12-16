# Lynx Rust Bindings

Zero-CMake `cc`-built low-level FFI (`lynx-sys`) and safe, idiomatic Rust API (`lynx`) wrapping Lynx's frozen `47`-export C11 ABI (`LYNX_1.0`).

## Quick Start

```bash
# Inside <lynx-repo>/bindings/rust (or set LYNX_SRC_DIR=/path/to/lynx)
cargo test
cargo clippy --all-targets -- -D warnings
cargo run --example demo
```
