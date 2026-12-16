# Lynx Python Bindings

Zero-runtime-dependency Python (`ctypes`) bindings wrapping Lynx's frozen `47`-export C11 ABI (`LYNX_1.0`).

## Quick Start

```bash
# Build native shared library lynx/_liblynx.so without CMake (auto-detects ../../ or set LYNX_SRC_DIR)
python3 build_native.py

# Run unit tests + runnable 4-winner demo
python3 -B -W error -m unittest discover -s tests -v
python3 -B -W error demo.py
```

Alternatively, point `LYNX_LIB_DIR` or `LYNX_LIB_PATH` at an existing CMake-built `liblynx.so`.
