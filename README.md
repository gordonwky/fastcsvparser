# Fast CSV Parser

A high-performance CSV parser implemented in C++ with SIMD acceleration (AVX2 and NEON). Designed to efficiently parse large CSV files by leveraging vectorized instructions to speed up delimiter detection and improve throughput.

---

## Features

- **SIMD-accelerated parsing**: Uses AVX2 or NEON SIMD intrinsics for fast delimiter detection.
- Supports **quoted fields**, including escaped quotes (`""`) and embedded newlines.
- Robust handling of **delimiter characters** (commas, newlines, quotes).
- Detects and throws errors on **inconsistent column counts**.
- Returns parsed fields as lightweight `std::string_view` without copying data.
- Easily extensible and adaptable to different SIMD instruction sets.

---

## Requirements

- C++17 or later compiler (GCC, Clang, MSVC)
- CPU with AVX2 or NEON support (NEON for ARM platforms)
- CMake (optional, for building)

---
