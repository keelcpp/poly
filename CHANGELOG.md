# Changelog

All notable changes to `keelcpp/poly` are documented in this file.

## [1.1.0] - 2026-11-30

### Changed
- **Overload unification (`keel/poly.h`, `src/poly.cpp`)**:
  - Replaced type-suffixed `from_roots_c64_into` with C++20 overload `from_roots_into(ArrayRef<c64> roots, MutArrayRef<c64> coeffs_out)`.
