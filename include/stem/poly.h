#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::poly {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::c64;
using keel::Error;
using keel::f64;
using keel::i32;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::usize;

// ============================================================================
// Horner Evaluation & Matrix Polynomials
// (Descending-power convention: c[0] * x^n + c[1] * x^(n-1) + ... + c[n])
// ============================================================================

[[nodiscard]] f64 polyval(ArrayRef<f64> coeffs, f64 x) noexcept;
[[nodiscard]] c64 polyval(ArrayRef<c64> coeffs, c64 z) noexcept;
[[nodiscard]] Error polyval_batch(ArrayRef<f64> coeffs, ArrayRef<f64> xs, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error polyval_batch(ArrayRef<c64> coeffs, ArrayRef<c64> zs, MutArrayRef<c64> out) noexcept;

template <typename T>
struct HornerDerivResult {
    T p{};
    T dp{};
};

/// Evaluate p(x) and p'(x) simultaneously via Horner's method.
[[nodiscard]] HornerDerivResult<f64> horner_deriv(ArrayRef<f64> coeffs, f64 x) noexcept;
[[nodiscard]] HornerDerivResult<c64> horner_deriv(ArrayRef<c64> coeffs, c64 z) noexcept;

/// Evaluate matrix polynomial p(A) for a square column-major matrix `a`.
[[nodiscard]] Error polyvalm_into(ArrayRef<f64> coeffs, MatRef<f64> a, MutMatRef<f64> out,
                                  Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<Array<f64>> polyvalm(ArrayRef<f64> coeffs, MatRef<f64> a, Allocator* alloc = nullptr);

[[nodiscard]] Error polyvalm_into(ArrayRef<c64> coeffs, MatRef<c64> a, MutMatRef<c64> out,
                                  Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<Array<c64>> polyvalm(ArrayRef<c64> coeffs, MatRef<c64> a, Allocator* alloc = nullptr);

// ============================================================================
// Roots & Expansion
// ============================================================================

/// Aberth-Ehrlich simultaneous root finder. Leading zeros are stripped; trailing
/// zeros are returned as roots at the origin.
[[nodiscard]] Result<Array<c64>> roots(ArrayRef<c64> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<c64>> roots(ArrayRef<f64> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Result<usize> roots_into(ArrayRef<c64> coeffs, MutArrayRef<c64> out,
                                       Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<usize> roots_into(ArrayRef<f64> coeffs, MutArrayRef<c64> out,
                                       Allocator* scratch_alloc = nullptr);

/// Expand monic polynomial prod_i (x - r_i) returning complex coefficients (`size == root_list.size() + 1`).
[[nodiscard]] Error from_roots_into(ArrayRef<c64> root_list, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Array<c64> from_roots_c64(ArrayRef<c64> root_list, Allocator* alloc = nullptr);

/// Expand monic polynomial prod_i (x - r_i) returning real parts of coefficients (`size == root_list.size() + 1`).
[[nodiscard]] Error from_roots_into(ArrayRef<c64> root_list, MutArrayRef<f64> out,
                                    Allocator* scratch_alloc = nullptr);
[[nodiscard]] Array<f64> from_roots(ArrayRef<c64> root_list, Allocator* alloc = nullptr);

// ============================================================================
// Polynomial Arithmetic & Calculus
// ============================================================================

[[nodiscard]] Error mul_into(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Array<f64> mul(ArrayRef<f64> a, ArrayRef<f64> b, Allocator* alloc = nullptr);

struct DivResult {
    Array<f64> q;
    Array<f64> r;
};

/// Polynomial Euclidean division b = q * a + r (`ErrorCode::Singular` if `a` is zero/empty).
[[nodiscard]] Result<DivResult> div(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc = nullptr);

/// Canonical derivative d/dx p(x) (leading zeros trimmed).
[[nodiscard]] Result<usize> deriv_into(ArrayRef<f64> p, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Array<f64> deriv(ArrayRef<f64> p, Allocator* alloc = nullptr);

struct DerivRatioResult {
    Array<f64> num;
    Array<f64> den;
};

/// Quotient rule derivative d/dx (b(x) / a(x)) = num(x) / den(x) (`ErrorCode::Singular` if `a` is zero/empty).
[[nodiscard]] Result<DerivRatioResult> deriv_ratio(ArrayRef<f64> b, ArrayRef<f64> a,
                                                   Allocator* alloc = nullptr);

/// Antiderivative of p(x) with integration constant `k` (`size == max(1, p.size() + 1)`).
[[nodiscard]] Error integ_into(ArrayRef<f64> p, f64 k, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Array<f64> integ(ArrayRef<f64> p, f64 k = 0.0, Allocator* alloc = nullptr);

// ============================================================================
// Curve Fitting (Householder QR on Vandermonde)
// ============================================================================

[[nodiscard]] Error polyfit_into(ArrayRef<f64> x, ArrayRef<f64> y, i32 deg, MutArrayRef<f64> out_coeffs,
                                 Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<Array<f64>> polyfit(ArrayRef<f64> x, ArrayRef<f64> y, i32 deg,
                                         Allocator* alloc = nullptr);

// ============================================================================
// Pade Time-Delay Approximant of exp(-t * s)
// ============================================================================

struct PadeResult {
    Array<f64> num;
    Array<f64> den;
};

[[nodiscard]] Error pade_delay_into(f64 t, i32 order, MutArrayRef<f64> out_num,
                                    MutArrayRef<f64> out_den) noexcept;
[[nodiscard]] Result<PadeResult> pade_delay(f64 t, i32 order, Allocator* alloc = nullptr);

// ============================================================================
// Partial Fraction Expansion (s-domain residue & z-domain residuez)
// ============================================================================

struct ResidueResult {
    Array<c64> r; ///< Residues
    Array<c64> p; ///< Poles
    Array<f64> k; ///< Direct term polynomial (empty if strictly proper)
};

/// s-domain partial fraction expansion of B(s) / A(s) (descending powers of s).
/// Supports both simple and repeated poles.
[[nodiscard]] Result<ResidueResult> residue(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc = nullptr);

/// z-domain partial fraction expansion of B(z^-1) / A(z^-1) (ascending powers of z^-1).
/// Supports both simple and repeated poles.
[[nodiscard]] Result<ResidueResult> residuez(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc = nullptr);

} // namespace stem::poly
