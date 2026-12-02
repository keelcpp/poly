#include "stem/poly.h"

#include "keel/arena.h"

using namespace keel;

namespace stem::poly {

namespace {

void trim_leading_zeros(Array<f64>& v) {
    usize lo = 0;
    while (lo + 1 < v.size() && v[lo] == 0.0) ++lo;
    if (lo > 0) {
        const usize new_n = v.size() - lo;
        for (usize i = 0; i < new_n; ++i) v[i] = v[lo + i];
        v.resize(new_n);
    }
}

Array<f64> strip_leading_copy(ArrayRef<f64> in, Allocator* alloc) {
    Array<f64> v(alloc);
    if (in.empty()) return v;
    usize lo = 0;
    while (lo + 1 < in.size() && in[lo] == 0.0) ++lo;
    const usize n = in.size() - lo;
    v.resize(n);
    for (usize i = 0; i < n; ++i) v[i] = in[lo + i];
    return v;
}

Array<f64> strip_trailing_copy(ArrayRef<f64> in, Allocator* alloc) {
    Array<f64> v(alloc);
    if (in.empty()) return v;
    usize hi = in.size();
    while (hi > 1 && in[hi - 1] == 0.0) --hi;
    v.resize(hi);
    for (usize i = 0; i < hi; ++i) v[i] = in[i];
    return v;
}

bool all_finite_f64(ArrayRef<f64> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (!is_finite(v[i])) return false;
    }
    return true;
}

bool all_finite_c64(ArrayRef<c64> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (!is_finite(v[i].real()) || !is_finite(v[i].imag())) return false;
    }
    return true;
}

c64 refine_multiple_root_real_poly(ArrayRef<c64> a_cx, c64 p, usize mult, Allocator* alloc) {
    if (mult <= 1 || a_cx.size() <= mult) return p;
    Array<c64> d(alloc);
    d.resize(a_cx.size());
    for (usize i = 0; i < a_cx.size(); ++i) d[i] = a_cx[i];
    // Differentiate (mult - 1) times so the m-fold root becomes a simple root of d(s).
    for (usize k = 0; k + 1 < mult; ++k) {
        const usize n = d.size() - 1;
        Array<c64> next_d(alloc);
        next_d.resize(n);
        for (usize i = 0; i < n; ++i) {
            next_d[i] = d[i] * as<f64>(n - i);
        }
        d = move(next_d);
    }
    for (i32 it = 0; it < 25; ++it) {
        const auto hd = horner_deriv(ArrayRef<c64>(d.data(), d.size()), p);
        const c64 fv = hd.p;
        const c64 dfv = hd.dp;
        if (!is_finite(fv.real()) || !is_finite(fv.imag()) || abs(dfv) < 1e-300) break;
        const c64 step = fv / dfv;
        if (!is_finite(step.real()) || !is_finite(step.imag())) break;
        p -= step;
        if (abs(step) <= 1e-15 * max(1.0, abs(p))) break;
    }
    if (keel::abs(p.imag()) < 1e-12 * max(1.0, abs(p))) {
        p = c64(p.real(), 0.0);
    }
    return p;
}

Array<f64> deriv_raw(ArrayRef<f64> p, Allocator* alloc) {
    Array<f64> r(alloc);
    if (p.size() <= 1) {
        r.resize(1);
        r[0] = 0.0;
        return r;
    }
    const usize n = p.size() - 1;
    r.resize(n);
    for (usize i = 0; i < n; ++i) {
        r[i] = p[i] * as<f64>(n - i);
    }
    return r;
}

c64 horner_real_at_c64(ArrayRef<f64> coeffs, c64 z) noexcept {
    if (coeffs.empty()) return c64(0.0, 0.0);
    c64 acc(coeffs[0], 0.0);
    for (usize i = 1; i < coeffs.size(); ++i) {
        acc = acc * z + c64(coeffs[i], 0.0);
    }
    return acc;
}

Array<c64> synthetic_divide_c64(ArrayRef<c64> c, c64 p, Allocator* alloc) {
    Array<c64> q(alloc);
    if (c.size() <= 1) return q;
    q.resize(c.size() - 1);
    q[0] = c[0];
    for (usize i = 1; i + 1 < c.size(); ++i) {
        q[i] = c[i] + p * q[i - 1];
    }
    return q;
}

Array<c64> taylor_coeffs_c64(ArrayRef<c64> c, c64 p, usize order, Allocator* alloc) {
    Array<c64> t(alloc);
    t.reserve(order);
    Array<c64> q(alloc);
    q.resize(c.size());
    for (usize i = 0; i < c.size(); ++i) q[i] = c[i];

    c64 fact(1.0, 0.0);
    for (usize d = 0; d < order; ++d) {
        c64 acc(0.0, 0.0);
        if (!q.empty()) {
            acc = q[0];
            for (usize i = 1; i < q.size(); ++i) acc = acc * p + q[i];
        }
        t.push_back(acc / fact);
        fact *= c64(as<f64>(d) + 1.0, 0.0);
        if (q.size() > 1) {
            const usize n = q.size() - 1;
            Array<c64> dq(alloc);
            dq.resize(n);
            for (usize i = 0; i < n; ++i) {
                dq[i] = q[i] * as<f64>(n - i);
            }
            q = move(dq);
        } else {
            q.clear();
        }
    }
    return t;
}

Array<c64> zfilter_c64(ArrayRef<c64> bb, ArrayRef<c64> aa, ArrayRef<c64> xx, Allocator* alloc) {
    Array<c64> y(alloc);
    y.resize(xx.size());
    for (usize n = 0; n < xx.size(); ++n) {
        c64 acc(0.0, 0.0);
        for (usize k = 0; k < bb.size() && k <= n; ++k) acc += bb[k] * xx[n - k];
        for (usize k = 1; k < aa.size() && k <= n; ++k) acc -= aa[k] * y[n - k];
        y[n] = acc;
    }
    return y;
}

} // namespace

// ============================================================================
// Horner Evaluation & Matrix Polynomials
// ============================================================================

f64 polyval(ArrayRef<f64> coeffs, f64 x) noexcept {
    if (coeffs.empty()) return 0.0;
    f64 val = coeffs[0];
    for (usize i = 1; i < coeffs.size(); ++i) {
        val = val * x + coeffs[i];
    }
    return val;
}

c64 polyval(ArrayRef<c64> coeffs, c64 z) noexcept {
    if (coeffs.empty()) return c64(0.0, 0.0);
    c64 val = coeffs[0];
    for (usize i = 1; i < coeffs.size(); ++i) {
        val = val * z + coeffs[i];
    }
    return val;
}

Error polyval_batch(ArrayRef<f64> coeffs, ArrayRef<f64> xs, MutArrayRef<f64> out) noexcept {
    const usize n = xs.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (coeffs.empty()) {
        for (usize i = 0; i < n; ++i) out[i] = 0.0;
        return Error::ok();
    }
    const usize np = coeffs.size();
    for (usize i = 0; i < n; ++i) {
        f64 val = coeffs[0];
        const f64 x = xs[i];
        for (usize j = 1; j < np; ++j) {
            val = val * x + coeffs[j];
        }
        out[i] = val;
    }
    return Error::ok();
}

Error polyval_batch(ArrayRef<c64> coeffs, ArrayRef<c64> zs, MutArrayRef<c64> out) noexcept {
    const usize n = zs.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (coeffs.empty()) {
        for (usize i = 0; i < n; ++i) out[i] = c64(0.0, 0.0);
        return Error::ok();
    }
    const usize np = coeffs.size();
    for (usize i = 0; i < n; ++i) {
        c64 val = coeffs[0];
        const c64 z = zs[i];
        for (usize j = 1; j < np; ++j) {
            val = val * z + coeffs[j];
        }
        out[i] = val;
    }
    return Error::ok();
}

HornerDerivResult<f64> horner_deriv(ArrayRef<f64> coeffs, f64 x) noexcept {
    if (coeffs.empty()) {
        return HornerDerivResult<f64>{0.0, 0.0};
    }
    f64 p = coeffs[0];
    f64 dp = 0.0;
    for (usize i = 1; i < coeffs.size(); ++i) {
        dp = dp * x + p;
        p = p * x + coeffs[i];
    }
    return HornerDerivResult<f64>{p, dp};
}

HornerDerivResult<c64> horner_deriv(ArrayRef<c64> coeffs, c64 z) noexcept {
    if (coeffs.empty()) {
        return HornerDerivResult<c64>{c64(0.0, 0.0), c64(0.0, 0.0)};
    }
    c64 p = coeffs[0];
    c64 dp(0.0, 0.0);
    for (usize i = 1; i < coeffs.size(); ++i) {
        dp = dp * z + p;
        p = p * z + coeffs[i];
    }
    return HornerDerivResult<c64>{p, dp};
}

Error polyvalm_into(ArrayRef<f64> coeffs, MatRef<f64> a, MutMatRef<f64> out, Allocator* scratch_alloc) {
    if (a.empty() || out.empty() || a.rows() != a.cols() || out.rows() != a.rows() || out.cols() != a.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.rows();
    out.fill(0.0);
    if (coeffs.empty()) {
        return Error::ok();
    }

    const f64 p0 = coeffs[0];
    for (usize i = 0; i < n; ++i) out(i, i) = p0;
    if (coeffs.size() == 1) {
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    MutArrayRef<f64> cur = scratch.alloc_slice<f64>(n * n);
    MutArrayRef<f64> nxt = scratch.alloc_slice<f64>(n * n);
    mem_copy(cur.data(), out.data(), n * n * sizeof(f64));
    const f64* a_ptr = a.data();

    for (usize step = 1; step < coeffs.size(); ++step) {
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) {
                f64 s = 0.0;
                for (usize kk = 0; kk < n; ++kk) {
                    s += cur[kk * n + i] * a_ptr[j * n + kk];
                }
                nxt[j * n + i] = s;
            }
        }
        const f64 pi = coeffs[step];
        for (usize i = 0; i < n; ++i) nxt[i * n + i] += pi;
        swap(cur, nxt);
    }
    mem_copy(out.data(), cur.data(), n * n * sizeof(f64));
    return Error::ok();
}

Result<Array<f64>> polyvalm(ArrayRef<f64> coeffs, MatRef<f64> a, Allocator* alloc) {
    if (a.empty() || a.rows() != a.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.rows();
    Array<f64> result(alloc);
    result.resize(n * n);
    MutMatRef<f64> out_view(result, n, n);
    KEEL_TRY(polyvalm_into(coeffs, a, out_view, alloc));
    return result;
}

Error polyvalm_into(ArrayRef<c64> coeffs, MatRef<c64> a, MutMatRef<c64> out, Allocator* scratch_alloc) {
    if (a.empty() || out.empty() || a.rows() != a.cols() || out.rows() != a.rows() || out.cols() != a.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.rows();
    out.fill(c64(0.0, 0.0));
    if (coeffs.empty()) {
        return Error::ok();
    }

    const c64 p0 = coeffs[0];
    for (usize i = 0; i < n; ++i) out(i, i) = p0;
    if (coeffs.size() == 1) {
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    MutArrayRef<c64> cur = scratch.alloc_slice<c64>(n * n);
    MutArrayRef<c64> nxt = scratch.alloc_slice<c64>(n * n);
    mem_copy(cur.data(), out.data(), n * n * sizeof(c64));
    const c64* a_ptr = a.data();

    for (usize step = 1; step < coeffs.size(); ++step) {
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) {
                c64 s(0.0, 0.0);
                for (usize kk = 0; kk < n; ++kk) {
                    s += cur[kk * n + i] * a_ptr[j * n + kk];
                }
                nxt[j * n + i] = s;
            }
        }
        const c64 pi = coeffs[step];
        for (usize i = 0; i < n; ++i) nxt[i * n + i] += pi;
        swap(cur, nxt);
    }
    mem_copy(out.data(), cur.data(), n * n * sizeof(c64));
    return Error::ok();
}

Result<Array<c64>> polyvalm(ArrayRef<c64> coeffs, MatRef<c64> a, Allocator* alloc) {
    if (a.empty() || a.rows() != a.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a.rows();
    Array<c64> result(alloc);
    result.resize(n * n);
    MutMatRef<c64> out_view(result, n, n);
    KEEL_TRY(polyvalm_into(coeffs, a, out_view, alloc));
    return result;
}

// ============================================================================
// Roots & Expansion
// ============================================================================

Result<Array<c64>> roots(ArrayRef<c64> coeffs, Allocator* alloc) {
    if (!all_finite_c64(coeffs)) {
        return ErrorCode::InvalidArgument;
    }
    usize lo = 0;
    usize hi = coeffs.size();
    while (lo < hi && coeffs[lo] == c64(0.0, 0.0)) ++lo;
    usize orig_zeros = 0;
    while (hi > lo && coeffs[hi - 1] == c64(0.0, 0.0)) {
        --hi;
        ++orig_zeros;
    }
    if (hi - lo <= 1) {
        Array<c64> z(alloc);
        z.resize(orig_zeros);
        for (usize i = 0; i < orig_zeros; ++i) z[i] = c64(0.0, 0.0);
        return z;
    }

    const usize m = hi - lo;
    const usize n = m - 1;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<c64> c(salloc);
    c.resize(m);
    const c64 lead = coeffs[lo];
    for (usize i = 0; i < m; ++i) c[i] = coeffs[lo + i] / lead;
    if (!all_finite_c64(ArrayRef<c64>(c.data(), m))) {
        return ErrorCode::InvalidArgument;
    }

    Array<c64> r(salloc);
    r.resize(n);

    if (n == 1) {
        r[0] = -c[1];
    } else if (n == 2) {
        const c64 b = c[1];
        const c64 c2 = c[2];
        c64 disc = sqrt(b * b - c64(4.0, 0.0) * c2);
        if (b.real() * disc.real() + b.imag() * disc.imag() < 0.0) {
            disc = -disc;
        }
        const c64 q = c64(-0.5, 0.0) * (b + disc);
        r[0] = q;
        r[1] = (abs(q) > 0.0) ? (c2 / q) : c64(0.0, 0.0);
    } else {
        // Power-of-two Fujiwara root scale: zero rounding error, prevents overflow/underflow.
        f64 max_r = 0.0;
        for (usize k = 1; k <= n; ++k) {
            const f64 ak = abs(c[k]);
            if (ak > 0.0) {
                const f64 rk = keel::pow(ak, 1.0 / as<f64>(k));
                if (rk > max_r) max_r = rk;
            }
        }
        i32 s_exp = 0;
        if (max_r > 0.0 && is_finite(max_r)) {
            s_exp = as<i32>(keel::floor(keel::log2(max_r)));
        }

        Array<c64> cs(salloc);
        cs.resize(m);
        cs[0] = c64(1.0, 0.0);
        for (usize k = 1; k <= n; ++k) {
            const i32 shift = -as<i32>(k) * s_exp;
            cs[k] = c64(keel::ldexp(c[k].real(), shift), keel::ldexp(c[k].imag(), shift));
        }
        Array<c64> rev_cs(salloc);
        rev_cs.resize(m);
        for (usize k = 0; k < m; ++k) rev_cs[k] = cs[n - k];

        const f64 geom = keel::pow(abs(cs[n]), 1.0 / as<f64>(n));
        const f64 radius = clamp(0.5 * (1.0 + geom), 0.5, 2.0);
        for (usize k = 0; k < n; ++k) {
            const f64 theta = kTau * as<f64>(k) / as<f64>(n) + 0.123456789;
            r[k] = c64(radius * keel::cos(theta), radius * keel::sin(theta));
        }

        constexpr i32 kMaxIter = 500;
        constexpr f64 kRelTol = 1e-14;
        const f64 n_f = as<f64>(n);
        bool converged = false;
        for (i32 it = 0; it < kMaxIter; ++it) {
            f64 max_rel = 0.0;
            for (usize k = 0; k < n; ++k) {
                const c64 wk = r[k];
                c64 newton(0.0, 0.0);
                bool exact_zero = false;
                if (abs(wk) <= 1.0) {
                    const auto hd = horner_deriv(ArrayRef<c64>(cs.data(), m), wk);
                    const c64 pv = hd.p;
                    const c64 dpv = hd.dp;
                    if (abs(pv) == 0.0) {
                        exact_zero = true;
                    } else if (abs(dpv) > 1e-300) {
                        newton = pv / dpv;
                    } else {
                        newton = c64(1e-6, 1e-6);
                    }
                } else {
                    const c64 u = c64(1.0, 0.0) / wk;
                    const auto hd = horner_deriv(ArrayRef<c64>(rev_cs.data(), m), u);
                    const c64 qv = hd.p;
                    const c64 dqv = hd.dp;
                    if (abs(qv) == 0.0) {
                        exact_zero = true;
                    } else {
                        const c64 denom_p = c64(n_f, 0.0) * qv - u * dqv;
                        if (abs(denom_p) > 1e-300) {
                            newton = (wk * qv) / denom_p;
                        } else {
                            newton = c64(1e-6, 1e-6);
                        }
                    }
                }
                if (exact_zero) continue;

                c64 aberth_sum(0.0, 0.0);
                for (usize j = 0; j < n; ++j) {
                    if (j == k) continue;
                    const c64 diff = wk - r[j];
                    if (abs(diff) > 1e-300) {
                        aberth_sum += c64(1.0, 0.0) / diff;
                    }
                }
                const c64 denom = c64(1.0, 0.0) - newton * aberth_sum;
                const c64 step = (abs(denom) > 1e-300) ? (newton / denom) : newton;
                if (is_finite(step.real()) && is_finite(step.imag())) {
                    r[k] -= step;
                    const f64 rel = abs(step) / max(1.0, abs(r[k]));
                    if (rel > max_rel) max_rel = rel;
                }
            }
            if (max_rel < kRelTol) {
                converged = true;
                break;
            }
        }
        // Multiple roots converge linearly (~1e-7..1e-5 relative step); accept if finite and small residual/step
        if (!converged) {
            f64 max_res = 0.0;
            for (usize k = 0; k < n; ++k) {
                const c64 wk = r[k];
                const f64 res_k = (abs(wk) <= 1.0)
                                      ? abs(polyval(ArrayRef<c64>(cs.data(), m), wk))
                                      : abs(polyval(ArrayRef<c64>(rev_cs.data(), m), c64(1.0, 0.0) / wk));
                if (!is_finite(res_k) || res_k > max_res) max_res = res_k;
            }
            if (!is_finite(max_res) || max_res > 1e-3) {
                return ErrorCode::NotConverged;
            }
        }

        if (s_exp != 0) {
            for (usize k = 0; k < n; ++k) {
                r[k] = c64(keel::ldexp(r[k].real(), s_exp), keel::ldexp(r[k].imag(), s_exp));
            }
        }
    }

    if (!all_finite_c64(r.as_ref())) {
        return ErrorCode::NotConverged;
    }

    Array<c64> out(alloc);
    out.resize(orig_zeros + n);
    for (usize i = 0; i < orig_zeros; ++i) out[i] = c64(0.0, 0.0);
    for (usize i = 0; i < n; ++i) out[orig_zeros + i] = r[i];
    return out;
}

Result<Array<c64>> roots(ArrayRef<f64> coeffs, Allocator* alloc) {
    if (!all_finite_f64(coeffs)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<c64> cc = scratch.alloc_slice<c64>(coeffs.size());
    for (usize i = 0; i < coeffs.size(); ++i) cc[i] = c64(coeffs[i], 0.0);
    return roots(ArrayRef<c64>(cc), alloc);
}

Result<usize> roots_into(ArrayRef<c64> coeffs, MutArrayRef<c64> out, Allocator* scratch_alloc) {
    ArenaTemp scratch = get_scratch(scratch_alloc);
    KEEL_TRY_ASSIGN(Array<c64> r, roots(coeffs, scratch.allocator()));
    if (r.size() > out.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (!r.empty()) {
        mem_copy(out.data(), r.data(), r.size() * sizeof(c64));
    }
    return r.size();
}

Result<usize> roots_into(ArrayRef<f64> coeffs, MutArrayRef<c64> out, Allocator* scratch_alloc) {
    ArenaTemp scratch = get_scratch(scratch_alloc);
    KEEL_TRY_ASSIGN(Array<c64> r, roots(coeffs, scratch.allocator()));
    if (r.size() > out.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (!r.empty()) {
        mem_copy(out.data(), r.data(), r.size() * sizeof(c64));
    }
    return r.size();
}

Error from_roots_into(ArrayRef<c64> root_list, MutArrayRef<c64> out) noexcept {
    const usize n = root_list.size();
    if (out.size() < n + 1) {
        return ErrorCode::InvalidArgument;
    }
    out[0] = c64(1.0, 0.0);
    for (usize i = 1; i <= n; ++i) out[i] = c64(0.0, 0.0);
    for (usize i = 0; i < n; ++i) {
        for (usize j = i + 1; j >= 1; --j) {
            out[j] = out[j] - root_list[i] * out[j - 1];
        }
    }
    return Error::ok();
}

Array<c64> from_roots_c64(ArrayRef<c64> root_list, Allocator* alloc) {
    const usize n = root_list.size();
    Array<c64> p(alloc);
    p.resize(n + 1);
    KEEL_ASSERT(from_roots_into(root_list, p).is_ok());
    return p;
}

Error from_roots_into(ArrayRef<c64> root_list, MutArrayRef<f64> out, Allocator* scratch_alloc) {
    const usize n = root_list.size();
    if (out.size() < n + 1) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = get_scratch(scratch_alloc);
    MutArrayRef<c64> pc = scratch.alloc_slice<c64>(n + 1);
    KEEL_ASSERT(from_roots_into(root_list, pc).is_ok());
    for (usize i = 0; i <= n; ++i) out[i] = pc[i].real();
    return Error::ok();
}

Array<f64> from_roots(ArrayRef<c64> root_list, Allocator* alloc) {
    const usize n = root_list.size();
    Array<f64> r(alloc);
    r.resize(n + 1);
    KEEL_ASSERT(from_roots_into(root_list, r, alloc).is_ok());
    return r;
}

// ============================================================================
// Arithmetic & Calculus
// ============================================================================

Error mul_into(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out) noexcept {
    if (a.empty() || b.empty()) {
        return Error::ok();
    }
    const usize rn = a.size() + b.size() - 1;
    if (out.size() < rn) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < rn; ++i) out[i] = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        for (usize j = 0; j < b.size(); ++j) {
            out[i + j] += a[i] * b[j];
        }
    }
    return Error::ok();
}

Array<f64> mul(ArrayRef<f64> a, ArrayRef<f64> b, Allocator* alloc) {
    Array<f64> r(alloc);
    if (a.empty() || b.empty()) return r;
    const usize rn = a.size() + b.size() - 1;
    r.resize(rn);
    KEEL_ASSERT(mul_into(a, b, r).is_ok());
    return r;
}

Result<DivResult> div(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    DivResult res{Array<f64>(alloc), Array<f64>(alloc)};
    if (a.empty()) {
        return ErrorCode::Singular;
    }
    usize a_off = 0;
    while (a_off + 1 < a.size() && a[a_off] == 0.0) ++a_off;
    const usize a_eff = a.size() - a_off;
    if (a_eff == 0 || a[a_off] == 0.0) {
        return ErrorCode::Singular;
    }

    const usize nb = b.size();
    if (nb < a_eff) {
        res.q.resize(1);
        res.q[0] = 0.0;
        res.r.resize(nb);
        for (usize i = 0; i < nb; ++i) res.r[i] = b[i];
        return res;
    }

    ArenaTemp scratch = get_scratch(alloc);
    MutArrayRef<f64> bb = scratch.alloc_slice<f64>(nb);
    for (usize i = 0; i < nb; ++i) bb[i] = b[i];

    const f64 a_lead = a[a_off];
    const usize q_len = nb - a_eff + 1;
    res.q.resize(q_len);
    for (usize i = 0; i < q_len; ++i) {
        const f64 coef = bb[i] / a_lead;
        res.q[i] = coef;
        for (usize j = 0; j < a_eff; ++j) {
            bb[i + j] -= coef * a[a_off + j];
        }
    }

    usize r_off = q_len;
    while (r_off < nb && bb[r_off] == 0.0) ++r_off;
    if (r_off >= nb) {
        res.r.resize(1);
        res.r[0] = 0.0;
    } else {
        const usize r_len = nb - r_off;
        res.r.resize(r_len);
        for (usize i = 0; i < r_len; ++i) res.r[i] = bb[r_off + i];
    }
    return res;
}

Result<usize> deriv_into(ArrayRef<f64> p, MutArrayRef<f64> out) noexcept {
    if (p.size() <= 1) {
        if (out.size() < 1) return ErrorCode::InvalidArgument;
        out[0] = 0.0;
        return usize{1};
    }
    const usize n = p.size() - 1;
    usize lo = 0;
    while (lo + 1 < n && (p[lo] * as<f64>(n - lo)) == 0.0) ++lo;
    const usize out_len = n - lo;
    if (out.size() < out_len) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < out_len; ++i) {
        const usize idx = lo + i;
        out[i] = p[idx] * as<f64>(n - idx);
    }
    return out_len;
}

Array<f64> deriv(ArrayRef<f64> p, Allocator* alloc) {
    Array<f64> d = deriv_raw(p, alloc);
    trim_leading_zeros(d);
    return d;
}

Result<DerivRatioResult> deriv_ratio(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    usize a_off = 0;
    while (a_off + 1 < a.size() && a[a_off] == 0.0) ++a_off;
    if (a.empty() || a[a_off] == 0.0) {
        return ErrorCode::Singular;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> bp = deriv_raw(b, salloc);
    Array<f64> ap = deriv_raw(a, salloc);
    Array<f64> t1 = mul(a, ArrayRef<f64>(bp.data(), bp.size()), salloc);
    Array<f64> t2 = mul(b, ArrayRef<f64>(ap.data(), ap.size()), salloc);

    auto prepend_zeros = [](Array<f64>& vec, usize pad) {
        const usize old_n = vec.size();
        vec.resize(old_n + pad);
        for (usize i = old_n; i > 0; --i) vec[i - 1 + pad] = vec[i - 1];
        for (usize i = 0; i < pad; ++i) vec[i] = 0.0;
    };

    if (t1.size() < t2.size()) prepend_zeros(t1, t2.size() - t1.size());
    if (t2.size() < t1.size()) prepend_zeros(t2, t1.size() - t2.size());

    Array<f64> num(alloc);
    num.resize(t1.size());
    for (usize i = 0; i < t1.size(); ++i) num[i] = t1[i] - t2[i];
    trim_leading_zeros(num);

    Array<f64> den = mul(a, a, alloc);
    trim_leading_zeros(den);
    return DerivRatioResult{move(num), move(den)};
}

Error integ_into(ArrayRef<f64> p, f64 k, MutArrayRef<f64> out) noexcept {
    const usize req = p.empty() ? 1u : (p.size() + 1u);
    if (out.size() < req) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = p.size();
    for (usize i = 0; i < n; ++i) {
        out[i] = p[i] / as<f64>(n - i);
    }
    out[n] = k;
    return Error::ok();
}

Array<f64> integ(ArrayRef<f64> p, f64 k, Allocator* alloc) {
    const usize req = p.empty() ? 1u : (p.size() + 1u);
    Array<f64> r(alloc);
    r.resize(req);
    KEEL_ASSERT(integ_into(p, k, r).is_ok());
    return r;
}

// ============================================================================
// Curve Fitting (Householder QR on Vandermonde)
// ============================================================================

Error polyfit_into(ArrayRef<f64> x, ArrayRef<f64> y, i32 deg, MutArrayRef<f64> out_coeffs,
                   Allocator* scratch_alloc) {
    const usize m = x.size();
    if (m == 0 || y.size() != m || deg < 0 || !all_finite_f64(x) || !all_finite_f64(y)) {
        return ErrorCode::InvalidArgument;
    }
    const usize np = as<usize>(deg) + 1;
    if (out_coeffs.size() < np) {
        return ErrorCode::InvalidArgument;
    }

    if (np > m) {
        ArenaTemp scratch = get_scratch(scratch_alloc);
        MutArrayRef<f64> sub = scratch.alloc_slice<f64>(m);
        KEEL_TRY(polyfit_into(x, y, as<i32>(m - 1), sub, scratch_alloc));
        const usize offset = np - m;
        for (usize j = 0; j < offset; ++j) out_coeffs[j] = 0.0;
        for (usize j = 0; j < m; ++j) out_coeffs[offset + j] = sub[j];
        return Error::ok();
    }

    if (deg == 0) {
        f64 sum_y = 0.0;
        for (usize i = 0; i < m; ++i) sum_y += y[i];
        out_coeffs[0] = sum_y / as<f64>(m);
        return Error::ok();
    }

    // Center and scale x to t = (x - mu) / sigma for a well-conditioned Vandermonde matrix.
    f64 mu = 0.0;
    for (usize i = 0; i < m; ++i) mu += x[i];
    mu /= as<f64>(m);

    f64 var = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 dx = x[i] - mu;
        var += dx * dx;
    }
    const f64 sigma = keel::sqrt(var / as<f64>(m));
    if (sigma == 0.0) {
        f64 sum_y = 0.0;
        for (usize i = 0; i < m; ++i) sum_y += y[i];
        for (usize j = 0; j + 1 < np; ++j) out_coeffs[j] = 0.0;
        out_coeffs[np - 1] = sum_y / as<f64>(m);
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    MutArrayRef<f64> a_mat = scratch.alloc_slice<f64>(m * np);
    for (usize i = 0; i < m; ++i) {
        const f64 ti = (x[i] - mu) / sigma;
        f64 p_val = 1.0;
        for (usize jj = np; jj > 0; --jj) {
            a_mat[(jj - 1) * m + i] = p_val;
            p_val *= ti;
        }
    }

    MutArrayRef<f64> rhs = scratch.alloc_slice<f64>(m);
    for (usize i = 0; i < m; ++i) rhs[i] = y[i];

    for (usize k = 0; k < np; ++k) {
        f64 norm2 = 0.0;
        for (usize i = k; i < m; ++i) {
            const f64 val = a_mat[k * m + i];
            norm2 += val * val;
        }
        const f64 norm_x = keel::sqrt(norm2);
        if (norm_x == 0.0) continue;
        const f64 akk = a_mat[k * m + k];
        const f64 alpha = (akk >= 0.0) ? -norm_x : norm_x;
        const f64 v0 = akk - alpha;
        a_mat[k * m + k] = v0;

        f64 v_norm2 = v0 * v0;
        for (usize i = k + 1; i < m; ++i) {
            const f64 vi = a_mat[k * m + i];
            v_norm2 += vi * vi;
        }
        if (v_norm2 > 0.0) {
            const f64 beta = 2.0 / v_norm2;
            for (usize c = k + 1; c < np; ++c) {
                f64 dot = 0.0;
                for (usize i = k; i < m; ++i) dot += a_mat[k * m + i] * a_mat[c * m + i];
                const f64 scale = beta * dot;
                for (usize i = k; i < m; ++i) a_mat[c * m + i] -= scale * a_mat[k * m + i];
            }
            f64 dot_y = 0.0;
            for (usize i = k; i < m; ++i) dot_y += a_mat[k * m + i] * rhs[i];
            const f64 scale_y = beta * dot_y;
            for (usize i = k; i < m; ++i) rhs[i] -= scale_y * a_mat[k * m + i];
        }
        a_mat[k * m + k] = alpha;
    }

    f64 max_diag = 0.0;
    for (usize k = 0; k < np; ++k) {
        const f64 d = keel::abs(a_mat[k * m + k]);
        if (d > max_diag) max_diag = d;
    }
    const f64 diag_tol = 1e-14 * max_diag;

    MutArrayRef<f64> q = scratch.alloc_slice<f64>(np);
    for (usize kk = np; kk > 0; --kk) {
        const usize k = kk - 1;
        f64 s = rhs[k];
        for (usize c = k + 1; c < np; ++c) s -= a_mat[c * m + k] * q[c];
        const f64 diag = a_mat[k * m + k];
        q[k] = (keel::abs(diag) > diag_tol) ? (s / diag) : 0.0;
    }

    const f64 a_lin = 1.0 / sigma;
    const f64 b_lin = -mu / sigma;
    MutArrayRef<f64> nxt = scratch.alloc_slice<f64>(np);
    out_coeffs[0] = q[0];
    for (usize step = 1; step < np; ++step) {
        nxt[0] = out_coeffs[0] * a_lin;
        for (usize j = 1; j < step; ++j) {
            nxt[j] = out_coeffs[j] * a_lin + out_coeffs[j - 1] * b_lin;
        }
        nxt[step] = out_coeffs[step - 1] * b_lin + q[step];
        for (usize j = 0; j <= step; ++j) out_coeffs[j] = nxt[j];
    }
    return Error::ok();
}

Result<Array<f64>> polyfit(ArrayRef<f64> x, ArrayRef<f64> y, i32 deg, Allocator* alloc) {
    if (deg < 0) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> coeffs(alloc);
    coeffs.resize(as<usize>(deg) + 1);
    KEEL_TRY(polyfit_into(x, y, deg, coeffs, alloc));
    return coeffs;
}

// ============================================================================
// Pade Time-Delay Approximant
// ============================================================================

Error pade_delay_into(f64 t, i32 order, MutArrayRef<f64> out_num, MutArrayRef<f64> out_den) noexcept {
    if (order < 0 || !is_finite(t) || t < 0.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize req = (t == 0.0 || order == 0) ? 1u : (as<usize>(order) + 1u);
    if (out_num.size() < req || out_den.size() < req) {
        return ErrorCode::InvalidArgument;
    }
    if (t == 0.0 || order == 0) {
        out_num[0] = 1.0;
        out_den[0] = 1.0;
        return Error::ok();
    }

    out_den[0] = 1.0;
    for (i32 k = 1; k <= order; ++k) {
        const f64 factor = (as<f64>(order + k) * as<f64>(order - k + 1)) / (as<f64>(k) * t);
        out_den[as<usize>(k)] = out_den[as<usize>(k - 1)] * factor;
    }
    for (i32 k = 0; k <= order; ++k) {
        const f64 sign = (((order - k) & 1) == 0) ? 1.0 : -1.0;
        out_num[as<usize>(k)] = sign * out_den[as<usize>(k)];
    }
    return Error::ok();
}

Result<PadeResult> pade_delay(f64 t, i32 order, Allocator* alloc) {
    if (order < 0 || !is_finite(t) || t < 0.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize req = (t == 0.0 || order == 0) ? 1u : (as<usize>(order) + 1u);
    PadeResult res{Array<f64>(alloc), Array<f64>(alloc)};
    res.num.resize(req);
    res.den.resize(req);
    KEEL_TRY(pade_delay_into(t, order, res.num, res.den));
    return res;
}

// ============================================================================
// Partial Fraction Expansion: s-domain residue
// ============================================================================

Result<ResidueResult> residue(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    ResidueResult out{Array<c64>(alloc), Array<c64>(alloc), Array<f64>(alloc)};
    if (!all_finite_f64(b) || !all_finite_f64(a)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> a_poly = strip_leading_copy(a, salloc);
    Array<f64> b_poly = strip_leading_copy(b, salloc);
    if (a_poly.empty() || a_poly[0] == 0.0) {
        return ErrorCode::Singular;
    }

    // Polynomial division: B = K * A + R (deg R < deg A).
    Array<f64> r_poly(salloc);
    if (b_poly.size() >= a_poly.size()) {
        const usize q_len = b_poly.size() - a_poly.size() + 1;
        out.k.resize(q_len);
        Array<f64> bb(salloc);
        bb.resize(b_poly.size());
        for (usize i = 0; i < b_poly.size(); ++i) bb[i] = b_poly[i];
        const f64 a_lead = a_poly[0];
        for (usize i = 0; i < q_len; ++i) {
            const f64 coef = bb[i] / a_lead;
            out.k[i] = coef;
            for (usize j = 0; j < a_poly.size(); ++j) bb[i + j] -= coef * a_poly[j];
        }
        usize r_off = q_len;
        while (r_off < bb.size() && bb[r_off] == 0.0) ++r_off;
        if (r_off < bb.size()) {
            const usize r_len = bb.size() - r_off;
            r_poly.resize(r_len);
            for (usize i = 0; i < r_len; ++i) r_poly[i] = bb[r_off + i];
        }
    } else {
        r_poly.resize(b_poly.size());
        for (usize i = 0; i < b_poly.size(); ++i) r_poly[i] = b_poly[i];
    }

    KEEL_TRY_ASSIGN(Array<c64> poles, roots(ArrayRef<f64>(a_poly.data(), a_poly.size()), salloc));

    struct PoleGroup {
        c64 p;
        usize m;
    };
    Array<PoleGroup> groups(salloc);
    {
        Array<c64> a_cx(salloc);
        a_cx.resize(a_poly.size());
        for (usize i = 0; i < a_poly.size(); ++i) a_cx[i] = c64(a_poly[i], 0.0);

        Array<u8> grouped(salloc);
        grouped.resize(poles.size());
        for (usize i = 0; i < poles.size(); ++i) grouped[i] = 0;

        for (usize i = 0; i < poles.size(); ++i) {
            if (grouped[i]) continue;
            grouped[i] = 1;
            PoleGroup g{poles[i], 1};
            for (usize j = i + 1; j < poles.size(); ++j) {
                if (grouped[j]) continue;
                const f64 scale = max(1.0, max(abs(poles[i]), abs(poles[j])));
                if (abs(poles[j] - poles[i]) < 5e-4 * scale) {
                    grouped[j] = 1;
                    ++g.m;
                    g.p += poles[j];
                }
            }
            if (g.m > 1) {
                g.p /= as<f64>(g.m);
                if (keel::abs(g.p.imag()) < 5e-4 * (1.0 + abs(g.p))) {
                    g.p = c64(g.p.real(), 0.0);
                }
                g.p = refine_multiple_root_real_poly(
                    ArrayRef<c64>(a_cx.data(), a_cx.size()), g.p, g.m, salloc);
            }
            groups.push_back(g);
        }
    }

    const bool any_repeated = (groups.size() != poles.size());

    Array<f64> a_prime(salloc);
    if (a_poly.size() > 1) {
        const usize n = a_poly.size() - 1;
        a_prime.resize(n);
        for (usize i = 0; i < n; ++i) a_prime[i] = a_poly[i] * as<f64>(n - i);
    }

    out.r.reserve(poles.size());
    out.p.reserve(poles.size());

    if (!any_repeated) {
        if (!r_poly.empty()) {
            for (usize i = 0; i < poles.size(); ++i) {
                const c64 num = horner_real_at_c64(ArrayRef<f64>(r_poly.data(), r_poly.size()), poles[i]);
                const c64 den = horner_real_at_c64(ArrayRef<f64>(a_prime.data(), a_prime.size()), poles[i]);
                if (abs(den) < 1e-300) {
                    return ErrorCode::Singular;
                }
                out.r.push_back(num / den);
            }
        } else {
            out.r.resize(poles.size());
            for (usize i = 0; i < poles.size(); ++i) out.r[i] = c64(0.0, 0.0);
        }
        for (usize i = 0; i < poles.size(); ++i) out.p.push_back(poles[i]);
        return out;
    }

    Array<c64> r_cx(salloc);
    r_cx.resize(r_poly.size());
    for (usize i = 0; i < r_poly.size(); ++i) r_cx[i] = c64(r_poly[i], 0.0);

    for (usize gi = 0; gi < groups.size(); ++gi) {
        const PoleGroup& g = groups[gi];
        if (g.m == 1) {
            const c64 num = r_poly.empty() ? c64(0.0, 0.0)
                                           : horner_real_at_c64(ArrayRef<f64>(r_poly.data(), r_poly.size()), g.p);
            const c64 den = horner_real_at_c64(ArrayRef<f64>(a_prime.data(), a_prime.size()), g.p);
            if (abs(den) < 1e-300) {
                return ErrorCode::Singular;
            }
            out.r.push_back(r_poly.empty() ? c64(0.0, 0.0) : (num / den));
            out.p.push_back(g.p);
            continue;
        }

        Array<c64> dk(salloc);
        dk.resize(a_poly.size());
        for (usize i = 0; i < a_poly.size(); ++i) dk[i] = c64(a_poly[i], 0.0);
        for (usize d = 0; d < g.m && dk.size() > 1; ++d) {
            dk = synthetic_divide_c64(ArrayRef<c64>(dk.data(), dk.size()), g.p, salloc);
        }
        Array<c64> dser = taylor_coeffs_c64(ArrayRef<c64>(dk.data(), dk.size()), g.p, g.m, salloc);
        if (dser.empty() || abs(dser[0]) < 1e-300) {
            return ErrorCode::Singular;
        }

        Array<c64> recip(salloc);
        recip.resize(g.m);
        for (usize j = 0; j < g.m; ++j) recip[j] = c64(0.0, 0.0);
        recip[0] = c64(1.0, 0.0) / dser[0];
        for (usize j = 1; j < g.m; ++j) {
            c64 s(0.0, 0.0);
            for (usize i = 1; i <= j; ++i) {
                const c64 di = (i < dser.size()) ? dser[i] : c64(0.0, 0.0);
                s += di * recip[j - i];
            }
            recip[j] = -s / dser[0];
        }

        Array<c64> rser(salloc);
        rser.resize(g.m);
        for (usize j = 0; j < g.m; ++j) rser[j] = c64(0.0, 0.0);
        if (!r_cx.empty()) {
            Array<c64> rt = taylor_coeffs_c64(ArrayRef<c64>(r_cx.data(), r_cx.size()), g.p, g.m, salloc);
            for (usize j = 0; j < g.m && j < rt.size(); ++j) rser[j] = rt[j];
        }

        Array<c64> h(salloc);
        h.resize(g.m);
        for (usize j = 0; j < g.m; ++j) {
            c64 acc(0.0, 0.0);
            for (usize i = 0; i <= j; ++i) acc += rser[i] * recip[j - i];
            h[j] = acc;
        }
        for (usize i = 0; i < g.m; ++i) {
            out.r.push_back(h[g.m - 1 - i]);
            out.p.push_back(g.p);
        }
    }
    return out;
}

// ============================================================================
// Partial Fraction Expansion: z-domain residuez
// ============================================================================

Result<ResidueResult> residuez(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    ResidueResult out{Array<c64>(alloc), Array<c64>(alloc), Array<f64>(alloc)};
    if (!all_finite_f64(b) || !all_finite_f64(a)) {
        return ErrorCode::InvalidArgument;
    }
    if (a.empty() || a[0] == 0.0) {
        return ErrorCode::Singular;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    // In z^-1 ascending powers, trailing zeros are redundant high-power terms;
    // leading zeros in b represent genuine z^-k delays and MUST be preserved.
    Array<f64> a_poly = strip_trailing_copy(a, salloc);
    Array<f64> b_poly = strip_trailing_copy(b, salloc);

    const f64 a0 = a_poly[0];
    for (usize i = 0; i < a_poly.size(); ++i) a_poly[i] /= a0;
    for (usize i = 0; i < b_poly.size(); ++i) b_poly[i] /= a0;

    const usize la = a_poly.size();
    const usize lb0 = b_poly.size();
    if (la == 1) {
        out.k.resize(b_poly.size());
        for (usize i = 0; i < b_poly.size(); ++i) out.k[i] = b_poly[i];
        return out;
    }

    const usize nres = la - 1;
    Array<f64> bp(salloc);
    if (lb0 == 0) {
        bp.push_back(0.0);
    } else {
        bp.resize(lb0);
        for (usize i = 0; i < lb0; ++i) bp[i] = b_poly[i];
    }

    if (lb0 > nres) {
        Array<f64> bf(salloc);
        bf.resize(lb0);
        for (usize i = 0; i < lb0; ++i) bf[i] = bp[lb0 - 1 - i];
        Array<f64> af(salloc);
        af.resize(la);
        for (usize i = 0; i < la; ++i) af[i] = a_poly[la - 1 - i];

        const usize q_len = lb0 - la + 1;
        out.k.resize(q_len);
        for (usize i = 0; i < q_len; ++i) {
            const f64 coef = bf[i] / af[0];
            out.k[i] = coef;
            for (usize j = 0; j < la; ++j) bf[i + j] -= coef * af[j];
        }
        // Reverse out.k
        for (usize i = 0; i < q_len / 2; ++i) {
            swap(out.k[i], out.k[q_len - 1 - i]);
        }
        usize r_off = q_len;
        while (r_off < lb0 && bf[r_off] == 0.0) ++r_off;
        bp.clear();
        for (usize idx = lb0; idx > r_off; --idx) bp.push_back(bf[idx - 1]);
        if (bp.empty()) bp.push_back(0.0);
    }

    KEEL_TRY_ASSIGN(Array<c64> poles, roots(ArrayRef<f64>(a_poly.data(), a_poly.size()), salloc));
    for (usize i = 0; i < poles.size(); ++i) {
        if (keel::abs(poles[i].imag()) < 1e-4 * (1.0 + abs(poles[i]))) {
            poles[i] = c64(poles[i].real(), 0.0);
        }
    }

    // Stable descending sort by |p| (insertion sort is naturally stable).
    for (usize i = 1; i < poles.size(); ++i) {
        const c64 key = poles[i];
        const f64 key_mag = abs(key);
        usize j = i;
        while (j > 0 && key_mag > abs(poles[j - 1])) {
            poles[j] = poles[j - 1];
            --j;
        }
        poles[j] = key;
    }

    constexpr f64 kMpolesTol = 1e-3;
    usize m = poles.size();
    Array<usize> mults(salloc);
    mults.reserve(m);
    {
        Array<c64> a_cx(salloc);
        a_cx.resize(a_poly.size());
        for (usize i = 0; i < a_poly.size(); ++i) a_cx[i] = c64(a_poly[i], 0.0);

        Array<u8> used(salloc);
        used.resize(m);
        for (usize i = 0; i < m; ++i) used[i] = 0;
        Array<c64> grouped(salloc);
        grouped.reserve(m);

        for (usize i = 0; i < m; ++i) {
            if (used[i]) continue;
            bool all_nonzero = true;
            for (usize k = i; k < m; ++k) {
                if (!used[k] && abs(poles[k]) == 0.0) {
                    all_nonzero = false;
                    break;
                }
            }
            const f64 thresh = all_nonzero ? (kMpolesTol * abs(poles[i])) : kMpolesTol;
            usize count = 0;
            c64 sum_p(0.0, 0.0);
            const usize group_start = grouped.size();
            for (usize k = i; k < m; ++k) {
                if (!used[k] && abs(poles[k] - poles[i]) < thresh) {
                    used[k] = 1;
                    grouped.push_back(poles[k]);
                    sum_p += poles[k];
                    ++count;
                    mults.push_back(count);
                }
            }
            if (count > 1) {
                c64 p_ref = sum_p / as<f64>(count);
                if (keel::abs(p_ref.imag()) < 5e-4 * (1.0 + abs(p_ref))) {
                    p_ref = c64(p_ref.real(), 0.0);
                }
                p_ref = refine_multiple_root_real_poly(
                    ArrayRef<c64>(a_cx.data(), a_cx.size()), p_ref, count, salloc);
                for (usize k = 0; k < count; ++k) grouped[group_start + k] = p_ref;
            }
        }
        poles = move(grouped);
        m = poles.size();
    }

    const usize nh = m + 1;
    Array<c64> imp(salloc);
    imp.resize(nh);
    for (usize i = 0; i < nh; ++i) imp[i] = c64(0.0, 0.0);
    imp[0] = c64(1.0, 0.0);

    Array<c64> bc(salloc);
    bc.resize(bp.size());
    for (usize i = 0; i < bp.size(); ++i) bc[i] = c64(bp[i], 0.0);
    Array<c64> ac(salloc);
    ac.resize(a_poly.size());
    for (usize i = 0; i < a_poly.size(); ++i) ac[i] = c64(a_poly[i], 0.0);

    Array<c64> h = zfilter_c64(ArrayRef<c64>(bc.data(), bc.size()), ArrayRef<c64>(ac.data(), ac.size()),
                               ArrayRef<c64>(imp.data(), imp.size()), salloc);

    // S matrix columns stored flat: s_cols[j * nh + n].
    Array<c64> s_cols(salloc);
    s_cols.resize(m * nh);
    for (usize j = 0; j < m; ++j) {
        const c64 num1[1] = {c64(1.0, 0.0)};
        const c64 den1[2] = {c64(1.0, 0.0), -poles[j]};
        ArrayRef<c64> inp = (mults[j] > 1) ? ArrayRef<c64>(s_cols.data() + (j - 1) * nh, nh)
                                           : ArrayRef<c64>(imp.data(), nh);
        Array<c64> col = zfilter_c64(ArrayRef<c64>(num1, 1), ArrayRef<c64>(den1, 2), inp, salloc);
        for (usize n = 0; n < nh; ++n) s_cols[j * nh + n] = col[n];
    }

    out.r.resize(m);
    for (usize i = 0; i < m; ++i) out.r[i] = c64(0.0, 0.0);
    Array<u8> jdone(salloc);
    jdone.resize(m);
    for (usize i = 0; i < m; ++i) jdone[i] = 0;

    Array<c64> bflip(salloc);
    bflip.resize(bp.size());
    for (usize i = 0; i < bp.size(); ++i) bflip[i] = c64(bp[bp.size() - 1 - i], 0.0);

    for (usize i = 0; i < m; ++i) {
        usize ii = 0;
        if (i == m - 1) {
            ii = m;
        } else if (mults[i + 1] == 1) {
            ii = i + 1;
        }
        if (ii == 0) continue;

        Array<c64> others(salloc);
        others.reserve(m);
        for (usize j = 0; j < m; ++j) {
            if (j < i - mults[i] + 1 || j > i) others.push_back(poles[j]);
        }

        Array<c64> temp = from_roots_c64(ArrayRef<c64>(others.data(), others.size()), salloc);
        Array<c64> temp_flip(salloc);
        temp_flip.resize(temp.size());
        for (usize t = 0; t < temp.size(); ++t) temp_flip[t] = temp[temp.size() - 1 - t];

        const c64 x_inv = c64(1.0, 0.0) / poles[i];
        const c64 den = polyval(ArrayRef<c64>(temp_flip.data(), temp_flip.size()), x_inv);
        if (abs(den) < 1e-300) {
            return ErrorCode::Singular;
        }
        out.r[i] = polyval(ArrayRef<c64>(bflip.data(), bflip.size()), x_inv) / den;
        jdone[i] = 1;
    }

    Array<usize> jkl(salloc);
    for (usize j = 0; j < m; ++j) {
        if (!jdone[j]) jkl.push_back(j);
    }

    if (!jkl.empty()) {
        for (usize j = 0; j < m; ++j) {
            if (jdone[j]) {
                for (usize n = 0; n < nh; ++n) h[n] -= s_cols[j * nh + n] * out.r[j];
            }
        }
        const usize nm = jkl.size();
        Array<c64> ata(salloc);
        ata.resize(nm * nm);
        Array<c64> atb(salloc);
        atb.resize(nm);
        for (usize r = 0; r < nm; ++r) {
            c64 b_acc(0.0, 0.0);
            for (usize n = 0; n < nh; ++n) b_acc += conj(s_cols[jkl[r] * nh + n]) * h[n];
            atb[r] = b_acc;
            for (usize c = 0; c < nm; ++c) {
                c64 a_acc(0.0, 0.0);
                for (usize n = 0; n < nh; ++n) a_acc += conj(s_cols[jkl[r] * nh + n]) * s_cols[jkl[c] * nh + n];
                ata[r * nm + c] = a_acc;
            }
        }

        // Gaussian elimination with partial pivoting on ATA * x = ATb.
        for (usize col = 0; col < nm; ++col) {
            usize piv = col;
            for (usize r = col + 1; r < nm; ++r) {
                if (abs(ata[r * nm + col]) > abs(ata[piv * nm + col])) piv = r;
            }
            if (piv != col) {
                for (usize c = 0; c < nm; ++c) swap(ata[col * nm + c], ata[piv * nm + c]);
                swap(atb[col], atb[piv]);
            }
            const c64 d = ata[col * nm + col];
            if (abs(d) < 1e-300) {
                return ErrorCode::Singular;
            }
            for (usize c = col; c < nm; ++c) ata[col * nm + c] /= d;
            atb[col] /= d;
            for (usize r = 0; r < nm; ++r) {
                if (r == col) continue;
                const c64 f = ata[r * nm + col];
                for (usize c = col; c < nm; ++c) ata[r * nm + c] -= f * ata[col * nm + c];
                atb[r] -= f * atb[col];
            }
        }
        for (usize r = 0; r < nm; ++r) out.r[jkl[r]] = atb[r];
    }

    out.p = Array<c64>::from(poles.as_ref(), alloc);
    return out;
}

} // namespace stem::poly
