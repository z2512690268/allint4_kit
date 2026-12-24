// allint4_hpc_ext.cpp
// Standalone C++17 + OpenMP acceleration extension for AllINT4-HPC.
// Provides:
//   1. Exact MSB-to-LSB DD106 (AccurateDWPlusDW) limb finalizer with per-entry
//      magnitude tracking M_abs and strict normal-range safety flag (Theorem 2).
//   2. Outward-safe Ziv interval certification guard + exact 68-word (4352-bit)
//      Kulisch/Neal integer superaccumulator fallback on ORIGINAL binary64 inputs
//      (Theorem 3).
//   3. Exact 68-word Kulisch/Neal superaccumulator binary64 dot product.
//   4. Parallel host int32 equal-weight diagonal finalizer for controlled ablations.
//
// Compile on Linux:
//   g++ -O3 -std=c++17 -fopenmp -ffp-contract=off -shared -fPIC allint4_hpc_ext.cpp -o liballint4_hpc_ext.so
// Compile on macOS (without OpenMP if Apple clang):
//   clang++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC allint4_hpc_ext.cpp -o liballint4_hpc_ext.dylib

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Strictly disable FMA contraction so Knuth TwoSum is 100% bit-identical across platforms.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace {

inline uint64_t f64_to_u64(double x) noexcept {
    uint64_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline double u64_to_f64(uint64_t u) noexcept {
    double x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline void two_sum(double a, double b, double& s, double& e) noexcept {
    s = a + b;
    double v = s - a;
    e = (a - (s - v)) + (b - v);
}

// Joldes-Muller-Popescu (2017) Algorithm 6: AccurateDWPlusDW (20 flops)
inline void accurate_dw_add(
    double xh, double xl,
    double yh, double yl,
    double& zh, double& zl
) noexcept {
    double sh, sl, th, tl, rh, rl;
    two_sum(xh, yh, sh, sl);
    two_sum(xl, yl, th, tl);
    double c = sl + th;
    two_sum(sh, c, rh, rl);
    double w = rl + tl;
    two_sum(rh, w, zh, zl);
}

inline void int64_to_dd(int64_t v, double& hi, double& lo) noexcept {
    // Arithmetic right shift by 26, then left shift by 26 (portable exact division by 2^26 floor)
    int64_t q = (v >= 0) ? (v >> 26) : -(((-v) + ((1LL << 26) - 1)) >> 26);
    int64_t hi_i = q * (1LL << 26);
    int64_t lo_i = v - hi_i;
    two_sum(static_cast<double>(hi_i), static_cast<double>(lo_i), hi, lo);
}

inline bool is_safe_dd_val(double x) noexcept {
    if (!std::isfinite(x)) return false;
    if (x == 0.0) return true;
    double ax = std::fabs(x);
    // Double-word safe normal range: [2^-969, 2^960] guarantees neither hi nor lo underflows/overflows
    // 2^-969 = ldexp(1.0, -969) ~ 2.0041683600089728e-292
    // 2^960  = ldexp(1.0,  960) ~ 9.745314011399999e+288
    constexpr double MIN_SAFE = 2.0041683600089728e-292;
    constexpr double MAX_SAFE = 9.745314011399999e+288;
    return (ax >= MIN_SAFE) && (ax <= MAX_SAFE);
}

// Exact 68-word (4352-bit) Kulisch/Neal superaccumulator for binary64 inner product.
// Every finite binary64 product x_k * y_k = (-1)^s * (m_x * m_y) * 2^(e_x + e_y),
// with e_x, e_y in [-1074, 971] => e_x + e_y in [-2148, 1942].
// Offset = 2148 maps bit positions into [0, 4090], fitting with 260+ top guard bits in 68 uint64 words.
constexpr int SUPER_WORDS = 68;
constexpr int SUPER_OFFSET = 2148;

inline void add_u128_shifted(uint64_t acc[SUPER_WORDS], unsigned __int128 prod, int bit_pos) noexcept {
    int w = bit_pos >> 6;
    int b = bit_pos & 63;
    uint64_t p0 = static_cast<uint64_t>(prod);
    uint64_t p1 = static_cast<uint64_t>(prod >> 64);

    uint64_t t0, t1, t2;
    if (b == 0) {
        t0 = p0;
        t1 = p1;
        t2 = 0;
    } else {
        t0 = p0 << b;
        t1 = (p0 >> (64 - b)) | (p1 << b);
        t2 = p1 >> (64 - b);
    }

    unsigned __int128 s = static_cast<unsigned __int128>(acc[w]) + t0;
    acc[w] = static_cast<uint64_t>(s);
    unsigned __int128 carry = s >> 64;

    s = static_cast<unsigned __int128>(acc[w + 1]) + t1 + carry;
    acc[w + 1] = static_cast<uint64_t>(s);
    carry = s >> 64;

    s = static_cast<unsigned __int128>(acc[w + 2]) + t2 + carry;
    acc[w + 2] = static_cast<uint64_t>(s);
    carry = s >> 64;

    int idx = w + 3;
    while (carry != 0 && idx < SUPER_WORDS) {
        s = static_cast<unsigned __int128>(acc[idx]) + carry;
        acc[idx] = static_cast<uint64_t>(s);
        carry = s >> 64;
        ++idx;
    }
}

inline uint64_t get_bit(const uint64_t mag[SUPER_WORDS], int bit_idx) noexcept {
    if (bit_idx < 0 || bit_idx >= SUPER_WORDS * 64) return 0;
    return (mag[bit_idx >> 6] >> (bit_idx & 63)) & 1ULL;
}

inline bool any_bit_below(const uint64_t mag[SUPER_WORDS], int bit_idx) noexcept {
    // True iff any bit in [0, bit_idx - 1] is 1
    if (bit_idx <= 0) return false;
    int w = bit_idx >> 6;
    int b = bit_idx & 63;
    if (w < SUPER_WORDS && b > 0) {
        uint64_t mask = (1ULL << b) - 1ULL;
        if ((mag[w] & mask) != 0ULL) return true;
    }
    int lim = std::min(w, SUPER_WORDS);
    for (int i = lim - 1; i >= 0; --i) {
        if (mag[i] != 0ULL) return true;
    }
    return false;
}

inline uint64_t extract_bits_53(const uint64_t mag[SUPER_WORDS], int low_bit) noexcept {
    // Extract 53-bit integer starting at low_bit (bits [low_bit, low_bit + 52])
    // low_bit may be negative if we need zero-padded low bits (handled by caller).
    uint64_t out = 0;
    int w = low_bit >> 6;
    int b = low_bit & 63;
    if (w >= 0 && w < SUPER_WORDS) {
        out = mag[w] >> b;
    }
    if (b > 11 && (w + 1) >= 0 && (w + 1) < SUPER_WORDS) {
        out |= mag[w + 1] << (64 - b);
    }
    return out & ((1ULL << 53) - 1ULL);
}

inline double exact_superacc_dot_impl(const double* a, const double* b, int64_t K) noexcept {
    if (K < 0) return std::numeric_limits<double>::quiet_NaN();
    if (K == 0) return 0.0;
    if (a == nullptr || b == nullptr) return std::numeric_limits<double>::quiet_NaN();
    uint64_t pos[SUPER_WORDS] = {0};
    uint64_t neg[SUPER_WORDS] = {0};

    for (int64_t k = 0; k < K; ++k) {
        uint64_t ua = f64_to_u64(a[k]);
        uint64_t ub = f64_to_u64(b[k]);
        uint64_t abs_a = ua & 0x7FFFFFFFFFFFFFFFULL;
        uint64_t abs_b = ub & 0x7FFFFFFFFFFFFFFFULL;
        if (abs_a == 0 || abs_b == 0) continue;

        uint64_t ea_raw = abs_a >> 52;
        uint64_t eb_raw = abs_b >> 52;
        if (ea_raw == 0x7FF || eb_raw == 0x7FF) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        uint64_t ma, mb;
        int ea, eb;
        if (ea_raw == 0) {
            ma = abs_a & 0xFFFFFFFFFFFFFULL;
            ea = -1074;
        } else {
            ma = (1ULL << 52) | (abs_a & 0xFFFFFFFFFFFFFULL);
            ea = static_cast<int>(ea_raw) - 1075;
        }
        if (eb_raw == 0) {
            mb = abs_b & 0xFFFFFFFFFFFFFULL;
            eb = -1074;
        } else {
            mb = (1ULL << 52) | (abs_b & 0xFFFFFFFFFFFFFULL);
            eb = static_cast<int>(eb_raw) - 1075;
        }

        unsigned __int128 prod = static_cast<unsigned __int128>(ma) * static_cast<unsigned __int128>(mb);
        int bit_pos = ea + eb + SUPER_OFFSET;
        bool is_neg = ((ua ^ ub) >> 63) != 0;
        if (is_neg) {
            add_u128_shifted(neg, prod, bit_pos);
        } else {
            add_u128_shifted(pos, prod, bit_pos);
        }
    }

    // Compare pos vs neg
    int cmp = 0;
    for (int i = SUPER_WORDS - 1; i >= 0; --i) {
        if (pos[i] != neg[i]) {
            cmp = (pos[i] > neg[i]) ? 1 : -1;
            break;
        }
    }
    if (cmp == 0) return 0.0;

    uint64_t mag[SUPER_WORDS];
    const uint64_t* big = (cmp > 0) ? pos : neg;
    const uint64_t* sml = (cmp > 0) ? neg : pos;
    uint64_t borrow = 0;
    for (int i = 0; i < SUPER_WORDS; ++i) {
        unsigned __int128 bi = big[i];
        unsigned __int128 si = static_cast<unsigned __int128>(sml[i]) + borrow;
        if (bi >= si) {
            mag[i] = static_cast<uint64_t>(bi - si);
            borrow = 0;
        } else {
            mag[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + bi - si);
            borrow = 1;
        }
    }

    // Find highest set bit index msb in [0, SUPER_WORDS*64 - 1]
    int msb_w = -1;
    for (int i = SUPER_WORDS - 1; i >= 0; --i) {
        if (mag[i] != 0ULL) {
            msb_w = i;
            break;
        }
    }
    if (msb_w < 0) return 0.0;
    int msb = msb_w * 64 + (63 - __builtin_clzll(mag[msb_w]));
    int true_exp = msb - SUPER_OFFSET;  // floor(log2(|exact|))
    uint64_t sign_bit = (cmp < 0) ? (1ULL << 63) : 0ULL;

    if (true_exp > 1023) {
        return u64_to_f64(sign_bit | (0x7FFULL << 52));  // +-inf
    }

    if (true_exp >= -1022) {
        // Normal binary64
        int low_bit = msb - 52;  // >= 2148 - 1022 - 52 = 1074 > 0
        uint64_t sig = extract_bits_53(mag, low_bit);
        uint64_t rbit = get_bit(mag, low_bit - 1);
        bool sticky = any_bit_below(mag, low_bit - 1);
        if (rbit && (sticky || (sig & 1ULL))) {
            sig += 1ULL;
            if (sig == (1ULL << 53)) {
                sig >>= 1;
                true_exp += 1;
                if (true_exp > 1023) {
                    return u64_to_f64(sign_bit | (0x7FFULL << 52));
                }
            }
        }
        uint64_t biased_e = static_cast<uint64_t>(true_exp + 1023);
        uint64_t frac = sig & 0xFFFFFFFFFFFFFULL;
        return u64_to_f64(sign_bit | (biased_e << 52) | frac);
    } else {
        // Subnormal binary64: unit is 2^-1074, which is bit index (-1074 + 2148) = 1074!
        constexpr int SUB_LOW_BIT = -1074 + SUPER_OFFSET;  // 1074
        uint64_t sig = extract_bits_53(mag, SUB_LOW_BIT);  // bits [1074, 1126], guaranteed < 2^52
        uint64_t rbit = get_bit(mag, SUB_LOW_BIT - 1);
        bool sticky = any_bit_below(mag, SUB_LOW_BIT - 1);
        if (rbit && (sticky || (sig & 1ULL))) {
            sig += 1ULL;
        }
        if (sig == (1ULL << 52)) {
            // Rounded up to smallest normal 2^-1022
            return u64_to_f64(sign_bit | (1ULL << 52));
        }
        return u64_to_f64(sign_bit | sig);
    }
}

inline double up_add(double a, double b) noexcept {
    double s = a + b;
    return std::isfinite(s) ? std::nextafter(s, std::numeric_limits<double>::infinity()) : std::numeric_limits<double>::infinity();
}

inline double up_mul(double a, double b) noexcept {
    double p = a * b;
    return std::isfinite(p) ? std::nextafter(p, std::numeric_limits<double>::infinity()) : std::numeric_limits<double>::infinity();
}

}  // namespace

extern "C" {

// 1. Parallel MSB-to-LSB DD106 finalizer with cancellation-proof M_abs & normal-range flag
void allint4_finalize_dd106_omp(
    int64_t M,
    int64_t N,
    int32_t num_limbs,
    const int64_t* const* limb_ptrs,
    const int32_t* lsb_ks,
    int32_t bits,
    const int32_t* exp_a,
    const int32_t* exp_b,
    double* out_hi,
    double* out_lo,
    double* out_m_abs,
    uint8_t* out_safe_range
) {
    if (M <= 0 || N <= 0 || num_limbs <= 0 || bits <= 0 ||
        !limb_ptrs || !lsb_ks || !exp_a || !exp_b ||
        !out_hi || !out_lo || !out_m_abs || !out_safe_range) {
        return;
    }
    for (int32_t k = 0; k < num_limbs; ++k) {
        if (limb_ptrs[k] == nullptr) return;
    }
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < M; ++i) {
        int32_t ea = exp_a[i];
        int64_t row_off = i * N;
        for (int64_t j = 0; j < N; ++j) {
            int64_t idx = row_off + j;
            int32_t e_ab = ea + exp_b[j];
            double acc_h = 0.0;
            double acc_l = 0.0;
            double m_abs = 0.0;
            bool safe = true;

            // Strictly MSB-to-LSB order (k = 0 .. num_limbs - 1)
            for (int32_t k = 0; k < num_limbs; ++k) {
                int64_t raw_v = limb_ptrs[k][idx];
                if (raw_v == 0) continue;

                int32_t total_exp = e_ab - bits * lsb_ks[k];
                // Check total exponent before ldexp so power-of-2 scaling is strictly exact & normal
                double lh, ll;
                int64_to_dd(raw_v, lh, ll);
                double sh = std::ldexp(lh, total_exp);
                double sl = std::ldexp(ll, total_exp);
                if (!is_safe_dd_val(sh) || !is_safe_dd_val(sl) || total_exp < -969 || total_exp > 900) {
                    safe = false;
                }
                double term_mag = std::fabs(sh) + std::fabs(sl);
                m_abs = up_add(m_abs, term_mag);

                accurate_dw_add(acc_h, acc_l, sh, sl, acc_h, acc_l);
                if (!is_safe_dd_val(acc_h) || !is_safe_dd_val(acc_l)) {
                    safe = false;
                }
            }

            out_hi[idx] = acc_h;
            out_lo[idx] = acc_l;
            out_m_abs[idx] = m_abs;
            out_safe_range[idx] = safe ? 1 : 0;
        }
    }
}

// 2. Parallel outward-safe Ziv interval certification + exact Kulisch/Neal fallback on ORIGINAL inputs
int64_t allint4_ziv_certify_omp(
    int64_t M,
    int64_t N,
    int64_t K,
    int32_t n_slices,
    int32_t bits,
    int32_t rule_id,       // 0=lt, 1=le, 2=full
    int32_t num_limbs,
    const int32_t* exp_a,
    const int32_t* exp_b,
    const uint8_t* row_exact_a,
    const uint8_t* row_exact_b,
    const double* c_hi,
    const double* c_lo,
    const double* m_abs,
    const uint8_t* safe_range,
    const double* A_orig,  // M x K row-major original binary64 inputs
    const double* B_orig,  // N x K row-major original binary64 inputs
    double* out_f64,
    int32_t do_fallback
) {
    if (M <= 0 || N <= 0 || K < 0 || n_slices <= 0 || bits <= 0 || num_limbs <= 0 ||
        (rule_id != 0 && rule_id != 1 && rule_id != 2) ||
        !exp_a || !exp_b || !row_exact_a || !row_exact_b ||
        !c_hi || !c_lo || !m_abs || !safe_range || !out_f64 ||
        (K > 0 && (!A_orig || !B_orig))) {
        return -1;
    }
    const double R = static_cast<double>(1LL << bits);
    const double H = static_cast<double>(1LL << (bits - 1));
    const double u64 = std::ldexp(1.0, -53);
    const double u64_sq = u64 * u64;  // exact 2^-106

    // Precompute outward-safe dimensionless scalar factors with explicit raw exponent
    // underflow checks BEFORE any ldexp/nextafter (prevents nextafter(0.0, +inf) from
    // lifting underflowed 2^(-bits*n_slices) to a fake tiny bound!).
    const bool tail_active = (rule_id == 0 || rule_id == 1);
    const int64_t tail_neg_exp = (rule_id == 0)
        ? (static_cast<int64_t>(bits) * static_cast<int64_t>(n_slices))
        : (rule_id == 1 ? (static_cast<int64_t>(bits) * static_cast<int64_t>(n_slices + 1)) : 0);
    const bool tail_raw_underflow = tail_active && (tail_neg_exp >= 1075);

    double tail_factor = 0.0;
    if (tail_active && !tail_raw_underflow) {
        const double tail_pow = std::ldexp(1.0, static_cast<int>(-tail_neg_exp));
        if (tail_pow > 0.0) {
            const double count_f = static_cast<double>(std::max(1, (rule_id == 0) ? (n_slices - 1) : (n_slices - 2)));
            const double p1 = up_mul(static_cast<double>(K), H * H);
            const double p2 = up_mul(count_f, tail_pow);
            const double num = (p1 == 0.0 || p2 == 0.0) ? 0.0 : up_mul(p1, p2);
            const double denom_lo = std::nextafter(1.0 - std::ldexp(1.0, -bits), -std::numeric_limits<double>::infinity());
            if (num > 0.0) {
                const double q = num / denom_lo;
                tail_factor = std::isfinite(q) ? std::nextafter(q, std::numeric_limits<double>::infinity())
                                               : std::numeric_limits<double>::infinity();
            }
        }
    }

    const int64_t eps_q_neg_exp = static_cast<int64_t>(bits) * static_cast<int64_t>(n_slices - 1) + 1;
    const bool eps_q_raw_underflow = (eps_q_neg_exp >= 1075);
    const double eps_q = eps_q_raw_underflow
        ? 0.0
        : std::ldexp(0.5, static_cast<int>(-static_cast<int64_t>(bits) * static_cast<int64_t>(n_slices - 1)));  // exact power of 2!
    const bool eps_q_underflow = eps_q_raw_underflow || (eps_q == 0.0);
    const bool tail_underflow = tail_raw_underflow || (tail_active && (tail_factor == 0.0));
    const double dd_coeff = up_mul(8.0 * static_cast<double>(std::max(1, num_limbs - 1)), u64_sq);

    int64_t total_ambiguous = 0;

    #pragma omp parallel for schedule(dynamic, 4) reduction(+:total_ambiguous)
    for (int64_t i = 0; i < M; ++i) {
        const int32_t ea = exp_a[i];
        const bool trunc_a = (row_exact_a[i] == 0);
        const double qa = trunc_a ? eps_q : 0.0;
        const int64_t row_off = i * N;
        const double* a_row = A_orig + i * K;

        for (int64_t j = 0; j < N; ++j) {
            const int64_t idx = row_off + j;
            const double ch = c_hi[idx];
            const double cl = c_lo[idx];
            const bool trunc_b = (row_exact_b[j] == 0);
            const bool any_trunc = trunc_a || trunc_b;
            bool ambiguous = (safe_range[idx] == 0) || (!std::isfinite(ch)) || (!std::isfinite(cl)) ||
                             tail_underflow || (any_trunc && eps_q_underflow);

            if (!ambiguous) {
                const int32_t e_ab = ea + exp_b[j];
                if (e_ab < -960 || e_ab > 960) {
                    ambiguous = true;
                } else {
                    const double scale = std::ldexp(1.0, e_ab);  // exact power of 2
                    const double qb = trunc_b ? eps_q : 0.0;

                    double enc_inner = 0.0;
                    if (qa > 0.0 || qb > 0.0) {
                        double q_sum = up_add(qa, qb);
                        double q_prod = (qa > 0.0 && qb > 0.0) ? up_mul(qa, qb) : 0.0;
                        enc_inner = up_mul(static_cast<double>(K), up_add(up_mul(H, q_sum), q_prod));
                    }
                    double enc_b = (enc_inner > 0.0) ? up_mul(scale, enc_inner) : 0.0;
                    double tail_b = (tail_factor > 0.0) ? up_mul(scale, tail_factor) : 0.0;
                    if ((any_trunc && enc_b == 0.0) || (tail_active && tail_b == 0.0)) {
                        ambiguous = true;
                    } else {
                        double dd_b = up_mul(dd_coeff, m_abs[idx]);
                        double delta = up_add(up_add(enc_b, tail_b), dd_b);

                        // Strictly outward-safe nested binary64 enclosure (de Dinechin et al. 2013)
                        double lo_err = std::nextafter(cl - delta, -std::numeric_limits<double>::infinity());
                        double hi_err = std::nextafter(cl + delta, std::numeric_limits<double>::infinity());
                        double y_lo = ch + lo_err;
                        double y_hi = ch + hi_err;

                        // Reject equality at 0.0 (guards signed-zero & exact-zero cancellation) or non-finite
                        if (!std::isfinite(y_lo) || !std::isfinite(y_hi) || (y_lo != y_hi) || (y_lo == 0.0)) {
                            ambiguous = true;
                        } else {
                            out_f64[idx] = y_lo;
                        }
                    }
                }
            }

            if (ambiguous) {
                total_ambiguous += 1;
                if (do_fallback) {
                    out_f64[idx] = exact_superacc_dot_impl(a_row, B_orig + j * K, K);
                } else {
                    out_f64[idx] = ch + cl;
                }
            }
        }
    }

    return total_ambiguous;
}

// 3. Exact 68-word Kulisch/Neal superaccumulator binary64 dot product
double allint4_exact_superacc_dot(const double* a, const double* b, int64_t K) {
    return exact_superacc_dot_impl(a, b, K);
}

// 3b. Length-checked exact superaccumulator dot product (defensive C++ length/null validation)
double allint4_exact_superacc_dot_checked(
    const double* a,
    int64_t len_a,
    const double* b,
    int64_t len_b,
    int32_t* out_err
) {
    if (out_err) *out_err = 0;
    if (len_a < 0 || len_b < 0 || len_a != len_b || (len_a > 0 && (!a || !b))) {
        if (out_err) *out_err = 1;
        return std::numeric_limits<double>::quiet_NaN();
    }
    return exact_superacc_dot_impl(a, b, len_a);
}

// 4. Parallel host int32 equal-weight diagonal finalizer (for fair Grp-16 int32 ablation)
void allint4_finalize_int32_diags_omp(
    int64_t M,
    int64_t N,
    int32_t num_diags,
    const int32_t* const* diag_ptrs,
    int32_t bits,
    const int32_t* exp_a,
    const int32_t* exp_b,
    double* out_f64
) {
    if (M <= 0 || N <= 0 || num_diags <= 0 || bits <= 0 ||
        !diag_ptrs || !exp_a || !exp_b || !out_f64) {
        return;
    }
    for (int32_t d = 0; d < num_diags; ++d) {
        if (diag_ptrs[d] == nullptr) return;
    }
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < M; ++i) {
        int32_t ea = exp_a[i];
        int64_t row_off = i * N;
        for (int64_t j = 0; j < N; ++j) {
            int64_t idx = row_off + j;
            int32_t e_ab = ea + exp_b[j];
            double acc_h = 0.0;
            double acc_l = 0.0;
            for (int32_t d = 0; d < num_diags; ++d) {
                int32_t v = diag_ptrs[d][idx];
                if (v == 0) continue;
                double sh = std::ldexp(static_cast<double>(v), e_ab - bits * d);
                accurate_dw_add(acc_h, acc_l, sh, 0.0, acc_h, acc_l);
            }
            out_f64[idx] = acc_h + acc_l;
        }
    }
}

int32_t allint4_omp_max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

}  // extern "C"
