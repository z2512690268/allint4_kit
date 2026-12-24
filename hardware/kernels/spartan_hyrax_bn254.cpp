// Self-contained Native C++17 Full End-to-End Zero-Knowledge Two-Phase
// Spartan-NIZK + Hiding HVZK Hyrax Prover & Verifier over BN254 G1.
// (Zero external dependencies beyond C++17 stdlib & CommonCrypto SHA-256.)
//
// Complete Cryptographic Protocol Implemented:
//   - Transparent nothing-up-my-sleeve BN254 G1 Pedersen generators (G_0..G_{C-1}, H) on y^2 = x^3 + 3 (mod q).
//   - Disjoint Power-of-Two Sub-Domains (supporting BOTH Setting A & Setting B):
//       Setting A (Public W, X):  [0] Z_pub, [1] Z_1 (Phase-1 inference witness), [2] Z_2 (Phase-2 Freivalds products)
//       Setting B (Private W, X): [0] Z_pub, [1] Z_W (offline pre-committed weights), [2] Z_X (online private inputs),
//                                 [3] Z_1 (Phase-1 inference witness), [4] Z_2 (Phase-2 Freivalds products)
//   - Strict Two-Phase Chronological Commitment Ordering:
//       Offline:  C_W = Hyrax.Com(Z_W)  (Setting B only; identical domain to offline weight range proof)
//       Phase 1:  C_X = Hyrax.Com(Z_X), C_1 = Hyrax.Com(Z_1)  --> absorbed into transcript BEFORE challenges
//       Phase 2:  C_2 = Hyrax.Com(Z_2)                        --> committed AFTER tensor-Freivalds challenges
//   - Full End-to-End Zero-Knowledge Sumcheck Masking (Wahby et al. S&P 2018 §4.1; Setty CRYPTO 2020 §6):
//       * Outer Sumcheck masked by random separable deg-3 polynomial g_out(X); NO clear (v_A, v_B, v_C) transmitted!
//         Instead commits C_{vA}, C_{vB}, C_{vC}, C_{vAB}, C_{g1} in BN254 G1 and proves eq*(v_A*v_B - v_C) + rho1*g1 = e_out
//         via a 3-move perfect HVZK Pedersen product-and-linear Sigma protocol!
//       * Inner Sumcheck masked by random separable deg-2 polynomial g_in(Y); blinded claim T'_in = T_in + rho2*S_{g_in}
//         is uniformly distributed and proven consistent with r_A*C_{vA}+r_B*C_{vB}+r_C*C_{vC} + rho2*C_{S2}!
//       * Final Step 5 proves the combined linear relation across ALL committed sub-domains {C^{(k)}} and g_in(r_y)
//         directly against RHS_pub = e_in - v_M * chi_0 * pi_0 * v_pub in ONE 3-move perfect HVZK BN254 G1 Sigma protocol!
//         ZERO witness-dependent scalar evaluations are ever transmitted in the clear!
//
// Build (macOS ARM64):
//   /usr/bin/clang++ -O3 -std=c++17 -pthread -Wall -Wextra spartan_hyrax_bn254.cpp -o spartan_hyrax_bn254

#include <CommonCrypto/CommonDigest.h>
#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace bn254 {

using u64 = uint64_t;
using u128 = unsigned __int128;

// ---------------------------------------------------------------------------
// Generic 256-bit Prime Field in Montgomery Form (works for both F_q and F_r)
// ---------------------------------------------------------------------------
struct PrimeMod {
    u64 p[4];
    u64 inv;     // -p^{-1} mod 2^64
    u64 r1[4];   // 2^256 mod p
    u64 r2[4];   // 2^512 mod p
};

inline bool ge_256(const u64 a[4], const u64 b[4]) {
    for (int i = 3; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] > b[i];
    }
    return true;
}

inline void sub_256(u64 out[4], const u64 a[4], const u64 b[4]) {
    u64 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        u128 diff = (u128)a[i] - (u128)b[i] - (u128)borrow;
        out[i] = (u64)diff;
        borrow = (diff >> 127) & 1ULL;
    }
}

inline void add_256(u64 out[4], const u64 a[4], const u64 b[4]) {
    u64 carry = 0;
    for (int i = 0; i < 4; ++i) {
        u128 s = (u128)a[i] + (u128)b[i] + (u128)carry;
        out[i] = (u64)s;
        carry = (u64)(s >> 64);
    }
}

inline PrimeMod make_prime_mod(u64 p0, u64 p1, u64 p2, u64 p3) {
    PrimeMod m{};
    m.p[0] = p0; m.p[1] = p1; m.p[2] = p2; m.p[3] = p3;
    u64 inv = 1;
    for (int i = 0; i < 6; ++i) inv = inv * (2ULL - p0 * inv);
    m.inv = ~inv + 1ULL;

    u64 cur[4] = {1, 0, 0, 0};
    for (int i = 0; i < 256; ++i) {
        add_256(cur, cur, cur);
        if (ge_256(cur, m.p)) sub_256(cur, cur, m.p);
    }
    for (int i = 0; i < 4; ++i) m.r1[i] = cur[i];
    for (int i = 0; i < 256; ++i) {
        add_256(cur, cur, cur);
        if (ge_256(cur, m.p)) sub_256(cur, cur, m.p);
    }
    for (int i = 0; i < 4; ++i) m.r2[i] = cur[i];
    return m;
}

static const PrimeMod FQ_MOD = make_prime_mod(
    0x3c208c16d87cfd47ULL, 0x97816a916871ca8dULL,
    0xb85045b68181585dULL, 0x30644e72e131a029ULL);

static const PrimeMod FR_MOD = make_prime_mod(
    0x43e1f593f0000001ULL, 0x2833e84879b97091ULL,
    0xb85045b68181585dULL, 0x30644e72e131a029ULL);

template <const PrimeMod* M>
struct Fp {
    u64 v[4];

    static inline Fp zero() { return Fp{{0, 0, 0, 0}}; }
    static inline Fp one() { return Fp{{M->r1[0], M->r1[1], M->r1[2], M->r1[3]}}; }

    inline bool is_zero() const { return (v[0] | v[1] | v[2] | v[3]) == 0; }
    inline bool operator==(const Fp& o) const {
        return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2] && v[3] == o.v[3];
    }
    inline bool operator!=(const Fp& o) const { return !(*this == o); }

    static inline Fp mont_mul(const Fp& a, const Fp& b) {
        u64 t[5] = {0, 0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            u64 carry = 0;
            u64 ai = a.v[i];
            for (int j = 0; j < 4; ++j) {
                u128 prod = (u128)ai * (u128)b.v[j] + (u128)t[j] + (u128)carry;
                t[j] = (u64)prod;
                carry = (u64)(prod >> 64);
            }
            u128 sum = (u128)t[4] + (u128)carry;
            t[4] = (u64)sum;

            u64 m = t[0] * M->inv;
            u128 c2 = (u128)m * (u128)M->p[0] + (u128)t[0];
            carry = (u64)(c2 >> 64);
            for (int j = 1; j < 4; ++j) {
                u128 s2 = (u128)m * (u128)M->p[j] + (u128)t[j] + (u128)carry;
                t[j - 1] = (u64)s2;
                carry = (u64)(s2 >> 64);
            }
            u128 s3 = (u128)t[4] + (u128)carry;
            t[3] = (u64)s3;
            t[4] = (u64)(s3 >> 64);
        }
        Fp res{{t[0], t[1], t[2], t[3]}};
        if (t[4] || ge_256(res.v, M->p)) sub_256(res.v, res.v, M->p);
        return res;
    }

    static inline Fp from_raw(const u64 raw[4]) {
        Fp tmp{{raw[0], raw[1], raw[2], raw[3]}};
        while (ge_256(tmp.v, M->p)) sub_256(tmp.v, tmp.v, M->p);
        Fp r2{{M->r2[0], M->r2[1], M->r2[2], M->r2[3]}};
        return mont_mul(tmp, r2);
    }

    static inline Fp from_u64(u64 x) {
        u64 raw[4] = {x, 0, 0, 0};
        return from_raw(raw);
    }

    static inline Fp from_le_bytes(const uint8_t bytes[32]) {
        u64 raw[4];
        for (int i = 0; i < 4; ++i) {
            u64 w = 0;
            for (int b = 0; b < 8; ++b) w |= ((u64)bytes[i * 8 + b]) << (8 * b);
            raw[i] = w;
        }
        return from_raw(raw);
    }

    inline void to_raw(u64 out[4]) const {
        Fp one_raw{{1, 0, 0, 0}};
        Fp r = mont_mul(*this, one_raw);
        for (int i = 0; i < 4; ++i) out[i] = r.v[i];
    }

    inline void to_le_bytes(uint8_t out[32]) const {
        u64 raw[4];
        to_raw(raw);
        for (int i = 0; i < 4; ++i) {
            for (int b = 0; b < 8; ++b) out[i * 8 + b] = (uint8_t)((raw[i] >> (8 * b)) & 0xFF);
        }
    }

    inline Fp operator+(const Fp& o) const {
        Fp r;
        add_256(r.v, v, o.v);
        if (ge_256(r.v, M->p)) sub_256(r.v, r.v, M->p);
        return r;
    }

    inline Fp operator-(const Fp& o) const {
        Fp r;
        if (ge_256(v, o.v)) sub_256(r.v, v, o.v);
        else {
            u64 tmp[4];
            add_256(tmp, v, M->p);
            sub_256(r.v, tmp, o.v);
        }
        return r;
    }

    inline Fp operator-() const {
        if (is_zero()) return *this;
        Fp r;
        sub_256(r.v, M->p, v);
        return r;
    }

    inline Fp operator*(const Fp& o) const { return mont_mul(*this, o); }
    inline Fp square() const { return mont_mul(*this, *this); }
    inline Fp& operator+=(const Fp& o) { *this = *this + o; return *this; }
    inline Fp& operator-=(const Fp& o) { *this = *this - o; return *this; }
    inline Fp& operator*=(const Fp& o) { *this = *this * o; return *this; }

    inline Fp pow_u256(const u64 exp[4]) const {
        Fp res = one();
        Fp base = *this;
        for (int i = 0; i < 4; ++i) {
            u64 e = exp[i];
            for (int b = 0; b < 64; ++b) {
                if (e & 1ULL) res *= base;
                base = base.square();
                e >>= 1;
            }
        }
        return res;
    }

    inline Fp inv() const {
        u64 pm2[4];
        u64 two[4] = {2, 0, 0, 0};
        sub_256(pm2, M->p, two);
        return pow_u256(pm2);
    }
};

using Fq = Fp<&FQ_MOD>;
using Fr = Fp<&FR_MOD>;

// ---------------------------------------------------------------------------
// BN254 G1 Curve Arithmetic: y^2 = x^3 + 3 (mod q)
// ---------------------------------------------------------------------------
struct G1Affine {
    Fq x, y;
    bool inf;
    static G1Affine identity() { return {Fq::zero(), Fq::zero(), true}; }
    bool is_on_curve() const {
        if (inf) return true;
        Fq b = Fq::from_u64(3);
        return y.square() == (x.square() * x + b);
    }
    G1Affine neg() const { return inf ? *this : G1Affine{x, -y, false}; }
    bool operator==(const G1Affine& o) const {
        if (inf != o.inf) return false;
        return inf || (x == o.x && y == o.y);
    }
    bool operator!=(const G1Affine& o) const { return !(*this == o); }
};

struct G1Jac {
    Fq X, Y, Z;
    static inline G1Jac identity() { return {Fq::one(), Fq::one(), Fq::zero()}; }
    static inline G1Jac from_affine(const G1Affine& a) {
        return a.inf ? identity() : G1Jac{a.x, a.y, Fq::one()};
    }
    inline bool is_inf() const { return Z.is_zero(); }

    inline G1Affine to_affine() const {
        if (is_inf()) return G1Affine::identity();
        Fq z_inv = Z.inv();
        Fq z2 = z_inv.square();
        Fq z3 = z2 * z_inv;
        return {X * z2, Y * z3, false};
    }

    inline G1Jac dbl() const {
        if (is_inf() || Y.is_zero()) return identity();
        Fq A = X.square(), B = Y.square(), C = B.square();
        Fq D = (X + B).square() - A - C; D = D + D;
        Fq E = A + A + A;
        Fq F = E.square();
        Fq X3 = F - (D + D);
        Fq C2 = C + C, C4 = C2 + C2, C8 = C4 + C4;
        Fq Y3 = E * (D - X3) - C8;
        Fq Z3 = Y * Z; Z3 = Z3 + Z3;
        return {X3, Y3, Z3};
    }

    inline G1Jac add_mixed(const G1Affine& q) const {
        if (q.inf) return *this;
        if (is_inf()) return from_affine(q);
        Fq Z1Z1 = Z.square();
        Fq U2 = q.x * Z1Z1;
        Fq S2 = q.y * Z * Z1Z1;
        Fq H = U2 - X, r = S2 - Y;
        if (H.is_zero()) return r.is_zero() ? dbl() : identity();
        Fq HH = H.square();
        Fq I = HH + HH; I = I + I;
        Fq J = H * I, r2 = r + r, V = X * I;
        Fq X3 = r2.square() - J - (V + V);
        Fq Y1J = Y * J;
        Fq Y3 = r2 * (V - X3) - (Y1J + Y1J);
        Fq Z3 = (Z + H).square() - Z1Z1 - HH;
        return {X3, Y3, Z3};
    }

    inline G1Jac add(const G1Jac& o) const {
        if (o.is_inf()) return *this;
        if (is_inf()) return o;
        Fq Z1Z1 = Z.square(), Z2Z2 = o.Z.square();
        Fq U1 = X * Z2Z2, U2 = o.X * Z1Z1;
        Fq S1 = Y * o.Z * Z2Z2, S2 = o.Y * Z * Z1Z1;
        Fq H = U2 - U1, r = S2 - S1;
        if (H.is_zero()) return r.is_zero() ? dbl() : identity();
        Fq I = (H + H).square();
        Fq J = H * I, r2 = r + r, V = U1 * I;
        Fq X3 = r2.square() - J - (V + V);
        Fq S1J = S1 * J;
        Fq Y3 = r2 * (V - X3) - (S1J + S1J);
        Fq Z3 = ((Z + o.Z).square() - Z1Z1 - Z2Z2) * H;
        return {X3, Y3, Z3};
    }

    inline G1Jac neg() const { return is_inf() ? *this : G1Jac{X, -Y, Z}; }
};

inline G1Jac scalar_mul_affine_raw(const G1Affine& P, const u64 s[4]) {
    if (P.inf || (s[0] | s[1] | s[2] | s[3]) == 0) return G1Jac::identity();
    if (s[1] == 0 && s[2] == 0 && s[3] == 0 && s[0] == 1) return G1Jac::from_affine(P);
    int top_limb = 3;
    while (top_limb > 0 && s[top_limb] == 0) --top_limb;
    int top_bit = 63 - __builtin_clzll(s[top_limb]);
    G1Jac acc = G1Jac::identity();
    for (int limb = top_limb; limb >= 0; --limb) {
        int start_b = (limb == top_limb) ? top_bit : 63;
        u64 w = s[limb];
        for (int b = start_b; b >= 0; --b) {
            if (!acc.is_inf()) acc = acc.dbl();
            if ((w >> b) & 1ULL) acc = acc.add_mixed(P);
        }
    }
    return acc;
}

inline G1Jac scalar_mul_affine(const G1Affine& P, const Fr& sc) {
    if (sc.is_zero() || P.inf) return G1Jac::identity();
    u64 raw[4], neg_raw[4];
    sc.to_raw(raw);
    sub_256(neg_raw, FR_MOD.p, raw);
    if (neg_raw[1] == 0 && neg_raw[2] == 0 && neg_raw[3] == 0 &&
        (raw[1] != 0 || raw[2] != 0 || raw[3] != 0 || neg_raw[0] < raw[0])) {
        return scalar_mul_affine_raw(P.neg(), neg_raw);
    }
    return scalar_mul_affine_raw(P, raw);
}

inline G1Affine hash_to_g1(const std::string& domain, uint32_t idx) {
    static const u64 QP1_DIV4[4] = {
        (0x3c208c16d87cfd48ULL >> 2) | (0x97816a916871ca8dULL << 62),
        (0x97816a916871ca8dULL >> 2) | (0xb85045b68181585dULL << 62),
        (0xb85045b68181585dULL >> 2) | (0x30644e72e131a029ULL << 62),
        (0x30644e72e131a029ULL >> 2)
    };
    const Fq b3 = Fq::from_u64(3);
    for (uint32_t ctr = 0; ctr < 10000; ++ctr) {
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, domain.data(), (CC_LONG)domain.size());
        CC_SHA256_Update(&ctx, &idx, sizeof(idx));
        CC_SHA256_Update(&ctx, &ctr, sizeof(ctr));
        CC_SHA256_Final(digest, &ctx);
        Fq x = Fq::from_le_bytes(digest);
        Fq rhs = x.square() * x + b3;
        Fq y = rhs.pow_u256(QP1_DIV4);
        if (y.square() == rhs) {
            G1Affine pt{x, y, false};
            assert(pt.is_on_curve());
            return pt;
        }
    }
    std::abort();
}

// ---------------------------------------------------------------------------
// SHA-256 Fiat-Shamir Transcript & Blinder PRG
// ---------------------------------------------------------------------------
struct Transcript {
    uint8_t state[32];
    Transcript(const std::string& label) {
        CC_SHA256(label.data(), (CC_LONG)label.size(), state);
    }
    void append_bytes(const void* data, size_t len) {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, state, 32);
        CC_SHA256_Update(&ctx, data, (CC_LONG)len);
        CC_SHA256_Final(state, &ctx);
    }
    void append_fr(const Fr& x) {
        uint8_t buf[32]; x.to_le_bytes(buf); append_bytes(buf, 32);
    }
    void append_g1(const G1Affine& P) {
        uint8_t buf[65]; buf[0] = P.inf ? 1 : 0;
        P.x.to_le_bytes(buf + 1); P.y.to_le_bytes(buf + 33);
        append_bytes(buf, 65);
    }
    Fr challenge_fr(const char* tag) {
        append_bytes(tag, std::strlen(tag));
        uint8_t tmp[32]; std::memcpy(tmp, state, 32); tmp[31] &= 0x1F;
        return Fr::from_le_bytes(tmp);
    }
};

inline Fr sample_blinder(uint64_t seed, uint64_t domain_id, uint32_t idx) {
    uint8_t digest[32];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char* tag = "ZeroFloatZKML_ZK_Blinder_v2";
    CC_SHA256_Update(&ctx, tag, 27);
    CC_SHA256_Update(&ctx, &seed, sizeof(seed));
    CC_SHA256_Update(&ctx, &domain_id, sizeof(domain_id));
    CC_SHA256_Update(&ctx, &idx, sizeof(idx));
    CC_SHA256_Final(digest, &ctx);
    digest[31] &= 0x1F;
    return Fr::from_le_bytes(digest);
}

inline uint32_t ceil_log2(uint32_t x) {
    if (x <= 1) return 1;
    uint32_t k = 0, v = 1;
    while (v < x) { v <<= 1; ++k; }
    return k;
}

std::vector<Fr> build_eq_table(const std::vector<Fr>& r) {
    size_t n = 1ULL << r.size();
    std::vector<Fr> tbl(n);
    tbl[0] = Fr::one();
    Fr one = Fr::one();
    for (size_t k = 0; k < r.size(); ++k) {
        size_t sz = 1ULL << k;
        Fr rk = r[k];
        Fr om = one - rk;
        for (size_t i = sz; i > 0; --i) {
            Fr v = tbl[i - 1];
            tbl[2 * (i - 1) + 1] = v * rk;
            tbl[2 * (i - 1)] = v * om;
        }
    }
    return tbl;
}

inline Fr dot_fr(const std::vector<Fr>& a, const std::vector<Fr>& b) {
    assert(a.size() == b.size());
    Fr acc = Fr::zero();
    for (size_t i = 0; i < a.size(); ++i) acc += a[i] * b[i];
    return acc;
}

// ---------------------------------------------------------------------------
// 5-Sub-Domain R1CS Instance Loader (Setting A: 3 domains; Setting B: 5 domains)
// ---------------------------------------------------------------------------
struct SparseEntry {
    uint32_t row;
    uint32_t col;
    Fr val;
};

struct SubDomain {
    std::string name;
    uint32_t slot_id;     // 0=pub, 1..4=committed
    uint32_t raw_len;
    uint32_t nu_k;        // ceil_log2(max(raw_len, 2))
    uint32_t len_pad;     // 2^{nu_k}
    uint32_t log_R, log_C, R, C;
    std::vector<Fr> vec;  // length len_pad
};

struct R1CSInstance {
    bool is_setting_b;
    uint32_t n_wires, n_cons;
    uint32_t n_pub, n_w, n_x, n_z1, n_z2;
    uint32_t mu, M_pad;
    uint32_t n_sel;       // 2 for Setting A (slots 0..2), 3 for Setting B (slots 0..4)
    uint32_t nu_sub;      // max nu_k across all slots
    uint32_t N_sub;       // 2^{nu_sub}
    uint32_t nu, N_full;  // nu = n_sel + nu_sub, N_full = 2^nu

    std::vector<SubDomain> domains; // domains[0] = Z_pub; domains[1..] = committed sub-domains
    std::vector<SparseEntry> A, B, C;
};

R1CSInstance load_binary_r1cs(const std::string& path) {
    std::ifstream fp(path, std::ios::binary);
    if (!fp) { std::cerr << "Failed to open R1CS file: " << path << "\n"; std::exit(1); }
    uint32_t hdr[10];
    if (!fp.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
        std::cerr << "Truncated R1CS header: " << path << "\n";
        std::exit(1);
    }

    R1CSInstance inst;
    inst.n_wires = hdr[0]; inst.n_cons = hdr[1];
    inst.n_pub = hdr[2]; inst.n_w = hdr[3]; inst.n_x = hdr[4];
    inst.n_z1 = hdr[5]; inst.n_z2 = hdr[6];
    uint32_t nnz_a = hdr[7], nnz_b = hdr[8], nnz_c = hdr[9];
    uint64_t wire_sum = (uint64_t)inst.n_pub + (uint64_t)inst.n_w + (uint64_t)inst.n_x + (uint64_t)inst.n_z1 + (uint64_t)inst.n_z2;
    if (wire_sum != (uint64_t)inst.n_wires) {
        std::cerr << "Invalid R1CS wire partition sum (" << wire_sum << " != " << inst.n_wires << ")\n";
        std::exit(1);
    }

    inst.is_setting_b = (inst.n_w > 0 || inst.n_x > 0);
    inst.mu = ceil_log2(inst.n_cons);
    if (inst.mu >= 31) {
        std::cerr << "R1CS constraint count too large (mu=" << inst.mu << ")\n";
        std::exit(1);
    }
    inst.M_pad = 1U << inst.mu;

    auto make_dom = [](const std::string& nm, uint32_t slot, uint32_t rlen) -> SubDomain {
        SubDomain sd;
        sd.name = nm; sd.slot_id = slot; sd.raw_len = rlen;
        sd.nu_k = ceil_log2(std::max(rlen, 2U));
        sd.len_pad = 1U << sd.nu_k;
        sd.log_R = sd.nu_k / 2;
        sd.log_C = sd.nu_k - sd.log_R;
        sd.R = 1U << sd.log_R;
        sd.C = 1U << sd.log_C;
        sd.vec.assign(sd.len_pad, Fr::zero());
        return sd;
    };

    if (!inst.is_setting_b) {
        inst.n_sel = 2;
        inst.domains.push_back(make_dom("Z_pub", 0, inst.n_pub));
        inst.domains.push_back(make_dom("Z_1",   1, inst.n_z1));
        inst.domains.push_back(make_dom("Z_2",   2, inst.n_z2));
    } else {
        inst.n_sel = 3;
        inst.domains.push_back(make_dom("Z_pub", 0, inst.n_pub));
        inst.domains.push_back(make_dom("Z_W",   1, inst.n_w));
        inst.domains.push_back(make_dom("Z_X",   2, inst.n_x));
        inst.domains.push_back(make_dom("Z_1",   3, inst.n_z1));
        inst.domains.push_back(make_dom("Z_2",   4, inst.n_z2));
    }

    inst.nu_sub = 1;
    for (const auto& d : inst.domains) inst.nu_sub = std::max(inst.nu_sub, d.nu_k);
    if (inst.n_sel + inst.nu_sub >= 31) {
        std::cerr << "R1CS witness domain too large (nu=" << (inst.n_sel + inst.nu_sub) << ")\n";
        std::exit(1);
    }
    inst.N_sub = 1U << inst.nu_sub;
    inst.nu = inst.n_sel + inst.nu_sub;
    inst.N_full = 1U << inst.nu;

    // Map flat exported wire ID -> (slot_id, offset)
    std::vector<uint32_t> flat_to_full(inst.n_wires);
    uint8_t buf[32];
    uint32_t cursor = 0;
    auto read_block = [&](uint32_t dom_idx, uint32_t count) {
        SubDomain& sd = inst.domains[dom_idx];
        for (uint32_t i = 0; i < count; ++i) {
            if (!fp.read(reinterpret_cast<char*>(buf), 32)) {
                std::cerr << "Truncated R1CS witness block in " << path << "\n";
                std::exit(1);
            }
            sd.vec[i] = Fr::from_le_bytes(buf);
            flat_to_full[cursor++] = sd.slot_id * inst.N_sub + i;
        }
    };

    if (!inst.is_setting_b) {
        read_block(0, inst.n_pub);
        read_block(1, inst.n_z1);
        read_block(2, inst.n_z2);
    } else {
        read_block(0, inst.n_pub);
        read_block(1, inst.n_w);
        read_block(2, inst.n_x);
        read_block(3, inst.n_z1);
        read_block(4, inst.n_z2);
    }
    assert(cursor == inst.n_wires);

    auto read_mat = [&](uint32_t nnz, std::vector<SparseEntry>& out) {
        out.resize(nnz);
        for (uint32_t k = 0; k < nnz; ++k) {
            uint32_t rc[2];
            if (!fp.read(reinterpret_cast<char*>(rc), 8) || !fp.read(reinterpret_cast<char*>(buf), 32)) {
                std::cerr << "Truncated R1CS sparse matrix in " << path << "\n";
                std::exit(1);
            }
            if (rc[0] >= inst.M_pad || rc[1] >= inst.n_wires) {
                std::cerr << "Out-of-bounds R1CS entry (row=" << rc[0] << ", col=" << rc[1] << ")\n";
                std::exit(1);
            }
            out[k] = {rc[0], flat_to_full[rc[1]], Fr::from_le_bytes(buf)};
        }
    };
    read_mat(nnz_a, inst.A);
    read_mat(nnz_b, inst.B);
    read_mat(nnz_c, inst.C);
    return inst;
}

// ---------------------------------------------------------------------------
// Transparent BN254 G1 Pedersen Generators
// ---------------------------------------------------------------------------
struct HyraxGens {
    std::vector<G1Affine> G;
    G1Affine H;
};

HyraxGens setup_hyrax_gens(uint32_t max_C) {
    HyraxGens hg;
    hg.G.resize(max_C);
    unsigned n_threads = std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            for (uint32_t j = t; j < max_C; j += n_threads) {
                hg.G[j] = hash_to_g1("ZeroFloatZKML_Hyrax_BN254_G1_G", j);
            }
        });
    }
    for (auto& th : threads) th.join();
    hg.H = hash_to_g1("ZeroFloatZKML_Hyrax_BN254_G1_H", 0);
    return hg;
}

// Parallel Pedersen commitment to a vector with blinding factor
G1Affine pedersen_commit_vec(const HyraxGens& hg, const std::vector<Fr>& v, const Fr& rho, bool parallel = false) {
    assert(v.size() <= hg.G.size());
    if (!parallel || v.size() < 64) {
        G1Jac acc = scalar_mul_affine(hg.H, rho);
        for (size_t j = 0; j < v.size(); ++j) {
            if (!v[j].is_zero()) acc = acc.add(scalar_mul_affine(hg.G[j], v[j]));
        }
        return acc.to_affine();
    }
    unsigned n_threads = std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
    std::vector<G1Jac> parts(n_threads, G1Jac::identity());
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            G1Jac loc = (t == 0) ? scalar_mul_affine(hg.H, rho) : G1Jac::identity();
            for (size_t j = t; j < v.size(); j += n_threads) {
                if (!v[j].is_zero()) loc = loc.add(scalar_mul_affine(hg.G[j], v[j]));
            }
            parts[t] = loc;
        });
    }
    for (auto& th : threads) th.join();
    G1Jac tot = G1Jac::identity();
    for (const auto& p : parts) tot = tot.add(p);
    return tot.to_affine();
}

inline G1Affine pedersen_commit_scalar(const HyraxGens& hg, const Fr& x, const Fr& rho) {
    return scalar_mul_affine(hg.G[0], x).add(scalar_mul_affine(hg.H, rho)).to_affine();
}

void hyrax_commit_subdomain(
    const HyraxGens& hg,
    const SubDomain& sd,
    uint64_t seed,
    uint64_t dom_tag,
    std::vector<G1Affine>& commits_out,
    std::vector<Fr>& rhos_out
) {
    commits_out.resize(sd.R);
    rhos_out.resize(sd.R);
    for (uint32_t i = 0; i < sd.R; ++i) rhos_out[i] = sample_blinder(seed, dom_tag, i);

    unsigned n_threads = std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
    if (sd.R < 8) n_threads = 1;
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            for (uint32_t i = t; i < sd.R; i += n_threads) {
                G1Jac acc = scalar_mul_affine(hg.H, rhos_out[i]);
                size_t row_off = (size_t)i * sd.C;
                for (uint32_t j = 0; j < sd.C; ++j) {
                    const Fr& w = sd.vec[row_off + j];
                    if (w.is_zero()) continue;
                    u64 raw[4]; w.to_raw(raw);
                    if (raw[1] == 0 && raw[2] == 0 && raw[3] == 0 && raw[0] == 1) {
                        acc = acc.add_mixed(hg.G[j]);
                    } else {
                        acc = acc.add(scalar_mul_affine(hg.G[j], w));
                    }
                }
                commits_out[i] = acc.to_affine();
            }
        });
    }
    for (auto& th : threads) th.join();
}

// ---------------------------------------------------------------------------
// Separable Low-Degree ZK Sumcheck Masking Polynomials (Wahby et al. §4.1)
// g(X_0..X_{k-1}) = a_0 + sum_{j=0}^{k-1} sum_{t=1}^{deg} a_{j,t} X_j^t
// ---------------------------------------------------------------------------
std::vector<Fr> mask_sum_weights(uint32_t k_vars, uint32_t deg) {
    // S_g = 2^k * a_0 + 2^{k-1} * sum_{j,t} a_{j,t}
    assert(k_vars >= 1 && k_vars < 64);
    Fr p_k = Fr::from_u64(1ULL << k_vars);
    Fr p_km1 = Fr::from_u64(1ULL << (k_vars - 1));
    std::vector<Fr> w(1 + k_vars * deg, p_km1);
    w[0] = p_k;
    return w;
}

std::vector<Fr> mask_eval_weights(const std::vector<Fr>& r, uint32_t deg) {
    // g(r) = a_0 + sum_{j,t} a_{j,t} r_j^t
    std::vector<Fr> phi(1 + r.size() * deg);
    phi[0] = Fr::one();
    for (size_t j = 0; j < r.size(); ++j) {
        Fr pw = r[j];
        for (uint32_t t = 1; t <= deg; ++t) {
            phi[1 + j * deg + (t - 1)] = pw;
            pw *= r[j];
        }
    }
    return phi;
}

// Compute round-j univariate evaluations g_j(0), g_j(1), ..., g_j(deg)
void mask_round_evals(
    const std::vector<Fr>& a,
    uint32_t k_vars,
    uint32_t deg,
    uint32_t rd,
    const Fr& c_pref,
    const Fr& suf_half_sum,
    Fr out_evals[4]
) {
    Fr scale = Fr::from_u64(1ULL << (k_vars - 1 - rd));
    Fr base = c_pref + suf_half_sum;
    for (uint32_t x = 0; x <= deg; ++x) {
        Fr xf = Fr::from_u64(x);
        Fr val = base;
        Fr pw = xf;
        for (uint32_t t = 1; t <= deg; ++t) {
            val += a[1 + rd * deg + (t - 1)] * pw;
            pw *= xf;
        }
        out_evals[x] = scale * val;
    }
}

// ---------------------------------------------------------------------------
// Complete Full-ZK Two-Phase Spartan-NIZK + Hiding HVZK Hyrax Proof
// ---------------------------------------------------------------------------
struct FullZKSpartanHyraxProof {
    // Disjoint sub-domain commitments (index matches inst.domains[1..])
    std::vector<std::vector<G1Affine>> dom_commits;

    // Full-ZK Outer Sumcheck (deg 3, mu rounds)
    G1Affine C_g_out;
    Fr S_g_out;
    std::vector<std::array<Fr, 4>> outer_polys;
    // Hidden endpoint commitments (NO clear v_A, v_B, v_C!)
    G1Affine C_vA, C_vB, C_vC, C_vAB, C_g1;
    // 3-move perfect HVZK Outer Endpoint Sigma Proof:
    G1Affine R_A, R_AB, R_eq_out, R_g_out, R_g1;
    Fr r_S_g_out;
    Fr hat_vA, hat_rhoA, hat_rhoMul, hat_rhoEqOut, hat_rhoGOut, hat_rhoG1;
    std::vector<Fr> hat_a_out;

    // Full-ZK Inner Sumcheck (deg 2, nu rounds)
    G1Affine C_g_in, C_S_g_in;
    Fr T_in_blinded; // Perfectly uniform: (rA vA + rB vB + rC vC) + rho2 * S_{g_in}
    // 3-move Schnorr proof for T_in_blinded consistency with C_T_in + rho2 * C_S_g_in:
    G1Affine R_in_claim;
    Fr hat_rho_in_claim;
    std::vector<std::array<Fr, 3>> inner_polys;

    // Step 5: Combined Perfect HVZK BN254 G1 Hyrax + Inner-Mask Opening (NO clear v_priv!)
    std::vector<G1Affine> T1_doms;
    G1Affine T_g_in, T_S_g_in;
    Fr t_comb;
    std::vector<std::vector<Fr>> z_hat_doms;
    std::vector<Fr> rho_hat_doms;
    std::vector<Fr> b_hat_in;
    Fr rho_hat_g_in, rho_hat_S2;

    size_t compressed_proof_bytes(bool exclude_offline_cw) const {
        // Compressed BN254 G1 = 32 bytes; Fr = 32 bytes.
        size_t n_g1 = 0, n_fr = 0;
        for (size_t idx = 0; idx < dom_commits.size(); ++idx) {
            if (exclude_offline_cw && idx == 0) continue; // C_W is pre-committed offline in Setting B!
            n_g1 += dom_commits[idx].size();
        }
        // Outer ZK
        n_g1 += 1 + 5 + 5; // C_g_out + 5 endpoint commits + 5 Sigma R's
        n_fr += 1 + outer_polys.size() * 3 + 1 + 6 + hat_a_out.size();
        // Inner ZK
        n_g1 += 2 + 1;     // C_g_in, C_S_g_in, R_in_claim
        n_fr += 1 + 1 + inner_polys.size() * 2;
        // Step 5 combined opening
        n_g1 += T1_doms.size() + 2;
        n_fr += 1 + rho_hat_doms.size() + b_hat_in.size() + 2;
        for (const auto& zh : z_hat_doms) n_fr += zh.size();
        return (n_g1 + n_fr) * 32;
    }
};

inline Fr eval_deg3(const std::array<Fr, 4>& y, const Fr& x) {
    static const Fr inv2 = Fr::from_u64(2).inv();
    static const Fr inv6 = Fr::from_u64(6).inv();
    Fr one = Fr::one(), two = Fr::from_u64(2), three = Fr::from_u64(3);
    Fr x0 = x, x1 = x - one, x2 = x - two, x3 = x - three;
    return y[0] * (-(x1 * x2 * x3) * inv6) + y[1] * ((x0 * x2 * x3) * inv2)
         + y[2] * (-(x0 * x1 * x3) * inv2) + y[3] * ((x0 * x1 * x2) * inv6);
}

inline Fr eval_deg2(const std::array<Fr, 3>& y, const Fr& x) {
    static const Fr inv2 = Fr::from_u64(2).inv();
    Fr one = Fr::one(), two = Fr::from_u64(2);
    Fr x0 = x, x1 = x - one, x2 = x - two;
    return y[0] * ((x1 * x2) * inv2) + y[1] * (-(x0 * x2)) + y[2] * ((x0 * x1) * inv2);
}

struct ProverTimings {
    double offline_cw_ms = 0.0;
    double online_commit_ms = 0.0;
    double outer_zk_ms = 0.0;
    double inner_zk_ms = 0.0;
    double open_zk_ms = 0.0;
    double online_total_ms() const { return online_commit_ms + outer_zk_ms + inner_zk_ms + open_zk_ms; }
};

struct VerifierTimings {
    double zk_sc_and_sigma_ms = 0.0;
    double sparse_eval_ms = 0.0;
    double hyrax_g1_open_ms = 0.0;
    double total_ms() const { return zk_sc_and_sigma_ms + sparse_eval_ms + hyrax_g1_open_ms; }
};

FullZKSpartanHyraxProof prove_full_zk(
    const R1CSInstance& inst,
    const HyraxGens& hg,
    uint64_t seed,
    ProverTimings& tm
) {
    using clk = std::chrono::steady_clock;
    FullZKSpartanHyraxProof prf;
    size_t n_comm = inst.domains.size() - 1;
    prf.dom_commits.resize(n_comm);
    std::vector<std::vector<Fr>> dom_rhos(n_comm);

    // ------------------------------------------------------------------
    // Phase 0 (Offline C_W in Setting B) & Phase 1/2 Online Commitments
    // ------------------------------------------------------------------
    for (size_t c_idx = 0; c_idx < n_comm; ++c_idx) {
        const SubDomain& sd = inst.domains[c_idx + 1];
        auto tc0 = clk::now();
        hyrax_commit_subdomain(hg, sd, seed, 100 + c_idx, prf.dom_commits[c_idx], dom_rhos[c_idx]);
        auto tc1 = clk::now();
        double dt = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        if (inst.is_setting_b && c_idx == 0) tm.offline_cw_ms = dt; // C_W offline
        else tm.online_commit_ms += dt;
    }

    // Strict Two-Phase Transcript Binding:
    //   1. Absorb public config + public I/O + Offline C_W + Phase-1 (C_X, C_1)
    //   2. Derive Step-2 challenge binding point (Freivalds)
    //   3. Absorb Phase-2 C_2 (auxiliary Freivalds products committed AFTER Step-2 challenges)
    Transcript tr("ZeroFloatZKML_FullZK_2Phase_Spartan_Hyrax_BN254_v2");
    tr.append_bytes(&inst.n_cons, sizeof(inst.n_cons));
    tr.append_bytes(&inst.n_pub, sizeof(inst.n_pub));
    for (uint32_t i = 0; i < inst.n_pub; ++i) tr.append_fr(inst.domains[0].vec[i]);
    for (size_t c_idx = 0; c_idx + 1 < n_comm; ++c_idx) {
        for (const auto& P : prf.dom_commits[c_idx]) tr.append_g1(P);
    }
    (void)tr.challenge_fr("phase2_freivalds_bind");
    for (const auto& P : prf.dom_commits[n_comm - 1]) tr.append_g1(P);

    // ------------------------------------------------------------------
    // Phase 3: Full-ZK Masked Outer Sumcheck (deg 3, mu rounds)
    // ------------------------------------------------------------------
    auto to0 = clk::now();
    std::vector<Fr> tau(inst.mu);
    for (uint32_t k = 0; k < inst.mu; ++k) tau[k] = tr.challenge_fr("tau");

    // Sample uniform deg-3 masking polynomial g_out(X)
    uint32_t n_a_out = 1 + 3 * inst.mu;
    std::vector<Fr> a_out(n_a_out);
    for (uint32_t u = 0; u < n_a_out; ++u) a_out[u] = sample_blinder(seed, 200, u);
    Fr rho_g_out = sample_blinder(seed, 201, 0);
    std::vector<Fr> gamma_out = mask_sum_weights(inst.mu, 3);
    prf.S_g_out = dot_fr(a_out, gamma_out);
    prf.C_g_out = pedersen_commit_vec(hg, a_out, rho_g_out);

    tr.append_g1(prf.C_g_out);
    tr.append_fr(prf.S_g_out);
    Fr rho1 = tr.challenge_fr("zk_rho1");

    // Build Z_full lookup
    std::vector<Fr> Z_full(inst.N_full, Fr::zero());
    for (const auto& sd : inst.domains) {
        size_t off = (size_t)sd.slot_id * inst.N_sub;
        for (size_t i = 0; i < sd.len_pad; ++i) Z_full[off + i] = sd.vec[i];
    }

    std::vector<Fr> Az(inst.M_pad, Fr::zero()), Bz(inst.M_pad, Fr::zero()), Cz(inst.M_pad, Fr::zero());
    for (const auto& e : inst.A) Az[e.row] += e.val * Z_full[e.col];
    for (const auto& e : inst.B) Bz[e.row] += e.val * Z_full[e.col];
    for (const auto& e : inst.C) Cz[e.row] += e.val * Z_full[e.col];

    std::vector<Fr> eq_tau = build_eq_table(tau);
    std::vector<Fr> rx(inst.mu);
    prf.outer_polys.resize(inst.mu);

    Fr inv2 = Fr::from_u64(2).inv();
    // Suffix sums of (a_{m,1}+a_{m,2}+a_{m,3})
    std::vector<Fr> suf_out(inst.mu + 1, Fr::zero());
    for (int m = (int)inst.mu - 1; m >= 0; --m) {
        suf_out[m] = suf_out[m + 1] + a_out[1 + 3 * m] + a_out[2 + 3 * m] + a_out[3 + 3 * m];
    }

    Fr c_pref_out = a_out[0];
    size_t half = inst.M_pad;
    for (uint32_t rd = 0; rd < inst.mu; ++rd) {
        half >>= 1;
        Fr s0 = Fr::zero(), s1 = Fr::zero(), s2 = Fr::zero(), s3 = Fr::zero();
        for (size_t i = 0; i < half; ++i) {
            Fr e0 = eq_tau[i], e1 = eq_tau[i + half];
            Fr a0 = Az[i], a1 = Az[i + half];
            Fr b0 = Bz[i], b1 = Bz[i + half];
            Fr c0 = Cz[i], c1 = Cz[i + half];
            s0 += e0 * (a0 * b0 - c0);
            s1 += e1 * (a1 * b1 - c1);
            Fr de = e1 - e0, da = a1 - a0, db = b1 - b0, dc = c1 - c0;
            Fr e2 = e1 + de, a2 = a1 + da, b2 = b1 + db, c2 = c1 + dc;
            s2 += e2 * (a2 * b2 - c2);
            Fr e3 = e2 + de, a3 = a2 + da, b3 = b2 + db, c3 = c2 + dc;
            s3 += e3 * (a3 * b3 - c3);
        }
        Fr ge[4];
        mask_round_evals(a_out, inst.mu, 3, rd, c_pref_out, suf_out[rd + 1] * inv2, ge);
        s0 += rho1 * ge[0]; s1 += rho1 * ge[1]; s2 += rho1 * ge[2]; s3 += rho1 * ge[3];
        prf.outer_polys[rd] = {s0, s1, s2, s3};
        tr.append_fr(s0); tr.append_fr(s1); tr.append_fr(s2); tr.append_fr(s3);
        Fr r = tr.challenge_fr("rx");
        rx[rd] = r;
        Fr r2 = r * r, r3 = r2 * r;
        c_pref_out += a_out[1 + 3 * rd] * r + a_out[2 + 3 * rd] * r2 + a_out[3 + 3 * rd] * r3;
        for (size_t i = 0; i < half; ++i) {
            eq_tau[i] += r * (eq_tau[i + half] - eq_tau[i]);
            Az[i] += r * (Az[i + half] - Az[i]);
            Bz[i] += r * (Bz[i + half] - Bz[i]);
            Cz[i] += r * (Cz[i + half] - Cz[i]);
        }
    }

    // Hidden Outer Endpoint Commitments (v_A, v_B, v_C, v_AB, g_1 = g_out(rx))
    Fr vA = Az[0], vB = Bz[0], vC = Cz[0], vAB = vA * vB;
    std::vector<Fr> phi_out = mask_eval_weights(rx, 3);
    Fr g1_val = dot_fr(a_out, phi_out);
    Fr rhoA = sample_blinder(seed, 210, 0), rhoB = sample_blinder(seed, 210, 1);
    Fr rhoC = sample_blinder(seed, 210, 2), rhoAB = sample_blinder(seed, 210, 3);
    Fr rhoG1 = sample_blinder(seed, 210, 4);

    prf.C_vA = pedersen_commit_scalar(hg, vA, rhoA);
    prf.C_vB = pedersen_commit_scalar(hg, vB, rhoB);
    prf.C_vC = pedersen_commit_scalar(hg, vC, rhoC);
    prf.C_vAB = pedersen_commit_scalar(hg, vAB, rhoAB);
    prf.C_g1 = pedersen_commit_scalar(hg, g1_val, rhoG1);

    tr.append_g1(prf.C_vA); tr.append_g1(prf.C_vB); tr.append_g1(prf.C_vC);
    tr.append_g1(prf.C_vAB); tr.append_g1(prf.C_g1);

    // 3-Move Perfect HVZK Outer Endpoint Sigma Proof
    Fr eq_val = eq_tau[0];
    Fr rhoMul = rhoAB - vA * rhoB;
    Fr rhoEqOut = eq_val * (rhoAB - rhoC) + rho1 * rhoG1;

    Fr tvA = sample_blinder(seed, 220, 0), trhoA = sample_blinder(seed, 220, 1);
    Fr trhoMul = sample_blinder(seed, 220, 2), trhoEqOut = sample_blinder(seed, 220, 3);
    Fr trhoGOut = sample_blinder(seed, 220, 4), trhoG1 = sample_blinder(seed, 220, 5);
    std::vector<Fr> ta_out(n_a_out);
    for (uint32_t u = 0; u < n_a_out; ++u) ta_out[u] = sample_blinder(seed, 221, u);

    prf.R_A = pedersen_commit_scalar(hg, tvA, trhoA);
    prf.R_AB = scalar_mul_affine(prf.C_vB, tvA).add(scalar_mul_affine(hg.H, trhoMul)).to_affine();
    prf.R_eq_out = scalar_mul_affine(hg.H, trhoEqOut).to_affine();
    prf.R_g_out = pedersen_commit_vec(hg, ta_out, trhoGOut);
    prf.R_g1 = pedersen_commit_scalar(hg, dot_fr(ta_out, phi_out), trhoG1);
    prf.r_S_g_out = dot_fr(ta_out, gamma_out);

    tr.append_g1(prf.R_A); tr.append_g1(prf.R_AB); tr.append_g1(prf.R_eq_out);
    tr.append_g1(prf.R_g_out); tr.append_g1(prf.R_g1); tr.append_fr(prf.r_S_g_out);
    Fr c_out = tr.challenge_fr("outer_sigma_c");

    prf.hat_vA = tvA + c_out * vA;
    prf.hat_rhoA = trhoA + c_out * rhoA;
    prf.hat_rhoMul = trhoMul + c_out * rhoMul;
    prf.hat_rhoEqOut = trhoEqOut + c_out * rhoEqOut;
    prf.hat_rhoGOut = trhoGOut + c_out * rho_g_out;
    prf.hat_rhoG1 = trhoG1 + c_out * rhoG1;
    prf.hat_a_out.resize(n_a_out);
    for (uint32_t u = 0; u < n_a_out; ++u) prf.hat_a_out[u] = ta_out[u] + c_out * a_out[u];

    auto to1 = clk::now();
    tm.outer_zk_ms = std::chrono::duration<double, std::milli>(to1 - to0).count();

    // ------------------------------------------------------------------
    // Phase 4: Full-ZK Masked Inner Sumcheck (deg 2, nu rounds)
    // ------------------------------------------------------------------
    auto ti0 = clk::now();
    Fr rA = tr.challenge_fr("rA"), rB = tr.challenge_fr("rB"), rC = tr.challenge_fr("rC");

    // Sample uniform deg-2 masking polynomial g_in(Y)
    uint32_t n_b_in = 1 + 2 * inst.nu;
    std::vector<Fr> b_in(n_b_in);
    for (uint32_t u = 0; u < n_b_in; ++u) b_in[u] = sample_blinder(seed, 300, u);
    Fr rho_g_in = sample_blinder(seed, 301, 0), rho_S2 = sample_blinder(seed, 301, 1);
    std::vector<Fr> gamma_in = mask_sum_weights(inst.nu, 2);
    Fr S_g_in = dot_fr(b_in, gamma_in);

    prf.C_g_in = pedersen_commit_vec(hg, b_in, rho_g_in);
    prf.C_S_g_in = pedersen_commit_scalar(hg, S_g_in, rho_S2);
    tr.append_g1(prf.C_g_in); tr.append_g1(prf.C_S_g_in);
    Fr rho2 = tr.challenge_fr("zk_rho2");

    // Blinded inner target claim T'_in = (rA*vA + rB*vB + rC*vC) + rho2*S_g_in (uniform!)
    Fr T_in = rA * vA + rB * vB + rC * vC;
    Fr rho_T_in = rA * rhoA + rB * rhoB + rC * rhoC;
    prf.T_in_blinded = T_in + rho2 * S_g_in;
    Fr rho_in_claim = rho_T_in + rho2 * rho_S2;

    Fr trho_ic = sample_blinder(seed, 302, 0);
    prf.R_in_claim = scalar_mul_affine(hg.H, trho_ic).to_affine();
    tr.append_fr(prf.T_in_blinded); tr.append_g1(prf.R_in_claim);
    Fr c_ic = tr.challenge_fr("inner_claim_c");
    prf.hat_rho_in_claim = trho_ic + c_ic * rho_in_claim;

    // Build M_rx(y) = sum_x eq(rx, x) (rA A + rB B + rC C)
    std::vector<Fr> eq_rx = build_eq_table(rx);
    std::vector<Fr> M_eval(inst.N_full, Fr::zero());
    for (const auto& e : inst.A) M_eval[e.col] += rA * eq_rx[e.row] * e.val;
    for (const auto& e : inst.B) M_eval[e.col] += rB * eq_rx[e.row] * e.val;
    for (const auto& e : inst.C) M_eval[e.col] += rC * eq_rx[e.row] * e.val;

    std::vector<Fr> Z_eval = Z_full;
    std::vector<Fr> ry(inst.nu);
    prf.inner_polys.resize(inst.nu);

    std::vector<Fr> suf_in(inst.nu + 1, Fr::zero());
    for (int m = (int)inst.nu - 1; m >= 0; --m) {
        suf_in[m] = suf_in[m + 1] + b_in[1 + 2 * m] + b_in[2 + 2 * m];
    }

    Fr c_pref_in = b_in[0];
    size_t half_y = inst.N_full;
    for (uint32_t rd = 0; rd < inst.nu; ++rd) {
        half_y >>= 1;
        Fr s0 = Fr::zero(), s1 = Fr::zero(), s2 = Fr::zero();
        for (size_t i = 0; i < half_y; ++i) {
            Fr m0 = M_eval[i], m1 = M_eval[i + half_y];
            Fr z0 = Z_eval[i], z1 = Z_eval[i + half_y];
            s0 += m0 * z0;
            s1 += m1 * z1;
            Fr m2 = m1 + (m1 - m0), z2 = z1 + (z1 - z0);
            s2 += m2 * z2;
        }
        Fr ge[4];
        mask_round_evals(b_in, inst.nu, 2, rd, c_pref_in, suf_in[rd + 1] * inv2, ge);
        s0 += rho2 * ge[0]; s1 += rho2 * ge[1]; s2 += rho2 * ge[2];
        prf.inner_polys[rd] = {s0, s1, s2};
        tr.append_fr(s0); tr.append_fr(s1); tr.append_fr(s2);
        Fr r = tr.challenge_fr("ry");
        ry[rd] = r;
        c_pref_in += b_in[1 + 2 * rd] * r + b_in[2 + 2 * rd] * (r * r);
        for (size_t i = 0; i < half_y; ++i) {
            M_eval[i] += r * (M_eval[i + half_y] - M_eval[i]);
            Z_eval[i] += r * (Z_eval[i + half_y] - Z_eval[i]);
        }
    }
    Fr v_M = M_eval[0];
    auto ti1 = clk::now();
    tm.inner_zk_ms = std::chrono::duration<double, std::milli>(ti1 - ti0).count();

    // ------------------------------------------------------------------
    // Phase 5: Combined Perfect HVZK BN254 G1 Hyrax + Mask Opening
    // (ZERO witness evaluations revealed in the clear!)
    // ------------------------------------------------------------------
    auto top0 = clk::now();
    std::vector<Fr> r_sel(ry.begin(), ry.begin() + inst.n_sel);
    std::vector<Fr> r_rest(ry.begin() + inst.n_sel, ry.end());
    std::vector<Fr> chi = build_eq_table(r_sel);
    std::vector<Fr> phi_in = mask_eval_weights(ry, 2);

    Fr one = Fr::one();
    auto zero_pad_factor = [&](uint32_t nu_k) -> Fr {
        Fr prod = one;
        for (uint32_t b = 0; b < inst.nu_sub - nu_k; ++b) prod *= (one - r_rest[b]);
        return prod;
    };

    prf.T1_doms.resize(n_comm);
    prf.z_hat_doms.resize(n_comm);
    prf.rho_hat_doms.resize(n_comm);

    std::vector<std::vector<Fr>> z_combs(n_comm), d_vecs(n_comm);
    std::vector<Fr> rho_combs(n_comm), deltas(n_comm);
    Fr t_comb = Fr::zero();

    for (size_t c_idx = 0; c_idx < n_comm; ++c_idx) {
        const SubDomain& sd = inst.domains[c_idx + 1];
        uint32_t off_b = inst.nu_sub - sd.nu_k;
        std::vector<Fr> r_L(r_rest.begin() + off_b, r_rest.begin() + off_b + sd.log_R);
        std::vector<Fr> r_R(r_rest.begin() + off_b + sd.log_R, r_rest.end());
        std::vector<Fr> L_vec = build_eq_table(r_L);
        std::vector<Fr> R_vec = build_eq_table(r_R);

        z_combs[c_idx].assign(sd.C, Fr::zero());
        Fr rc = Fr::zero();
        for (uint32_t i = 0; i < sd.R; ++i) {
            const Fr& li = L_vec[i];
            rc += li * dom_rhos[c_idx][i];
            size_t roff = (size_t)i * sd.C;
            for (uint32_t j = 0; j < sd.C; ++j) {
                if (!sd.vec[roff + j].is_zero()) z_combs[c_idx][j] += li * sd.vec[roff + j];
            }
        }
        rho_combs[c_idx] = rc;

        d_vecs[c_idx].resize(sd.C);
        for (uint32_t j = 0; j < sd.C; ++j) d_vecs[c_idx][j] = sample_blinder(seed, 400 + c_idx, j);
        deltas[c_idx] = sample_blinder(seed, 450 + c_idx, 0);
        prf.T1_doms[c_idx] = pedersen_commit_vec(hg, d_vecs[c_idx], deltas[c_idx], true);

        Fr alpha_k = v_M * chi[sd.slot_id] * zero_pad_factor(sd.nu_k);
        t_comb += alpha_k * dot_fr(d_vecs[c_idx], R_vec);
    }

    std::vector<Fr> tb_in(n_b_in);
    for (uint32_t u = 0; u < n_b_in; ++u) tb_in[u] = sample_blinder(seed, 480, u);
    Fr trho_g2 = sample_blinder(seed, 481, 0), trho_S2 = sample_blinder(seed, 481, 1);
    prf.T_g_in = pedersen_commit_vec(hg, tb_in, trho_g2);
    prf.T_S_g_in = pedersen_commit_scalar(hg, dot_fr(tb_in, gamma_in), trho_S2);
    t_comb += rho2 * dot_fr(tb_in, phi_in);
    prf.t_comb = t_comb;

    for (const auto& P : prf.T1_doms) tr.append_g1(P);
    tr.append_g1(prf.T_g_in); tr.append_g1(prf.T_S_g_in); tr.append_fr(prf.t_comb);
    Fr c_fin = tr.challenge_fr("final_zk_open_c");

    for (size_t c_idx = 0; c_idx < n_comm; ++c_idx) {
        size_t C = z_combs[c_idx].size();
        prf.z_hat_doms[c_idx].resize(C);
        for (size_t j = 0; j < C; ++j) prf.z_hat_doms[c_idx][j] = d_vecs[c_idx][j] + c_fin * z_combs[c_idx][j];
        prf.rho_hat_doms[c_idx] = deltas[c_idx] + c_fin * rho_combs[c_idx];
    }
    prf.b_hat_in.resize(n_b_in);
    for (uint32_t u = 0; u < n_b_in; ++u) prf.b_hat_in[u] = tb_in[u] + c_fin * b_in[u];
    prf.rho_hat_g_in = trho_g2 + c_fin * rho_g_in;
    prf.rho_hat_S2 = trho_S2 + c_fin * rho_S2;

    auto top1 = clk::now();
    tm.open_zk_ms = std::chrono::duration<double, std::milli>(top1 - top0).count();
    return prf;
}

bool verify_full_zk(
    const R1CSInstance& inst,
    const HyraxGens& hg,
    const FullZKSpartanHyraxProof& prf,
    VerifierTimings& vt
) {
    using clk = std::chrono::steady_clock;
    auto tv0 = clk::now();

    if (inst.domains.size() < 2) return false;
    size_t n_comm = inst.domains.size() - 1;
    if (prf.dom_commits.size() != n_comm || prf.T1_doms.size() != n_comm ||
        prf.z_hat_doms.size() != n_comm || prf.rho_hat_doms.size() != n_comm) return false;
    if (prf.outer_polys.size() != inst.mu || prf.inner_polys.size() != inst.nu) return false;
    if (hg.G.size() < std::max<size_t>(1 + 3 * (size_t)inst.mu, 1 + 2 * (size_t)inst.nu)) return false;

    for (size_t c_idx = 0; c_idx < n_comm; ++c_idx) {
        const SubDomain& sd = inst.domains[c_idx + 1];
        if (sd.C > hg.G.size()) return false;
        if (prf.dom_commits[c_idx].size() != sd.R || prf.z_hat_doms[c_idx].size() != sd.C) return false;
        if (!prf.T1_doms[c_idx].is_on_curve()) return false;
        for (const auto& P : prf.dom_commits[c_idx]) if (!P.is_on_curve()) return false;
    }
    for (const auto& P : {prf.C_g_out, prf.C_vA, prf.C_vB, prf.C_vC, prf.C_vAB, prf.C_g1,
                          prf.R_A, prf.R_AB, prf.R_eq_out, prf.R_g_out, prf.R_g1,
                          prf.C_g_in, prf.C_S_g_in, prf.R_in_claim, prf.T_g_in, prf.T_S_g_in}) {
        if (!P.is_on_curve()) return false;
    }

    Transcript tr("ZeroFloatZKML_FullZK_2Phase_Spartan_Hyrax_BN254_v2");
    tr.append_bytes(&inst.n_cons, sizeof(inst.n_cons));
    tr.append_bytes(&inst.n_pub, sizeof(inst.n_pub));
    for (uint32_t i = 0; i < inst.n_pub; ++i) tr.append_fr(inst.domains[0].vec[i]);
    for (size_t c_idx = 0; c_idx + 1 < n_comm; ++c_idx) {
        for (const auto& P : prf.dom_commits[c_idx]) tr.append_g1(P);
    }
    (void)tr.challenge_fr("phase2_freivalds_bind");
    for (const auto& P : prf.dom_commits[n_comm - 1]) tr.append_g1(P);

    // 1. Verify Full-ZK Outer Sumcheck
    std::vector<Fr> tau(inst.mu);
    for (uint32_t k = 0; k < inst.mu; ++k) tau[k] = tr.challenge_fr("tau");
    tr.append_g1(prf.C_g_out); tr.append_fr(prf.S_g_out);
    Fr rho1 = tr.challenge_fr("zk_rho1");

    Fr claim = rho1 * prf.S_g_out;
    std::vector<Fr> rx(inst.mu);
    for (uint32_t rd = 0; rd < inst.mu; ++rd) {
        const auto& p = prf.outer_polys[rd];
        if (p[0] + p[1] != claim) return false;
        tr.append_fr(p[0]); tr.append_fr(p[1]); tr.append_fr(p[2]); tr.append_fr(p[3]);
        Fr r = tr.challenge_fr("rx");
        rx[rd] = r;
        claim = eval_deg3(p, r);
    }
    Fr e_out = claim;

    Fr eq_tau_rx = Fr::one(), one = Fr::one();
    for (uint32_t k = 0; k < inst.mu; ++k) {
        eq_tau_rx *= (tau[k] * rx[k] + (one - tau[k]) * (one - rx[k]));
    }

    tr.append_g1(prf.C_vA); tr.append_g1(prf.C_vB); tr.append_g1(prf.C_vC);
    tr.append_g1(prf.C_vAB); tr.append_g1(prf.C_g1);
    tr.append_g1(prf.R_A); tr.append_g1(prf.R_AB); tr.append_g1(prf.R_eq_out);
    tr.append_g1(prf.R_g_out); tr.append_g1(prf.R_g1); tr.append_fr(prf.r_S_g_out);
    Fr c_out = tr.challenge_fr("outer_sigma_c");

    // Verify 3-move Outer Endpoint HVZK Sigma Proof in BN254 G1 & Fr!
    std::vector<Fr> gamma_out = mask_sum_weights(inst.mu, 3);
    std::vector<Fr> phi_out = mask_eval_weights(rx, 3);
    if (prf.hat_a_out.size() != gamma_out.size()) return false;
    if (dot_fr(prf.hat_a_out, gamma_out) != prf.r_S_g_out + c_out * prf.S_g_out) return false;
    if (pedersen_commit_scalar(hg, prf.hat_vA, prf.hat_rhoA) !=
        G1Jac::from_affine(prf.R_A).add(scalar_mul_affine(prf.C_vA, c_out)).to_affine()) return false;
    if (scalar_mul_affine(prf.C_vB, prf.hat_vA).add(scalar_mul_affine(hg.H, prf.hat_rhoMul)).to_affine() !=
        G1Jac::from_affine(prf.R_AB).add(scalar_mul_affine(prf.C_vAB, c_out)).to_affine()) return false;

    G1Affine D_out = scalar_mul_affine(prf.C_vAB, eq_tau_rx)
                         .add(scalar_mul_affine(prf.C_vC, -eq_tau_rx))
                         .add(scalar_mul_affine(prf.C_g1, rho1))
                         .add(scalar_mul_affine(hg.G[0], -e_out)).to_affine();
    if (scalar_mul_affine(hg.H, prf.hat_rhoEqOut).to_affine() !=
        G1Jac::from_affine(prf.R_eq_out).add(scalar_mul_affine(D_out, c_out)).to_affine()) return false;
    if (pedersen_commit_vec(hg, prf.hat_a_out, prf.hat_rhoGOut) !=
        G1Jac::from_affine(prf.R_g_out).add(scalar_mul_affine(prf.C_g_out, c_out)).to_affine()) return false;
    if (pedersen_commit_scalar(hg, dot_fr(prf.hat_a_out, phi_out), prf.hat_rhoG1) !=
        G1Jac::from_affine(prf.R_g1).add(scalar_mul_affine(prf.C_g1, c_out)).to_affine()) return false;

    // 2. Verify Full-ZK Inner Sumcheck
    Fr rA = tr.challenge_fr("rA"), rB = tr.challenge_fr("rB"), rC = tr.challenge_fr("rC");
    tr.append_g1(prf.C_g_in); tr.append_g1(prf.C_S_g_in);
    Fr rho2 = tr.challenge_fr("zk_rho2");
    tr.append_fr(prf.T_in_blinded); tr.append_g1(prf.R_in_claim);
    Fr c_ic = tr.challenge_fr("inner_claim_c");

    G1Affine D_in = scalar_mul_affine(prf.C_vA, rA)
                        .add(scalar_mul_affine(prf.C_vB, rB))
                        .add(scalar_mul_affine(prf.C_vC, rC))
                        .add(scalar_mul_affine(prf.C_S_g_in, rho2))
                        .add(scalar_mul_affine(hg.G[0], -prf.T_in_blinded)).to_affine();
    if (scalar_mul_affine(hg.H, prf.hat_rho_in_claim).to_affine() !=
        G1Jac::from_affine(prf.R_in_claim).add(scalar_mul_affine(D_in, c_ic)).to_affine()) return false;

    Fr inner_claim = prf.T_in_blinded;
    std::vector<Fr> ry(inst.nu);
    for (uint32_t rd = 0; rd < inst.nu; ++rd) {
        const auto& p = prf.inner_polys[rd];
        if (p[0] + p[1] != inner_claim) return false;
        tr.append_fr(p[0]); tr.append_fr(p[1]); tr.append_fr(p[2]);
        Fr r = tr.challenge_fr("ry");
        ry[rd] = r;
        inner_claim = eval_deg2(p, r);
    }
    Fr e_in = inner_claim;

    for (const auto& P : prf.T1_doms) tr.append_g1(P);
    tr.append_g1(prf.T_g_in); tr.append_g1(prf.T_S_g_in); tr.append_fr(prf.t_comb);
    Fr c_fin = tr.challenge_fr("final_zk_open_c");
    auto tv1 = clk::now();
    vt.zk_sc_and_sigma_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();

    // 3. Evaluate v_pub locally and sparse M~(rx, ry) in O(nnz) (Spartan-NIZK mode)
    auto tv2 = clk::now();
    std::vector<Fr> r_sel(ry.begin(), ry.begin() + inst.n_sel);
    std::vector<Fr> r_rest(ry.begin() + inst.n_sel, ry.end());
    std::vector<Fr> chi = build_eq_table(r_sel);

    auto zero_pad_factor = [&](uint32_t nu_k) -> Fr {
        Fr prod = one;
        for (uint32_t b = 0; b < inst.nu_sub - nu_k; ++b) prod *= (one - r_rest[b]);
        return prod;
    };

    const SubDomain& sd_pub = inst.domains[0];
    std::vector<Fr> r_pub_tail(r_rest.begin() + (inst.nu_sub - sd_pub.nu_k), r_rest.end());
    std::vector<Fr> eq_pub = build_eq_table(r_pub_tail);
    Fr v_pub = Fr::zero();
    for (uint32_t i = 0; i < sd_pub.raw_len; ++i) v_pub += sd_pub.vec[i] * eq_pub[i];

    std::vector<Fr> eq_rx = build_eq_table(rx);
    std::vector<Fr> eq_ry = build_eq_table(ry);
    Fr vA_m = Fr::zero(), vB_m = Fr::zero(), vC_m = Fr::zero();
    for (const auto& e : inst.A) vA_m += eq_rx[e.row] * eq_ry[e.col] * e.val;
    for (const auto& e : inst.B) vB_m += eq_rx[e.row] * eq_ry[e.col] * e.val;
    for (const auto& e : inst.C) vC_m += eq_rx[e.row] * eq_ry[e.col] * e.val;
    Fr v_M = rA * vA_m + rB * vB_m + rC * vC_m;
    Fr rhs_pub = e_in - v_M * chi[0] * zero_pad_factor(sd_pub.nu_k) * v_pub;
    auto tv3 = clk::now();
    vt.sparse_eval_ms = std::chrono::duration<double, std::milli>(tv3 - tv2).count();

    // 4. Verify Step-5 Combined HVZK Hyrax + Inner-Mask Opening in BN254 G1 & Fr!
    auto tv4 = clk::now();
    std::vector<Fr> gamma_in = mask_sum_weights(inst.nu, 2);
    std::vector<Fr> phi_in = mask_eval_weights(ry, 2);
    if (prf.b_hat_in.size() != gamma_in.size()) return false;

    Fr lhs_comb = rho2 * dot_fr(prf.b_hat_in, phi_in);
    for (size_t c_idx = 0; c_idx < n_comm; ++c_idx) {
        const SubDomain& sd = inst.domains[c_idx + 1];
        uint32_t off_b = inst.nu_sub - sd.nu_k;
        std::vector<Fr> r_L(r_rest.begin() + off_b, r_rest.begin() + off_b + sd.log_R);
        std::vector<Fr> r_R(r_rest.begin() + off_b + sd.log_R, r_rest.end());
        std::vector<Fr> L_vec = build_eq_table(r_L);
        std::vector<Fr> R_vec = build_eq_table(r_R);

        Fr alpha_k = v_M * chi[sd.slot_id] * zero_pad_factor(sd.nu_k);
        lhs_comb += alpha_k * dot_fr(prf.z_hat_doms[c_idx], R_vec);

        // Verify BN254 G1 commitment opening for sub-domain k
        G1Affine lhs_g1 = pedersen_commit_vec(hg, prf.z_hat_doms[c_idx], prf.rho_hat_doms[c_idx], true);
        G1Jac C_comb = G1Jac::identity();
        if (sd.R >= 64) {
            unsigned n_threads = std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
            std::vector<G1Jac> parts(n_threads, G1Jac::identity());
            std::vector<std::thread> threads;
            for (unsigned t = 0; t < n_threads; ++t) {
                threads.emplace_back([&, t]() {
                    G1Jac loc = G1Jac::identity();
                    for (uint32_t i = t; i < sd.R; i += n_threads) {
                        loc = loc.add(scalar_mul_affine(prf.dom_commits[c_idx][i], L_vec[i]));
                    }
                    parts[t] = loc;
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& p : parts) C_comb = C_comb.add(p);
        } else {
            for (uint32_t i = 0; i < sd.R; ++i) {
                C_comb = C_comb.add(scalar_mul_affine(prf.dom_commits[c_idx][i], L_vec[i]));
            }
        }
        G1Affine rhs_g1 = G1Jac::from_affine(prf.T1_doms[c_idx])
                              .add(scalar_mul_affine(C_comb.to_affine(), c_fin)).to_affine();
        if (lhs_g1 != rhs_g1) return false;
    }

    if (lhs_comb != prf.t_comb + c_fin * rhs_pub) return false;
    if (pedersen_commit_vec(hg, prf.b_hat_in, prf.rho_hat_g_in) !=
        G1Jac::from_affine(prf.T_g_in).add(scalar_mul_affine(prf.C_g_in, c_fin)).to_affine()) return false;
    if (pedersen_commit_scalar(hg, dot_fr(prf.b_hat_in, gamma_in), prf.rho_hat_S2) !=
        G1Jac::from_affine(prf.T_S_g_in).add(scalar_mul_affine(prf.C_S_g_in, c_fin)).to_affine()) return false;

    auto tv5 = clk::now();
    vt.hyrax_g1_open_ms = std::chrono::duration<double, std::milli>(tv5 - tv4).count();
    return true;
}

void self_test_bn254_curve() {
    G1Affine G{Fq::from_u64(1), Fq::from_u64(2), false};
    assert(G.is_on_curve());
    assert(scalar_mul_affine_raw(G, FR_MOD.p).is_inf());
}

double get_peak_rss_mib() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
}

} // namespace bn254

int main(int argc, char** argv) {
    bn254::self_test_bn254_curve();
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <r1cs.bin> [n_reps=5]\n";
        return 1;
    }
    std::string path = argv[1];
    int n_reps = (argc >= 3) ? std::atoi(argv[2]) : 5;
    if (n_reps < 1) n_reps = 1;

    auto inst = bn254::load_binary_r1cs(path);
    uint32_t max_C = std::max(1 + 3 * inst.mu, 1 + 2 * inst.nu);
    for (size_t i = 1; i < inst.domains.size(); ++i) max_C = std::max(max_C, inst.domains[i].C);

    auto t_s0 = std::chrono::steady_clock::now();
    auto hg = bn254::setup_hyrax_gens(max_C);
    auto t_s1 = std::chrono::steady_clock::now();
    double setup_ms = std::chrono::duration<double, std::milli>(t_s1 - t_s0).count();

    std::vector<double> off_cw_ms, on_cm_ms, out_ms, in_ms, op_ms, prove_on_ms;
    std::vector<double> ver_sc_ms, ver_sp_ms, ver_g1_ms, ver_tot_ms;
    size_t proof_bytes_online = 0, proof_bytes_total = 0;
    bool all_ok = true;
    bn254::FullZKSpartanHyraxProof last_prf;

    for (int rep = 0; rep < n_reps; ++rep) {
        bn254::ProverTimings pt;
        auto prf = bn254::prove_full_zk(inst, hg, 202701ULL + (uint64_t)rep * 1337ULL, pt);
        bn254::VerifierTimings vt;
        bool ok = bn254::verify_full_zk(inst, hg, prf, vt);
        all_ok = all_ok && ok;
        off_cw_ms.push_back(pt.offline_cw_ms);
        on_cm_ms.push_back(pt.online_commit_ms);
        out_ms.push_back(pt.outer_zk_ms);
        in_ms.push_back(pt.inner_zk_ms);
        op_ms.push_back(pt.open_zk_ms);
        prove_on_ms.push_back(pt.online_total_ms());
        ver_sc_ms.push_back(vt.zk_sc_and_sigma_ms);
        ver_sp_ms.push_back(vt.sparse_eval_ms);
        ver_g1_ms.push_back(vt.hyrax_g1_open_ms);
        ver_tot_ms.push_back(vt.total_ms());
        proof_bytes_online = prf.compressed_proof_bytes(inst.is_setting_b);
        proof_bytes_total = prf.compressed_proof_bytes(false);
        if (rep == n_reps - 1) last_prf = std::move(prf);
    }

    // 3 Cryptographic Tamper Tests: (1) public output LSB, (2) ZK outer Sigma proof, (3) Step-5 Hyrax G1 opening
    bn254::VerifierTimings dv;
    auto t_inst = inst;
    if (t_inst.n_pub > 1) t_inst.domains[0].vec[t_inst.n_pub - 1] += bn254::Fr::one();
    bool rej_pub = !bn254::verify_full_zk(t_inst, hg, last_prf, dv);

    auto t_prf1 = last_prf;
    t_prf1.hat_vA += bn254::Fr::one();
    bool rej_outer_sigma = !bn254::verify_full_zk(inst, hg, t_prf1, dv);

    auto t_prf2 = last_prf;
    t_prf2.z_hat_doms[0][0] += bn254::Fr::one();
    bool rej_hyrax_g1 = !bn254::verify_full_zk(inst, hg, t_prf2, dv);

    auto ms = [](const std::vector<double>& xs) -> std::pair<double, double> {
        double m = 0.0; for (double x : xs) m += x; m /= (double)xs.size();
        double v = 0.0;
        if (xs.size() > 1) { for (double x : xs) v += (x - m) * (x - m); v = std::sqrt(v / (double)(xs.size() - 1)); }
        return {m, v};
    };
    auto [p_m, p_s] = ms(prove_on_ms);
    auto [cw_m, cw_s] = ms(off_cw_ms);
    auto [cm_m, cm_s] = ms(on_cm_ms);
    auto [om_m, om_s] = ms(out_ms);
    auto [im_m, im_s] = ms(in_ms);
    auto [op_m, op_s] = ms(op_ms);
    auto [v_m, v_s] = ms(ver_tot_ms);
    auto [vsc_m, vsc_s] = ms(ver_sc_ms);
    auto [vsp_m, vsp_s] = ms(ver_sp_ms);
    auto [vg1_m, vg1_s] = ms(ver_g1_ms);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "{\n"
              << "  \"setting\": \"" << (inst.is_setting_b ? "B_private_W_X" : "A_public_W_X") << "\",\n"
              << "  \"full_zk_masked\": true,\n"
              << "  \"two_phase_commitment\": true,\n"
              << "  \"n_wires\": " << inst.n_wires << ",\n"
              << "  \"n_constraints\": " << inst.n_cons << ",\n"
              << "  \"n_pub\": " << inst.n_pub << ",\n"
              << "  \"n_w\": " << inst.n_w << ",\n"
              << "  \"n_x\": " << inst.n_x << ",\n"
              << "  \"n_z1\": " << inst.n_z1 << ",\n"
              << "  \"n_z2\": " << inst.n_z2 << ",\n"
              << "  \"mu\": " << inst.mu << ",\n"
              << "  \"nu\": " << inst.nu << ",\n"
              << "  \"nnz_total\": " << (inst.A.size() + inst.B.size() + inst.C.size()) << ",\n"
              << "  \"n_reps\": " << n_reps << ",\n"
              << "  \"verified_all_reps\": " << (all_ok ? "true" : "false") << ",\n"
              << "  \"tamper_pub_rejected\": " << (rej_pub ? "true" : "false") << ",\n"
              << "  \"tamper_outer_sigma_rejected\": " << (rej_outer_sigma ? "true" : "false") << ",\n"
              << "  \"tamper_hyrax_g1_rejected\": " << (rej_hyrax_g1 ? "true" : "false") << ",\n"
              << "  \"setup_ms\": " << setup_ms << ",\n"
              << "  \"proof_bytes_online\": " << proof_bytes_online << ",\n"
              << "  \"proof_bytes_total\": " << proof_bytes_total << ",\n"
              << "  \"offline_cw_commit_ms_mean\": " << cw_m << ",\n"
              << "  \"prove_online_ms_mean\": " << p_m << ",\n"
              << "  \"prove_online_ms_std\": " << p_s << ",\n"
              << "  \"commit_online_g1_ms_mean\": " << cm_m << ",\n"
              << "  \"outer_zk_ms_mean\": " << om_m << ",\n"
              << "  \"inner_zk_ms_mean\": " << im_m << ",\n"
              << "  \"open_zk_g1_ms_mean\": " << op_m << ",\n"
              << "  \"verify_total_ms_mean\": " << v_m << ",\n"
              << "  \"verify_total_ms_std\": " << v_s << ",\n"
              << "  \"verify_zk_sc_sigma_ms_mean\": " << vsc_m << ",\n"
              << "  \"verify_sparse_ms_mean\": " << vsp_m << ",\n"
              << "  \"verify_hyrax_g1_ms_mean\": " << vg1_m << ",\n"
              << "  \"peak_rss_mib\": " << bn254::get_peak_rss_mib() << "\n"
              << "}\n";
    return (all_ok && rej_pub && rej_outer_sigma && rej_hyrax_g1) ? 0 : 2;
}
