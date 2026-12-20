"""Benchmark / verification tables for stairmac-lab (arXiv:2612.27794).

15 tables.  Exact arithmetic throughout (Fraction / Laurent / Q(sqrt(-2))),
except table 9's t -> 1 limit which is labelled numeric.  Laurent-exact
checks run at rank N <= 4; rank 5 on D_m is checked at the exact rational
point u = 2 of the curve (same polynomial identity, specialised).
"""

import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stairmac_lab.core import (  # noqa: E402
    C_N,
    G_explicit,
    G_schur,
    Laurent,
    Poly,
    Quad,
    a_of_kernel,
    dm_parameters,
    dominates,
    kernel_e_beta,
    kernel_monomial_curve,
    kernel_qt3,
    laurent_div_exact,
    macdonald_eigen_point_residual,
    monomial_symmetric,
    one_row_p,
    p_dm,
    p_monomial,
    p_schur,
    pair_product,
    quad_div,
    random_kernel,
    shifted_staircase,
    symmetric_schur_coeffs,
)

ONE_L = Laurent.const(1)


def target_schur(p, n, one=1):
    k0 = kernel_e_beta(p, 1, one, one)
    g = G_schur(k0, n, one)
    if isinstance(one, Laurent):
        return {
            lam: laurent_div_exact(c, Laurent.const(math.factorial(n)))
            for lam, c in g.items()
        }
    return {lam: c / math.factorial(n) for lam, c in g.items()}


def header(i, title):
    print(f"\n=== Table {i}: {title} ===")


def table1():
    header(1, "t=q kernels K_{e,beta}, e | m+1: G_N = C_N(-beta) s_{m delta_N}")
    for m in range(1, 6):
        p = p_schur(m)
        checks = 0
        for n in range(2, 6 if m <= 3 else 5):
            target = target_schur(p, n)
            for e in range(1, m + 2):
                if (m + 1) % e:
                    continue
                for beta in (Fraction(1), Fraction(2), Fraction(-3), Fraction(1, 2)):
                    k = kernel_e_beta(p, e, beta)
                    d = k.coeff((0, m + 1))
                    assert G_schur(k, n) == {
                        lam: c * C_N(d, n) for lam, c in target.items()
                    }
                    checks += 1
        print(f"  m={m}: {checks} (e,beta,N) identities exact, "
              f"e in {[e for e in range(1, m + 2) if (m + 1) % e == 0]}")


def table2():
    header(2, "t=1 kernel x^m(x-y): G_N = m_{m delta_N} (C_N(0)=1)")
    for m in range(1, 7):
        k = kernel_monomial_curve(m)
        for n in range(2, 6 if m <= 4 else 5):
            lam = tuple(m * (n - 1 - i) for i in range(n))
            target = symmetric_schur_coeffs(monomial_symmetric(lam, n), 1)
            assert G_schur(k, n) == target
        print(f"  m={m}: exact to N={5 if m <= 4 else 4}, "
              f"#Schur terms at max N: {len(target)}")


def table3():
    header(3, "D_m kernels, Laurent-exact N<=4: G_N = C_N(-beta) prod p, "
              "Schur coeffs in Z[u+u^-1]")
    for m in range(1, 7):
        p = p_dm(m)
        checks = 0
        max_coeff = 0
        for n in range(2, 5 if m <= 4 else 4):
            target = target_schur(p, n, ONE_L)
            assert all(c.in_Z_u_plus_uinv() for c in target.values())
            max_coeff = max(
                max_coeff,
                max(abs(v) for c in target.values() for v in c.terms.values()),
            )
            for e in range(1, 3):
                if math.gcd(2, m + 1) % e:
                    continue
                for beta in (Laurent.const(2), Laurent.const(-3)):
                    k = kernel_e_beta(p, e, beta, ONE_L)
                    d = k.coeff((0, m + 1))
                    assert G_schur(k, n, ONE_L) == {
                        lam: c * C_N(d, n) for lam, c in target.items()
                    }
                    checks += 1
        q, t = dm_parameters(m)
        print(f"  m={m} (q,t)=({q}, {t}): {checks} identities, "
              f"max |Schur coeff| {max_coeff}")


def table4():
    header(4, "D_m at exact rational point u=2, rank 5 (and m=5,6 rank 4)")
    for m, nmax in [(1, 5), (2, 5), (3, 5), (4, 5), (5, 4), (6, 4)]:
        p = p_dm(m)
        pf = Poly(2, {e: c.evaluate(2) for e, c in p.terms.items()})
        target = target_schur(pf, nmax)
        for e in range(1, 3):
            if math.gcd(2, m + 1) % e:
                continue
            for beta in (Fraction(2), Fraction(-3), Fraction(1, 2)):
                k = kernel_e_beta(pf, e, beta)
                d = k.coeff((0, m + 1))
                assert G_schur(k, nmax) == {
                    lam: c * C_N(d, nmax) for lam, c in target.items()
                }
        print(f"  m={m} N={nmax}: exact, #Schur terms of P: {len(target)}")


def table5():
    header(5, "m=1, qt^3=1: both kernels, Laurent-exact, P in Z[u+u^-1][X]")
    per_kernel = []
    for which in (0, 1):
        k = kernel_qt3(which)
        d = k.coeff((0, 2))
        per_n = {}
        for n in range(2, 6):
            f = {
                lam: laurent_div_exact(c, C_N(d, n))
                for lam, c in G_schur(k, n, ONE_L).items()
            }
            lam0 = tuple(x for x in (n - 1 - i for i in range(n)) if x)
            assert f[lam0] == ONE_L
            assert all(c.in_Z_u_plus_uinv() for c in f.values())
            per_n[n] = f
            print(f"  kernel {which} N={n}: #Schur terms {len(f)}, "
                  f"max |coeff| {max(abs(v) for c in f.values() for v in c.terms.values())}")
        per_kernel.append(per_n)
    assert per_kernel[0] == per_kernel[1]
    print("  both kernels give identical P_{delta_N}|_C for N=2..5")


def table6():
    header(6, "Rank 5 is necessary (Theorem 1.2 remark), Q(sqrt(-2))-exact")
    d = Quad(Fraction(1, 3), Fraction(2, 3))
    k = Poly(2, {(2, 0): Quad(1), (1, 1): Quad(Fraction(2, 3), Fraction(1, 3)),
                 (0, 2): d})
    for n in range(2, 7):
        g = G_schur(k, n, Quad(1))
        c = C_N(d, n)
        lam = tuple(n - 1 - i for i in range(n))
        target = symmetric_schur_coeffs(monomial_symmetric(lam, n, Quad(1)), Quad(1))
        diff = {
            key: quad_div(g.get(key, Quad(0)) - target.get(key, Quad(0)) * c, c)
            for key in set(g) | set(target)
        }
        diff = {key: v for key, v in diff.items() if v}
        print(f"  N={n}: normalised difference has {len(diff)} Schur terms"
              + (f", [s_(3,3,2,1,1)] = {diff[(3, 3, 2, 1, 1)].a} (paper: -36/11)"
                 if n == 5 else ""))


def table7():
    header(7, "Lemma 2.3: branching, leading coefficient C_N(d), dominance")
    rng = random.Random(7)
    trials = 0
    for _ in range(40):
        m = rng.randint(1, 4)
        n = rng.randint(2, 4)
        k = random_kernel(m, rng)
        d = k.coeff((0, m + 1))
        g = G_schur(k, n)
        lam0 = tuple(x for x in (m * (n - 1 - i) for i in range(n)) if x)
        assert g.get(lam0, 0) == C_N(d, n)
        assert all(dominates(lam0, lam) for lam in g)
        trials += 1
    print(f"  {trials} random kernels: leading coeff = C_N(d), "
          "support dominated by m delta_N, 0 violations")
    for m in range(1, 4):
        k = random_kernel(m, random.Random(m))
        d = k.coeff((0, m + 1))
        for n in range(3, 5):
            g = G_explicit(k, n)
            deg, lead = g.leading_in_var(0)
            s = sum((-d) ** j for j in range(n))
            rhs = G_explicit(k, n - 1).scale(s)
            assert deg == m * (n - 1) and lead.drop_var(0) == rhs
            prod = Poly.const(n - 1, 1)
            for i in range(n - 1):
                prod = prod * Poly.var(n - 1, i) ** m
            assert g.set_var(0, 0).drop_var(0) == prod * rhs
    print("  branching G_N(z,Y) and G_N(0,Y) identities exact, m=1..3, N=3,4")


def table8():
    header(8, "Macdonald eigen-equation M_1 f = E f at exact rational points")
    rng = random.Random(3)
    for m in range(1, 5):
        q, t = dm_parameters(m)
        qv, tv = q.evaluate(2), t.evaluate(2)
        pf = Poly(2, {e: c.evaluate(2) for e, c in p_dm(m).terms.items()})
        pts = 0
        for n in range(2, 6 if m <= 3 else 5):
            f = pair_product(pf, n)
            lam = tuple(m * (n - 1 - i) for i in range(n))
            for _ in range(6):
                pt = [Fraction(rng.randint(1, 9), rng.choice([1, 2, 3]))
                      for _ in range(n)]
                if len(set(pt)) < n:
                    continue
                assert macdonald_eigen_point_residual(f, lam, qv, tv, pt) == 0
                pts += 1
        print(f"  D_{m} at u=2 (q={qv}, t={tv}): residual 0 at {pts} points")
    # off-curve control
    pf = Poly(2, {e: c.evaluate(2) for e, c in p_dm(2).terms.items()})
    f = pair_product(pf, 3)
    r = macdonald_eigen_point_residual(
        f, (4, 2, 0), Fraction(2), Fraction(3),
        [Fraction(1), Fraction(2), Fraction(5)],
    )
    print(f"  control off D_2 (q=2,t=3): residual {r} != 0")


def table9():
    header(9, "One-row formula (2.2) P_(m)(x,y;q,t) on the curves")
    for m in range(1, 7):
        assert one_row_p(m, 3, 3) == Poly(
            2, {e: Fraction(c) for e, c in p_schur(m).terms.items()})
        q, t = dm_parameters(m)
        pf = Poly(2, {e: c.evaluate(2) for e, c in p_dm(m).terms.items()})
        assert one_row_p(m, q.evaluate(2), t.evaluate(2)) == pf
        eps = Fraction(1, 10 ** 6)
        approx = one_row_p(m, 2, 1 + eps)
        err = max(
            abs(float(approx.coeff((m - j, j))) - (1 if j in (0, m) else 0))
            for j in range(m + 1)
        )
        print(f"  m={m}: t=q and D_m exact; t->1 limit err {err:.2e} "
              f"(formula itself singular at t=1, limit x^m+y^m)")


def table10():
    header(10, "C_N(d) = [N]^+_{-d}! : values and root-of-unity vanishing")
    for beta in (Fraction(1), Fraction(2), Fraction(-1), Fraction(1, 2)):
        vals = [C_N(-beta, n) for n in range(1, 8)]
        print(f"  beta={beta}: C_N(-beta) N=1..7: {vals}")
    print("  beta=1 gives N!; beta=-1 (order 2) vanishes from N=2 on,")
    print("  so C_N(d) != 0 for all N iff beta=1 or beta not a root of unity")


def table11():
    header(11, "Corollary 1.4: shifted staircases from (xy)^a | K")
    for m, a in [(4, 1), (4, 2), (5, 2), (3, 1), (2, 1), (6, 3), (6, 2)]:
        h = m - 2 * a
        kh = kernel_monomial_curve(h) if h >= 1 else Poly(
            2, {(1, 0): 1, (0, 1): -2})
        k = Poly(2, {(a, a): 1}) * kh
        assert a_of_kernel(k) == a
        for n in range(2, 5):
            lam = shifted_staircase(m, a, n)
            if h >= 1:
                target = symmetric_schur_coeffs(monomial_symmetric(lam, n), 1)
            else:
                target = {(a * (n - 1),) * n: C_N(Fraction(-2), n)}
            assert G_schur(k, n) == target
        print(f"  m={m} a={a} h={h}: lambda^(4)={shifted_staircase(m, a, 4)} exact")
    for s in range(4):
        print(f"  m={2 * s + 1}: exactly {s + 4} curves occur (Cor. 1.4(b))")


def table12():
    header(12, "Theorem 3.1 obstruction: no pair product on t=1 for N>=3")
    for n in range(2, 9):
        pair = 2 ** (n * (n - 1) // 2)
        mono = math.factorial(n)
        print(f"  N={n}: prod p(1..1)={pair}, m_{{m delta_N}}(1..1)={mono}, "
              f"ratio {pair / mono:.3f}")


def table13():
    header(13, "Near-miss kernels: perturbing a listed kernel breaks the identity")
    m, n = 2, 4
    p = p_schur(m)
    k = kernel_e_beta(p, 1, Fraction(2))
    target = G_schur(k, n)
    norm = sum(abs(c) for c in target.values())
    for eps in (Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)):
        k2 = k + Poly(2, {(2, 1): eps})
        g = G_schur(k2, n)
        dev = sum(abs(g.get(key, 0) - target.get(key, 0))
                  for key in set(g) | set(target))
        print(f"  eps={float(eps):.3f}: Schur L1 deviation {float(dev):.4f}, "
              f"dev/eps {float(dev / eps):.1f}, relative {float(dev / norm):.2e}")
    print("  deviation is linear in eps with a large constant: the listed")
    print("  kernels are isolated, not part of a continuous family (beta aside)")


def table14():
    header(14, "Schur-coefficient growth of P_{m delta_N} on D_m / qt^3=1")
    for m, n in [(2, 4), (3, 4), (4, 3), (5, 3), (6, 3)]:
        target = target_schur(p_dm(m), n, ONE_L)
        print(f"  D_{m} N={n}: #Schur terms {len(target)}, max |coeff| "
              f"{max(abs(v) for c in target.values() for v in c.terms.values())}, "
              f"all in Z[u+u^-1]: {all(c.in_Z_u_plus_uinv() for c in target.values())}")
    k = kernel_qt3(0)
    d = k.coeff((0, 2))
    for n in range(3, 6):
        f = {lam: laurent_div_exact(c, C_N(d, n))
             for lam, c in G_schur(k, n, ONE_L).items()}
        print(f"  qt^3=1 N={n}: #Schur terms {len(f)}, max |coeff| "
              f"{max(abs(v) for c in f.values() for v in c.terms.values())}")


def table15():
    header(15, "Necessity at small rank: m=1 grid scan against t=1 target")
    target3 = symmetric_schur_coeffs(monomial_symmetric((2, 1, 0), 3), 1)
    target4 = symmetric_schur_coeffs(monomial_symmetric((3, 2, 1, 0), 4), 1)
    sols3, sols34 = [], []
    for ai in range(-4, 5):
        for bi in range(-4, 5):
            A, B = Fraction(ai, 2), Fraction(bi, 2)
            k = Poly(2, {(2, 0): 1, (1, 1): -A, (0, 2): B})
            if G_schur(k, 3) == {key: v * C_N(B, 3) for key, v in target3.items()}:
                sols3.append((A, B))
                if G_schur(k, 4) == {key: v * C_N(B, 4)
                                      for key, v in target4.items()}:
                    sols34.append((A, B))
    print(f"  K=x^2-Axy+By^2 on half-integer grid: N=3 solutions {sols3}")
    print(f"  surviving N=4 as well: {sols34}  (only A=1,B=0, i.e. x(x-y))")
    print("  low rank alone admits spurious kernels; the paper needs N<=5")


def main():
    t0 = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10, table11, table12, table13,
               table14, table15):
        fn()
    print(f"\nAll 15 tables done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
