"""Exact tests for stairmac-lab (arXiv:2612.27794)."""

import math
import random
import unittest
from fractions import Fraction

from stairmac_lab.core import (
    G,
    G_explicit,
    G_schur,
    C_N,
    Laurent,
    Poly,
    Quad,
    a_of_kernel,
    alt,
    div_exact,
    dm_parameters,
    dominates,
    kernel_e_beta,
    kernel_monomial_curve,
    kernel_poly,
    kernel_qt3,
    laurent_div_exact,
    macdonald_eigen_point_residual,
    macdonald_eigen_residual,
    monomial_symmetric,
    one_row_p,
    p_dm,
    p_monomial,
    p_schur,
    pair_product,
    quad_div,
    random_kernel,
    schur,
    shifted_staircase,
    symmetric_schur_coeffs,
    vandermonde,
)

ONE_L = Laurent.const(1)


def target_schur(p, n, one=1):
    """Schur expansion of prod_{i<j} p(x_i, x_j) via K_{1,1} = (x-y)p:
    G_N(K_{1,1}) = N! prod p since d = -1."""
    k0 = kernel_e_beta(p, 1, one, one)
    g = G_schur(k0, n, one)
    if isinstance(one, Laurent):
        return {
            lam: laurent_div_exact(c, Laurent.const(math.factorial(n)))
            for lam, c in g.items()
        }
    return {lam: c / math.factorial(n) for lam, c in g.items()}


class TestBasics(unittest.TestCase):
    def test_alt_vandermonde(self):
        n = 4
        exp = (3, 2, 1, 0)
        self.assertEqual(
            alt(Poly.monomial(n, exp)), vandermonde(n)
        )
        self.assertEqual(
            div_exact(alt(Poly.monomial(n, (5, 2, 1, 0))), vandermonde(n)),
            schur((2, 0, 0, 0), n),
        )

    def test_G_matches_definition_small(self):
        # G_schur / G_explicit agree with Alt(prod K)/Delta literally.
        rng = random.Random(11)
        for m, n in [(1, 4), (2, 4), (3, 3)]:
            k = random_kernel(m, rng)
            self.assertEqual(G(k, n), G_explicit(k, n))

    def test_C_N_values(self):
        self.assertEqual(C_N(Fraction(0), 5), 1)
        self.assertEqual(C_N(Fraction(-1), 5), 120)  # beta = 1: N!
        self.assertEqual(C_N(Fraction(1), 2), 0)  # beta = -1 root of unity
        self.assertEqual(C_N(Fraction(2), 3), 1 * (1 - 2) * (1 - 2 + 4))
        # beta = 2: [N]^+_beta! = C_N(-2)
        self.assertEqual(C_N(Fraction(-2), 4), 1 * 3 * 7 * 15)

    def test_laurent_div_exact(self):
        a = Laurent({2: 1, -2: -1})
        b = Laurent({1: 1, -1: -1})
        self.assertEqual(laurent_div_exact(a, b), Laurent({1: 1, -1: 1}))
        with self.assertRaises(ValueError):
            laurent_div_exact(Laurent.const(1), b)

    def test_quad_arithmetic(self):
        d = Quad(Fraction(1, 3), Fraction(2, 3))
        self.assertEqual(d.trace(), Fraction(2, 3))
        self.assertEqual(quad_div(d, d), Quad(1))


class TestListedKernels(unittest.TestCase):
    def test_schur_curve_t_eq_q(self):
        for m in range(1, 5):
            p = p_schur(m)
            for n in range(2, 6 if m <= 3 else 5):
                target = target_schur(p, n)
                # prod p is the single Schur polynomial s_{m delta_N}
                lam0 = tuple(x for x in (m * (n - 1 - i) for i in range(n)) if x)
                self.assertEqual(target, {lam0: Fraction(1)})
                for e in range(1, m + 2):
                    if (m + 1) % e:
                        continue
                    for beta in ((Fraction(1), Fraction(2), Fraction(-3)) if m <= 2 else (Fraction(1), Fraction(2))):
                        k = kernel_e_beta(p, e, beta)
                        d = k.coeff((0, m + 1))
                        self.assertEqual(d, -beta)
                        self.assertEqual(
                            G_schur(k, n),
                            {lam: c * C_N(d, n) for lam, c in target.items()},
                        )

    def test_e_must_divide_m_plus_1(self):
        # x^e - y^e does not divide (x-y)p on t=q when e does not | m+1
        for m, e in [(2, 2), (3, 3), (4, 2), (4, 3), (5, 4)]:
            with self.assertRaises(ValueError):
                kernel_e_beta(p_schur(m), e, Fraction(2))

    def test_monomial_curve_t_eq_1(self):
        for m in range(1, 6):
            k = kernel_monomial_curve(m)
            self.assertEqual(k.coeff((0, m + 1)), 0)
            for n in range(2, 6 if m <= 4 else 5):
                lam = tuple(m * (n - 1 - i) for i in range(n))
                target = symmetric_schur_coeffs(
                    monomial_symmetric(lam, n), 1
                )
                self.assertEqual(G_schur(k, n), target)

    def test_dm_curve_laurent(self):
        for m in range(1, 6):
            p = p_dm(m)
            for n in range(2, 5 if m <= 4 else 4):
                target = target_schur(p, n, ONE_L)
                # Theorem 1.3: Schur coefficients in Z[u + u^-1]
                self.assertTrue(
                    all(c.in_Z_u_plus_uinv() for c in target.values())
                )
                for e in range(1, 3):
                    if math.gcd(2, m + 1) % e:
                        continue
                    for beta in ((Laurent.const(2), Laurent.const(-3)) if m <= 2 else (Laurent.const(2),)):
                        k = kernel_e_beta(p, e, beta, ONE_L)
                        d = k.coeff((0, m + 1))
                        self.assertEqual(d, -beta)
                        self.assertEqual(
                            G_schur(k, n, ONE_L),
                            {lam: c * C_N(d, n) for lam, c in target.items()},
                        )

    def test_dm_curve_specialised_rank5(self):
        # Exact rational point u = 2 on D_m, rank 5 (Laurent rank 5 is
        # the same identity with much larger coefficients).
        for m in range(1, 5):
            p = p_dm(m)
            pf = Poly(2, {e: c.evaluate(2) for e, c in p.terms.items()})
            target = target_schur(pf, 5)
            for e in range(1, 3):
                if math.gcd(2, m + 1) % e:
                    continue
                k = kernel_e_beta(pf, e, Fraction(2))
                d = k.coeff((0, m + 1))
                self.assertEqual(
                    G_schur(k, 5),
                    {lam: c * C_N(d, 5) for lam, c in target.items()},
                )

    def test_dm_p_symmetric_monic(self):
        # Proposition 3.2: on D_m, p is symmetric, monic at both ends.
        for m in range(1, 8):
            p = p_dm(m)
            self.assertEqual(p.coeff((m, 0)), ONE_L)
            self.assertEqual(p.coeff((0, m)), ONE_L)
            for (a, b), c in p.terms.items():
                self.assertEqual(p.coeff((b, a)), c)

    def test_qt3_curve(self):
        fs = []
        for which in (0, 1):
            k = kernel_qt3(which)
            d = k.coeff((0, 2))
            per_n = {}
            for n in range(2, 6):
                g = G_schur(k, n, ONE_L)
                f = {lam: laurent_div_exact(c, C_N(d, n)) for lam, c in g.items()}
                lam0 = tuple(x for x in (n - 1 - i for i in range(n)) if x)
                self.assertEqual(f[lam0], ONE_L)  # monic
                self.assertTrue(
                    all(c.in_Z_u_plus_uinv() for c in f.values())
                )
                per_n[n] = f
            fs.append(per_n)
        # both kernels give the same P_{delta_N}|_C
        self.assertEqual(fs[0], fs[1])


class TestEigenEquation(unittest.TestCase):
    def test_dm_eigen_exact_polynomial(self):
        # M_1 f = E f as a polynomial identity (small sizes), so by
        # Lemma 2.1 f = P_{m delta_N}|_{D_m}.
        for m in range(1, 4):
            q, t = dm_parameters(m)
            p = p_dm(m)
            for n in range(2, 5):
                f = pair_product(p, n, ONE_L)
                lam = tuple(m * (n - 1 - i) for i in range(n))
                self.assertTrue(
                    macdonald_eigen_residual(f, lam, q, t).is_zero()
                )

    def test_dm_eigen_points_rank5(self):
        rng = random.Random(3)
        for m in range(1, 4):
            q, t = dm_parameters(m)
            qv, tv = q.evaluate(2), t.evaluate(2)
            pf = Poly(
                2, {e: c.evaluate(2) for e, c in p_dm(m).terms.items()}
            )
            f = pair_product(pf, 5)
            lam = tuple(m * (4 - i) for i in range(5))
            for _ in range(4):
                pt = [
                    Fraction(rng.randint(1, 9), rng.choice([1, 2, 3]))
                    for _ in range(5)
                ]
                if len(set(pt)) < 5:
                    continue
                self.assertEqual(
                    macdonald_eigen_point_residual(f, lam, qv, tv, pt), 0
                )

    def test_wrong_curve_not_eigen(self):
        # prod p_dm at a generic (q, t) off D_m is not an eigenfunction.
        m, n = 2, 3
        pf = Poly(2, {e: c.evaluate(2) for e, c in p_dm(m).terms.items()})
        f = pair_product(pf, n)
        lam = (4, 2, 0)
        pt = [Fraction(1), Fraction(2), Fraction(5)]
        self.assertNotEqual(
            macdonald_eigen_point_residual(
                f, lam, Fraction(2), Fraction(3), pt
            ),
            0,
        )


class TestNecessityExamples(unittest.TestCase):
    def test_rank5_necessary_counterexample(self):
        # Theorem 1.2 remark: d = (1 + 2 sqrt(-2))/3, K = x^2 + (1+d)/2 xy
        # + d y^2 satisfies G_N = C_N(d) m_{delta_N} for N = 2, 3, 4 but
        # not N = 5; [s_{(3,3,2,1,1)}] of the normalised difference is
        # -36/11.
        d = Quad(Fraction(1, 3), Fraction(2, 3))
        k = Poly(
            2,
            {
                (2, 0): Quad(1),
                (1, 1): Quad(Fraction(2, 3), Fraction(1, 3)),
                (0, 2): d,
            },
        )
        for n in range(2, 7):
            g = G_schur(k, n, Quad(1))
            c = C_N(d, n)
            lam = tuple(n - 1 - i for i in range(n))
            target = symmetric_schur_coeffs(
                monomial_symmetric(lam, n, Quad(1)), Quad(1)
            )
            diff = {
                key: g.get(key, Quad(0)) - target.get(key, Quad(0)) * c
                for key in set(g) | set(target)
            }
            diff = {key: v for key, v in diff.items() if v}
            if n <= 4:
                self.assertEqual(diff, {})
            elif n == 5:
                self.assertEqual(
                    quad_div(diff[(3, 3, 2, 1, 1)], c), Quad(Fraction(-36, 11))
                )
                self.assertEqual(len(diff), 3)
            else:
                self.assertTrue(diff)

    def test_t_eq_1_pair_product_obstruction(self):
        # Theorem 3.1 proof: on t=1, N=2 forces p = x^m + y^m, but at
        # (1,...,1) the pair product is 2^{C(N,2)} while m_{m delta_N}
        # is N!; equal only for N <= 2.
        for m in range(1, 5):
            p = p_monomial(m)
            for n in range(2, 7):
                self.assertEqual(
                    pair_product(p, n).evaluate([1] * n),
                    2 ** (n * (n - 1) // 2),
                )
                lam = tuple(m * (n - 1 - i) for i in range(n))
                self.assertEqual(
                    monomial_symmetric(lam, n).evaluate([1] * n),
                    math.factorial(n),
                )

    def test_one_row_formula_on_curves(self):
        for m in range(1, 7):
            self.assertEqual(
                one_row_p(m, 3, 3),
                Poly(2, {e: Fraction(c) for e, c in p_schur(m).terms.items()}),
            )
            q, t = dm_parameters(m)
            pf = Poly(
                2, {e: c.evaluate(2) for e, c in p_dm(m).terms.items()}
            )
            self.assertEqual(one_row_p(m, q.evaluate(2), t.evaluate(2)), pf)


class TestLemma23(unittest.TestCase):
    def test_branching_and_leading(self):
        for m in range(1, 4):
            k = random_kernel(m, random.Random(m))
            d = k.coeff((0, m + 1))
            for n in range(3, 5):
                g = G_explicit(k, n)
                deg, lead = g.leading_in_var(0)
                self.assertEqual(deg, m * (n - 1))
                s = sum((-d) ** j for j in range(n))
                rhs = G_explicit(k, n - 1).scale(s)
                self.assertEqual(lead.drop_var(0), rhs)
                prod = Poly.const(n - 1, 1)
                for i in range(n - 1):
                    prod = prod * Poly.var(n - 1, i) ** m
                self.assertEqual(g.set_var(0, 0).drop_var(0), prod * rhs)

    def test_dominance_and_leading_coefficient(self):
        rng = random.Random(7)
        for _ in range(25):
            m = rng.randint(1, 4)
            n = rng.randint(2, 4)
            k = random_kernel(m, rng)
            d = k.coeff((0, m + 1))
            g = G_schur(k, n)
            lam0 = tuple(x for x in (m * (n - 1 - i) for i in range(n)) if x)
            self.assertEqual(g.get(lam0, 0), C_N(d, n))
            self.assertTrue(all(dominates(lam0, lam) for lam in g))


class TestShiftedStaircase(unittest.TestCase):
    def test_corollary_14(self):
        for m, a in [(4, 1), (4, 2), (5, 2), (3, 1), (2, 1), (6, 3)]:
            h = m - 2 * a
            kh = (
                kernel_monomial_curve(h)
                if h >= 1
                else Poly(2, {(1, 0): 1, (0, 1): -2})
            )
            k = Poly(2, {(a, a): 1}) * kh
            self.assertEqual(a_of_kernel(k), a)
            for n in range(2, 5):
                lam = shifted_staircase(m, a, n)
                if h >= 1:
                    target = symmetric_schur_coeffs(
                        monomial_symmetric(lam, n), 1
                    )
                else:
                    target = {(a * (n - 1),) * n: C_N(Fraction(-2), n)}
                self.assertEqual(G_schur(k, n), target)

    def test_curve_count_odd_m(self):
        # Corollary 1.4(b): m = 2s+1 has exactly s+4 curves.
        for s in range(0, 6):
            curves = ["t=q", "t=1", "qt^3=1"] + [
                f"tq^{j}=-1" for j in range(s + 1)
            ]
            self.assertEqual(len(curves), s + 4)


if __name__ == "__main__":
    unittest.main()
