"""Exact simulation of alternating pair product formulas for staircase
Macdonald polynomials (Jiang--Jing, arXiv:2612.27794).

Everything is exact: multivariate polynomials over ``Fraction``, over the
Laurent ring ``Z[u, u^-1]`` (class :class:`Laurent`), or over the quadratic
field ``Q(sqrt(-2))`` (class :class:`Quad`, used for the paper's example
showing that rank ``N = 5`` is necessary in Theorem 1.2).

The central object is, for a homogeneous kernel ``K(x, y)`` of degree
``m + 1``,

    G_N(K) = Alt_N(prod_{i<j} K(x_i, x_j)) / prod_{i<j} (x_i - x_j),

computed by expanding the antisymmetrizer and dividing exactly by the
Vandermonde determinant.  The paper classifies the curves ``C`` in the
``(q, t)``-plane and kernels ``K`` with ``G_N(K) = c_N P_{m delta_N}|_C``
for every ``N``; here every listed family is verified in low rank, the
Macdonald eigen-equation ``M_1 f = E f`` is checked as an exact polynomial
identity (so Lemma 2.1 identifies ``f`` with the restricted Macdonald
polynomial), and the integrality ``P in Z[u + u^-1][X]`` is checked
coefficient by coefficient.
"""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

__all__ = [
    "Laurent",
    "Quad",
    "Poly",
    "alt",
    "vandermonde",
    "div_exact",
    "kernel_poly",
    "pair_product",
    "G",
    "C_N",
    "p_schur",
    "p_dm",
    "dm_parameters",
    "p_monomial",
    "kernel_e_beta",
    "kernel_monomial_curve",
    "kernel_qt3",
    "monomial_symmetric",
    "schur",
    "partitions_of",
    "schur_expansion",
    "macdonald_eigen_residual",
    "eigenvalue",
    "one_row_p",
    "a_of_kernel",
    "shifted_staircase",
    "random_kernel",
    "dominates",
    "G_schur",
    "symmetric_schur_coeffs",
    "poly_from_schur",
    "G_explicit",
    "macdonald_eigen_point_residual",
    "laurent_div_exact",
    "quad_div",
]


# --------------------------------------------------------------------------
# Coefficient rings
# --------------------------------------------------------------------------


class Laurent:
    """Laurent polynomial in ``u`` with ``Fraction`` coefficients."""

    __slots__ = ("terms",)

    def __init__(self, terms=None):
        self.terms = {}
        for e, c in (terms or {}).items():
            if c:
                c = Fraction(c)
                self.terms[int(e)] = c.numerator if c.denominator == 1 else c

    @staticmethod
    def const(c):
        return Laurent({0: Fraction(c)})

    @staticmethod
    def monomial(c, e):
        return Laurent({int(e): Fraction(c)})

    @staticmethod
    def u_pow(e):
        return Laurent({int(e): Fraction(1)})

    def is_zero(self):
        return not self.terms

    def __bool__(self):
        return bool(self.terms)

    def __eq__(self, other):
        if isinstance(other, (int, Fraction)):
            other = Laurent.const(other)
        return isinstance(other, Laurent) and self.terms == other.terms

    def __hash__(self):
        return hash(tuple(sorted(self.terms.items())))

    def __neg__(self):
        return Laurent({e: -c for e, c in self.terms.items()})

    def __add__(self, other):
        if isinstance(other, (int, Fraction)):
            other = Laurent.const(other)
        out = dict(self.terms)
        for e, c in other.terms.items():
            out[e] = out.get(e, Fraction(0)) + c
            if not out[e]:
                del out[e]
        return Laurent(out)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other if isinstance(other, Laurent) else -Fraction(other))

    def __rsub__(self, other):
        return Laurent.const(other) - self

    def __mul__(self, other):
        if isinstance(other, (int, Fraction)):
            return Laurent({e: c * other for e, c in self.terms.items()})
        out = {}
        for e1, c1 in self.terms.items():
            for e2, c2 in other.terms.items():
                out[e1 + e2] = out.get(e1 + e2, Fraction(0)) + c1 * c2
        return Laurent(out)

    __rmul__ = __mul__

    def __pow__(self, n):
        if n < 0:
            if len(self.terms) != 1:
                raise ValueError("negative power of non-monomial Laurent")
            (e, c), = self.terms.items()
            return Laurent({-e * (-n): c ** n})
        out = Laurent.const(1)
        for _ in range(n):
            out = out * self
        return out

    def coeff(self, e):
        return self.terms.get(e, Fraction(0))

    def is_symmetric(self):
        """True iff in Z[u + u^-1] up to denominators: c_e == c_-e."""
        return all(self.coeff(e) == self.coeff(-e) for e in self.terms)

    def is_integer_valued(self):
        return all(
            isinstance(c, int) or c.denominator == 1
            for c in self.terms.values()
        )

    def in_Z_u_plus_uinv(self):
        return self.is_symmetric() and self.is_integer_valued()

    def evaluate(self, u):
        u = Fraction(u)
        return sum(c * u ** e for e, c in self.terms.items())

    def __repr__(self):
        if not self.terms:
            return "0"
        parts = []
        for e in sorted(self.terms):
            c = self.terms[e]
            parts.append(f"{c}*u^{e}" if e else f"{c}")
        return " + ".join(parts)


class Quad:
    """Element ``a + b*sqrt(-2)`` of Q(sqrt(-2)), a, b in Q."""

    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def is_zero(self):
        return not self.a and not self.b

    def __bool__(self):
        return bool(self.a or self.b)

    def __eq__(self, other):
        if isinstance(other, (int, Fraction)):
            other = Quad(other)
        return isinstance(other, Quad) and (self.a, self.b) == (other.a, other.b)

    def __hash__(self):
        return hash((self.a, self.b))

    def __neg__(self):
        return Quad(-self.a, -self.b)

    def __add__(self, other):
        if isinstance(other, (int, Fraction)):
            other = Quad(other)
        return Quad(self.a + other.a, self.b + other.b)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other if isinstance(other, Quad) else Quad(-other))

    def __rsub__(self, other):
        return Quad(other) - self

    def __mul__(self, other):
        if isinstance(other, (int, Fraction)):
            return Quad(self.a * other, self.b * other)
        return Quad(
            self.a * other.a - 2 * self.b * other.b,
            self.a * other.b + self.b * other.a,
        )

    __rmul__ = __mul__

    def __pow__(self, n):
        out = Quad(1)
        for _ in range(n):
            out = out * self
        return out

    def trace(self):
        return 2 * self.a

    def __repr__(self):
        return f"({self.a} + {self.b}*sqrt(-2))"


def _is_zero(c):
    return not c


# --------------------------------------------------------------------------
# Multivariate polynomials (dict: exponent tuple -> coefficient)
# --------------------------------------------------------------------------


class Poly:
    __slots__ = ("nvars", "terms")

    def __init__(self, nvars, terms=None):
        self.nvars = nvars
        self.terms = {tuple(e): c for e, c in (terms or {}).items() if c}

    @staticmethod
    def zero(nvars):
        return Poly(nvars)

    @staticmethod
    def const(nvars, c):
        return Poly(nvars, {(0,) * nvars: c})

    @staticmethod
    def var(nvars, i, coeff=1):
        e = [0] * nvars
        e[i] = 1
        return Poly(nvars, {tuple(e): coeff})

    @staticmethod
    def monomial(nvars, exp, coeff=1):
        return Poly(nvars, {tuple(exp): coeff})

    def is_zero(self):
        return not self.terms

    def __bool__(self):
        return bool(self.terms)

    def __eq__(self, other):
        return (
            isinstance(other, Poly)
            and self.nvars == other.nvars
            and self.terms == other.terms
        )

    def coeff(self, exp):
        return self.terms.get(tuple(exp), 0)

    def __neg__(self):
        return Poly(self.nvars, {e: -c for e, c in self.terms.items()})

    def __add__(self, other):
        out = dict(self.terms)
        for e, c in other.terms.items():
            out[e] = out.get(e, 0) + c
            if _is_zero(out[e]):
                del out[e]
        return Poly(self.nvars, out)

    def __sub__(self, other):
        return self + (-other)

    def scale(self, c):
        if _is_zero(c):
            return Poly.zero(self.nvars)
        return Poly(self.nvars, {e: coeff * c for e, coeff in self.terms.items()})

    def __mul__(self, other):
        if not self.terms or not other.terms:
            return Poly.zero(self.nvars)
        out = {}
        for e1, c1 in self.terms.items():
            for e2, c2 in other.terms.items():
                e = tuple(a + b for a, b in zip(e1, e2))
                out[e] = out.get(e, 0) + c1 * c2
        return Poly(self.nvars, out)

    def __pow__(self, n):
        out = Poly.const(self.nvars, 1)
        for _ in range(n):
            out = out * self
        return out

    def permute(self, sigma):
        """Apply permutation sigma to variables: x_i -> x_{sigma(i)}."""
        out = {}
        for e, c in self.terms.items():
            ne = [0] * self.nvars
            for i, a in enumerate(e):
                ne[sigma[i]] += a
            out[tuple(ne)] = out.get(tuple(ne), 0) + c
        return Poly(self.nvars, out)

    def evaluate(self, point):
        total = 0
        for e, c in self.terms.items():
            term = c
            for x, a in zip(point, e):
                if a:
                    term = term * x ** a
            total = total + term
        return total

    def degree(self):
        return max((sum(e) for e in self.terms), default=-1)

    def set_var(self, i, value):
        """Substitute x_i = value (a coefficient-ring element)."""
        out = {}
        for e, c in self.terms.items():
            ne = list(e)
            a = ne[i]
            ne[i] = 0
            nc = c * value ** a if a else c
            out[tuple(ne)] = out.get(tuple(ne), 0) + nc
        return Poly(self.nvars, out)

    def leading_in_var(self, i):
        """(degree in x_i, coefficient poly with x_i exponent zeroed)."""
        d = max((e[i] for e in self.terms), default=-1)
        out = {}
        for e, c in self.terms.items():
            if e[i] == d:
                ne = list(e)
                ne[i] = 0
                out[tuple(ne)] = c
        return d, Poly(self.nvars, out)

    def drop_var(self, i):
        """Remove variable i (assumed exponent 0 everywhere)."""
        return Poly(
            self.nvars - 1,
            {e[:i] + e[i + 1:]: c for e, c in self.terms.items()},
        )

    def scale_var(self, i, factor):
        """Substitute x_i -> factor * x_i (factor in coefficient ring)."""
        out = {}
        for e, c in self.terms.items():
            out[e] = c * factor ** e[i] if e[i] else c
        return Poly(self.nvars, out)

    def __repr__(self):
        return f"Poly(nvars={self.nvars}, terms={len(self.terms)})"


def _sign(sigma):
    inv = sum(
        1
        for i in range(len(sigma))
        for j in range(i + 1, len(sigma))
        if sigma[i] > sigma[j]
    )
    return -1 if inv % 2 else 1


def alt(poly):
    """Antisymmetrizer Alt_N f = sum_sigma sgn(sigma) sigma f."""
    n = poly.nvars
    out = Poly.zero(n)
    for sigma in itertools.permutations(range(n)):
        term = poly.permute(list(sigma))
        out = out + term if _sign(sigma) > 0 else out - term
    return out


def vandermonde(n, one=1):
    """Delta_N = prod_{i<j} (x_i - x_j)."""
    out = Poly.const(n, one)
    for i in range(n):
        for j in range(i + 1, n):
            out = out * (Poly.var(n, i, one) - Poly.var(n, j, one))
    return out


def div_exact(poly, divisor):
    """Exact division by a single divisor, lex order (x_0 > x_1 > ...).

    The divisor's leading coefficient must be a unit of the coefficient
    ring (in our uses it is 1).
    """
    n = poly.nvars
    lead_e = max(divisor.terms)  # lex maximum
    lead_c = divisor.terms[lead_e]
    quotient = Poly.zero(n)
    rest = poly
    while rest.terms:
        e = max(rest.terms)
        if any(a < b for a, b in zip(e, lead_e)):
            raise ValueError("division not exact (leading term not divisible)")
        qe = tuple(a - b for a, b in zip(e, lead_e))
        qc = rest.terms[e]
        if lead_c != 1:
            # only supported for Fraction coefficients
            qc = qc / lead_c
        qterm = Poly(n, {qe: qc})
        quotient = quotient + qterm
        rest = rest - qterm * divisor
    return quotient


# --------------------------------------------------------------------------
# Kernels and the alternating pair product
# --------------------------------------------------------------------------


def kernel_poly(coeffs):
    """Bivariate kernel from coeffs[a] = [x^{m+1-a} y^a] K, a = 0..m+1."""
    m1 = len(coeffs) - 1
    return Poly(2, {(m1 - a, a): c for a, c in enumerate(coeffs) if c})


def embed_pair(biv, n, i, j):
    """Embed bivariate poly as K(x_i, x_j) in n variables."""
    out = {}
    for (a, b), c in biv.terms.items():
        e = [0] * n
        e[i] += a
        e[j] += b
        out[tuple(e)] = out.get(tuple(e), 0) + c
    return Poly(n, out)


def pair_product(biv, n, one=1):
    """prod_{i<j} biv(x_i, x_j)."""
    out = Poly.const(n, one)
    for i in range(n):
        for j in range(i + 1, n):
            out = out * embed_pair(biv, n, i, j)
    return out


def G(kernel, n, one=1):
    """G_N(K) = Alt_N(prod_{i<j} K(x_i,x_j)) / Delta_N, exactly."""
    if n == 1:
        return Poly.const(1, one)
    numerator = alt(pair_product(kernel, n, one))
    return div_exact(numerator, vandermonde(n, one))


def C_N(d, n):
    """C_N(d) = prod_{j=1}^N sum_{h=0}^{j-1} (-d)^h  (equation (1.3))."""
    # multiplicative identity of the ring containing d
    one = (d * 0) + 1 if not isinstance(d, (int, Fraction)) else Fraction(1)
    out = one
    for j in range(1, n + 1):
        s = one * 0
        term = one
        for _ in range(j):
            s = s + term
            term = term * (-d)
        out = out * s
    return out


def p_schur(m):
    """p(x,y) = (x^{m+1} - y^{m+1})/(x - y) on the curve t = q."""
    return Poly(2, {(m - h, h): 1 for h in range(m + 1)})


def dm_parameters(m):
    """(q, t) as Laurent monomials in u parameterising D_m.

    m = 2k:   (q, t) = (u^2, u^{1-2k})
    m = 2s+1: (q, t) = (u, -u^{-s})   (u = q)
    m = 1:    D_1 = {t = -1}, take (q, t) = (u, -1).
    """
    if m == 1:
        return Laurent.u_pow(1), Laurent.const(-1)
    if m % 2 == 0:
        k = m // 2
        return Laurent.u_pow(2), Laurent.u_pow(1 - 2 * k)
    s = (m - 1) // 2
    return Laurent.u_pow(1), Laurent.monomial(-1, -s)


def p_dm(m):
    """p(x,y) = prod_{h=0}^{m-1} (x - t q^h y) on D_m (Laurent coeffs)."""
    q, t = dm_parameters(m)
    out = Poly.const(2, Laurent.const(1))
    for h in range(m):
        factor = Poly(
            2, {(1, 0): Laurent.const(1), (0, 1): -(t * q ** h)}
        )
        out = out * factor
    return out


def p_monomial(m):
    """p(x,y) = x^m + y^m, forced at N=2 on t = 1 (Theorem 3.1 proof)."""
    return Poly(2, {(m, 0): 1, (0, m): 1})


def kernel_e_beta(p, e, beta, one=1):
    """K_{e,beta} = ((x-y) p(x,y) / (x^e - y^e)) (x^e - beta y^e), eq. (1.5).

    Raises ValueError if x^e - y^e does not divide (x-y) p(x,y).
    """
    x = Poly.var(2, 0, one)
    y = Poly.var(2, 1, one)
    numerator = (x - y) * p
    denom = Poly(2, {(e, 0): one, (0, e): -one})
    quotient = div_exact(numerator, denom)
    return quotient * Poly(2, {(e, 0): one, (0, e): -beta})


def kernel_monomial_curve(m):
    """K(x,y) = x^m (x - y), the unique kernel on t = 1."""
    return Poly(2, {(m + 1, 0): 1, (m, 1): -1})


def kernel_qt3(which=0):
    """Kernels on q t^3 = 1 (m = 1), parameterised by t = u, q = u^-3.

    which=0: (x - t y)(x - t^{-2} y),  d = t^{-1}
    which=1: (x - t^{-1} y)(x - t^2 y), d = t
    """
    if which == 0:
        a, b = Laurent.u_pow(1), Laurent.u_pow(-2)
    else:
        a, b = Laurent.u_pow(-1), Laurent.u_pow(2)
    one = Laurent.const(1)
    f1 = Poly(2, {(1, 0): one, (0, 1): -a})
    f2 = Poly(2, {(1, 0): one, (0, 1): -b})
    return f1 * f2


def a_of_kernel(kernel):
    """a = max{j : (xy)^j divides K} (Corollary 1.4)."""
    return min(min(a, b) for a, b in kernel.terms)


def shifted_staircase(m, a, n):
    """lambda^{(N)}_i = (m - 2a)(N - i) + a(N - 1), i = 1..N."""
    h = m - 2 * a
    return tuple(h * (n - 1 - i) + a * (n - 1) for i in range(n))


def random_kernel(m, rng, bound=3):
    """Random homogeneous kernel of degree m+1, [x^{m+1}]K = 1, Fraction."""
    coeffs = [Fraction(1)] + [
        Fraction(rng.randint(-bound, bound), rng.choice([1, 1, 2]))
        for _ in range(m + 1)
    ]
    return kernel_poly(coeffs)


# --------------------------------------------------------------------------
# Symmetric polynomials: monomial / Schur bases
# --------------------------------------------------------------------------


def monomial_symmetric(partition, n, one=1):
    lam = list(partition) + [0] * (n - len(partition))
    out = Poly.zero(n)
    for perm in set(itertools.permutations(lam)):
        out = out + Poly.monomial(n, perm, one)
    return out


def schur(partition, n, one=1):
    lam = list(partition) + [0] * (n - len(partition))
    exp = tuple(lam[i] + (n - 1 - i) for i in range(n))
    return div_exact(alt(Poly.monomial(n, exp, one)), vandermonde(n, one))


def partitions_of(total, max_len, max_part=None):
    if max_part is None:
        max_part = total
    if total == 0:
        yield ()
        return
    if max_len == 0:
        return
    for first in range(min(max_part, total), 0, -1):
        for rest in partitions_of(total - first, max_len - 1, first):
            yield (first,) + rest


def schur_expansion(poly):
    """Expand a symmetric homogeneous poly in the Schur basis.

    Greedy by lex order: s_lambda has leading monomial x^lambda with
    coefficient 1 and all other monomials lex-smaller.
    """
    n = poly.nvars
    rest = poly
    out = {}
    while rest.terms:
        lam = max(rest.terms)
        if list(lam) != sorted(lam, reverse=True):
            raise ValueError("not symmetric (leading exponent not a partition)")
        c = rest.terms[lam]
        lam_t = tuple(x for x in lam if x) or (0,)
        out[lam_t] = out.get(lam_t, 0) + c
        one = c * 0 + 1 if not isinstance(c, (int, Fraction)) else Fraction(1)
        rest = rest - schur(lam, n, one).scale(c)
    return out


def dominates(lam, mu):
    """True iff partition lam dominates mu (same total assumed)."""
    s_lam = s_mu = 0
    for a, b in itertools.zip_longest(lam, mu, fillvalue=0):
        s_lam += a
        s_mu += b
        if s_lam < s_mu:
            return False
    return True


# --------------------------------------------------------------------------
# Macdonald operator M_1 and the one-row formula
# --------------------------------------------------------------------------


def eigenvalue(partition, n, q, t):
    """E_lambda^{(N)} = sum_i q^{lambda_i} t^{N-i}."""
    lam = list(partition) + [0] * (n - len(partition))
    out = q * 0
    for i in range(n):
        out = out + q ** lam[i] * t ** (n - 1 - i)
    return out


def macdonald_eigen_residual(f, partition, q, t):
    """Numerator of M_1 f - E_lambda f over the common denominator Delta.

    M_1 f = sum_i [prod_{j != i} (t x_i - x_j)/(x_i - x_j)] f(..., q x_i, ...)
    and Delta / prod_{j != i} (x_i - x_j)
        = (-1)^i prod_{a<b, a,b != i} (x_a - x_b),
    so the residual numerator is an exact polynomial; it vanishes iff f
    is an eigenfunction with eigenvalue E_lambda.
    """
    n = f.nvars
    one = q * 0 + 1
    total = Poly.zero(n)
    for i in range(n):
        term = f.scale_var(i, q)
        for j in range(n):
            if j != i:
                term = term * (
                    Poly.var(n, i, t) - Poly.var(n, j, one)
                )
        for a in range(n):
            for b in range(a + 1, n):
                if a != i and b != i:
                    term = term * (Poly.var(n, a, one) - Poly.var(n, b, one))
        total = total + term if i % 2 == 0 else total - term
    e = eigenvalue(partition, n, q, t)
    return total - f.scale(e) * vandermonde(n, one)


def _q_pochhammer(a, q, n):
    out = Fraction(1)
    for j in range(n):
        out *= 1 - a * q ** j
    return out


def one_row_p(m, q, t):
    """P_{(m)}(x, y; q, t) by formula (2.2); q, t Fractions, bivariate."""
    q, t = Fraction(q), Fraction(t)
    terms = {}
    denom = _q_pochhammer(t, q, m)
    for j in range(m + 1):
        c = (
            _q_pochhammer(q, q, m)
            * _q_pochhammer(t, q, j)
            * _q_pochhammer(t, q, m - j)
            / (denom * _q_pochhammer(q, q, j) * _q_pochhammer(q, q, m - j))
        )
        if c:
            terms[(m - j, j)] = c
    return Poly(2, terms)


# --------------------------------------------------------------------------
# Schur-basis coordinates (fast path)
#
# If F = Delta_N * sum_lambda c_lambda s_lambda then, since
# Delta_N s_lambda = det(x_i^{lambda_j + N - j}) is a signed sum of the
# permutations of the exponent lambda + delta_N, the coefficient c_lambda
# is exactly [x^{lambda + delta_N}] F.  Applied to F = Alt_N(prod K) this
# gives the Schur expansion of G_N(K) directly from the monomials of the
# pair product, with no antisymmetrizer expansion and no division.
# --------------------------------------------------------------------------


def _sorting_sign(exp):
    """Sign of the permutation sorting exp decreasingly (entries distinct)."""
    inv = sum(
        1
        for i in range(len(exp))
        for j in range(i + 1, len(exp))
        if exp[i] < exp[j]
    )
    return -1 if inv % 2 else 1


def _trim(partition):
    lam = list(partition)
    while lam and lam[-1] == 0:
        lam.pop()
    return tuple(lam) or (0,)


def G_schur(kernel, n, one=1):
    """Schur expansion {lambda: coeff} of G_N(K), computed exactly."""
    if n == 1:
        return {(0,): one}
    delta = tuple(n - 1 - i for i in range(n))
    out = {}
    for exp, c in pair_product(kernel, n, one).terms.items():
        if len(set(exp)) < n:
            continue  # Alt_N kills monomials with a repeated exponent
        alpha = tuple(sorted(exp, reverse=True))
        lam = _trim(tuple(a - d for a, d in zip(alpha, delta)))
        out[lam] = out.get(lam, 0) + c * _sorting_sign(exp)
    return {lam: c for lam, c in out.items() if c}


def symmetric_schur_coeffs(poly, one=1):
    """Schur expansion of a symmetric polynomial via [x^{lambda+delta}]
    of poly * Delta_N."""
    n = poly.nvars
    delta = tuple(n - 1 - i for i in range(n))
    numerator = poly * vandermonde(n, one)
    out = {}
    for exp, c in numerator.terms.items():
        if all(exp[i] > exp[i + 1] for i in range(n - 1)):
            lam = _trim(tuple(a - d for a, d in zip(exp, delta)))
            out[lam] = c
    return out


_SCHUR_CACHE = {}


def schur_cached(partition, n, one=1):
    key = (tuple(partition), n, type(one).__name__)
    if key not in _SCHUR_CACHE:
        _SCHUR_CACHE[key] = schur(partition, n, one)
    return _SCHUR_CACHE[key]


def poly_from_schur(coeffs, n, one=1):
    out = Poly.zero(n)
    for lam, c in coeffs.items():
        out = out + schur_cached(lam, n, one).scale(c)
    return out


def G_explicit(kernel, n, one=1):
    """G_N(K) as an explicit polynomial (via its Schur expansion)."""
    return poly_from_schur(G_schur(kernel, n, one), n, one)


def macdonald_eigen_point_residual(f, partition, q, t, point):
    """(M_1 f - E_lambda f)(point) with exact Fraction arithmetic.

    q, t and the coordinates are Fractions; f has Fraction coefficients.
    """
    n = f.nvars
    total = Fraction(0)
    for i in range(n):
        factor = Fraction(1)
        for j in range(n):
            if j != i:
                factor *= (t * point[i] - point[j]) / (point[i] - point[j])
        shifted = list(point)
        shifted[i] = q * point[i]
        total += factor * f.evaluate(shifted)
    lam = list(partition) + [0] * (n - len(partition))
    e = sum(q ** lam[i] * t ** (n - 1 - i) for i in range(n))
    return total - e * f.evaluate(point)


def laurent_div_exact(a, b):
    """Exact quotient a / b in Q[u, u^-1] (b nonzero); raises if inexact."""
    if b.is_zero():
        raise ZeroDivisionError("Laurent division by zero")
    if a.is_zero():
        return Laurent()
    # clear negative powers: work with ordinary polynomials in u
    shift_a = -min(a.terms)
    shift_b = -min(b.terms)
    pa = {e + shift_a: c for e, c in a.terms.items()}
    pb = {e + shift_b: c for e, c in b.terms.items()}
    lead_b = max(pb)
    quotient = {}
    rest = dict(pa)
    while rest:
        lead = max(rest)
        if lead < lead_b:
            raise ValueError("Laurent division not exact")
        e = lead - lead_b
        c = rest[lead] / pb[lead_b]
        quotient[e] = quotient.get(e, Fraction(0)) + c
        for be, bc in pb.items():
            rest[be + e] = rest.get(be + e, Fraction(0)) - c * bc
            if not rest[be + e]:
                del rest[be + e]
    return Laurent({e + shift_b - shift_a: c for e, c in quotient.items()})


def quad_div(a, b):
    """a / b in Q(sqrt(-2))."""
    if isinstance(a, (int, Fraction)):
        a = Quad(a)
    if isinstance(b, (int, Fraction)):
        b = Quad(b)
    norm = b.a * b.a + 2 * b.b * b.b
    if not norm:
        raise ZeroDivisionError("Quad division by zero")
    num = a * Quad(b.a, -b.b)
    return Quad(num.a / norm, num.b / norm)
