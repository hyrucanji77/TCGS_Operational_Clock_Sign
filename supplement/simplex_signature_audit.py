"""Independent local audit of arXiv:2610.31776v1, Eq. (12) and Table V.

Run: python simplex_signature_audit.py   (requires NumPy)
Samples independent 4-simplices at k=2, without an action or gluing.
The two measures use the same independent uniform variates. Uniform in
squared length is an alternative measure, not a change of integration
variable with the original Jacobian. Face filters are extra diagnostics,
not proposed physical laws. Each table row uses its own denominator.
The final example and probability bounds are analytic checks independent
of the random samples. The bounds apply to uniform lengths only.
A separate fixed-order computation estimates rare cells at k=0,1,2.
The full program produces Table B.1 of the paper and Table S.1 of the
supplement. Leave assertions enabled.
"""
from fractions import Fraction
from itertools import combinations
from math import factorial
import numpy as np

SEED, N, BATCH = 20261227, 1_000_000, 25_000
EDGES = list(combinations(range(5), 2))
FACES = list(combinations(range(5), 4))
ROWS = ("all", "face 0123 positive", "any positive face", "all five faces positive", "no positive face")


def gram(squares, vertices):
    """Use the last vertex as origin. Positive diagonal rescaling recovers Eq. (12)."""
    ids, origin = list(vertices[:-1]), vertices[-1]
    radial = squares[:, ids, origin]
    internal = squares[:, np.array(ids)[:, None], ids]
    return (radial[:, :, None] + radial[:, None, :] - internal) / 2


def classify(matrices):
    eig = np.linalg.eigvalsh(matrices)
    if np.any(np.abs(eig) < 1e-11):
        raise ArithmeticError("Nearly singular matrix. Inspect before assigning a signature.")
    return np.sum(eig < 0, axis=1)


def count(squared_edges):
    n = len(squared_edges)
    squares = np.zeros((n, 5, 5))
    for j, (u, v) in enumerate(EDGES):
        squares[:, u, v] = squares[:, v, u] = squared_edges[:, j]
    negatives = classify(gram(squares, tuple(range(5))))
    pos = np.stack([classify(gram(squares, face)) == 0 for face in FACES], axis=1)
    any_pos = pos.any(axis=1)
    assert np.all(negatives[any_pos] <= 1)
    assert np.all(pos[negatives == 0])
    masks = (np.ones(n, dtype=bool), pos[:, 0], any_pos, pos.all(axis=1), ~any_pos)
    return np.array([np.bincount(negatives[m], minlength=5) for m in masks])


def test_examples():
    # Base 0123 is a regular tetrahedron of side 8. Its circumradius squared is 24.
    test = np.array([[64. if j < 4 else q for i, j in EDGES] for q in (23., 25.)])
    results = count(test)
    assert results[0].tolist() == [1, 1, 0, 0, 0]
    assert results[3].tolist() == [1, 1, 0, 0, 0]


def test_rare_example():
    """An interior k=2 simplex with one positive and three negative directions."""
    # P_i=(i*a,z_i), a=9/4, z_0=z_4=0 and z_i=(1/2)*e_i for i=1,2,3.
    # Work in units of 1/4 so that all ten squared lengths times 16 are integers.
    points4 = np.zeros((5, 4), dtype=np.int64)
    points4[:, 0] = 9 * np.arange(5)
    points4[1:4, 1:] = 2 * np.eye(3, dtype=np.int64)
    delta = np.array([points4[j] - points4[i] for i, j in EDGES])
    q16 = delta[:, 0] ** 2 - (delta[:, 1:] ** 2).sum(axis=1)
    assert (q16.min(), q16.max()) == (73, 1296)
    assert np.all((16 * 2**2 < q16) & (q16 < 16 * 10**2))
    # Expanding along P_4 gives |det W| = 9*(1/2)^3, W=[P_1 ... P_4].
    # The Gram is congruent to diag(1,-1,-1,-1). Check via edges alone too.
    w4 = points4[1:].T
    assert not np.any(w4[1:, 3]) and np.array_equal(w4[1:, :3], np.diag([2, 2, 2]))
    det_w = -Fraction(int(w4[0, 3] * np.prod(w4[1:, :3].diagonal())), 4**4)
    det_gram = -det_w**2
    assert det_gram == Fraction(-81, 64)
    result = count(q16[None, :] / 16)
    assert result[0].tolist() == [0, 0, 0, 1, 0]
    assert np.array_equal(result[0], result[4])
    return det_gram


def uniform_length_upper_bound(k):
    """Exact upper bound on P(1,3,0) for ten iid uniform lengths in (k,10]."""
    k = Fraction(k)
    if not 0 <= k < 10:
        raise ValueError("Expected 0 <= k < 10")
    # Order vertices by the sole positive coordinate, up to reversal. The
    # reverse triangle inequality gives S <= 10 for the sum of four successive
    # lengths, and places each other length in an interval of width 10-S.
    # With L=10-4k and x_i=successive length minus k, integrate (L-sum x)^6
    # over the nonnegative four-simplex sum x <= L, giving 6! L^10 / 10!.
    orders = factorial(5) // 2
    L = max(0, 10 - 4 * k)
    return Fraction(orders * factorial(6), factorial(10)) * (L / (10 - k))**10


def main():
    test_examples()
    rng = np.random.Generator(np.random.PCG64(SEED))
    counts = np.zeros((2, len(ROWS), 5), dtype=np.int64)
    for start in range(0, N, BATCH):
        u = rng.random((min(N - start, BATCH), 10))
        counts[0] += count((2. + 8. * u) ** 2)
        counts[1] += count(4. + 96. * u)
    print(f"numpy={np.__version__}, PCG64 seed={SEED}, N={N} per measure")
    print("Columns in order: (4,0), (3,1), (2,2), (1,3), (0,4)")
    for name, table in zip(("uniform length", "uniform squared length"), counts):
        print(name)
        assert table[0].sum() == N and np.all(table[2] + table[4] == table[0])
        for label, row in zip(ROWS, table):
            print(f"{label:25s} n={row.sum():7d}  counts={row.tolist()}  %={np.round(100 * row / row.sum(), 4)}")
        print(f"Fraction of (3,1) cells with no positive tetrahedral face: {table[4,1]/table[0,1]:.5%}")

    det_gram = test_rare_example()
    bound = uniform_length_upper_bound(2)
    assert bound == Fraction(1, 84 * 4**10)
    assert uniform_length_upper_bound(Fraction(5, 2)) == 0
    assert not np.any(counts[:, 0, 4])
    print("Analytic checks for positive edge squares")
    print("(0,4,0) is impossible because every radial edge has positive square.")
    print(f"(1,3,0) is possible at k=2. For a=9/4, epsilon=1/2, "
          f"min square=73/16, max square=81, det Gram={det_gram}.")
    print("The strict interior example has an open neighborhood of the same signature.")
    print(f"Observed (1,3,0) counts by measure: {counts[:, 0, 3].tolist()}. "
          "A zero count does not imply zero probability.")
    print(f"Uniform lengths only, k=2: 0 < P(1,3,0) <= {bound} "
          f"(approximately {float(bound):.10g}).")
    lower = max(Fraction(0), 1 - N * bound)
    print(f"Union bound for {N} simplices: P(zero occurrences) >= {lower} "
          f"(approximately {float(lower):.10g}).")


def order_volume():
    # Supplement Eq. (S.4). On 0 <= v <= u <= 1 the positive rectangular term
    # integrates to 2/3 times integral_0^1 u^4 du.
    rectangle = Fraction(2, 3) / 5
    # Integrate the triangular correction using t = 2*u-1.
    # After the inner integral the terms are t^4/4 and (1-t)*t^3/6.
    removed = (Fraction(1, 4*5) + (Fraction(1, 4)-Fraction(1, 5))/6) / 2
    assert removed == Fraction(7, 240)
    fraction = (rectangle-removed) / 6
    assert fraction == Fraction(5, 288)
    return fraction


def ordered_upper_bound(k):
    return uniform_length_upper_bound(k) * order_volume()


def estimate_rare_signatures(n=10_000_000, batch=25_000, seed=20261228):
    """Estimate P(1,3,0) for iid uniform lengths via a fixed-order envelope.

    All forward triples must pass the reverse triangle test. Their longest
    edges determine the middle vertex of each triple, hence the entire order
    up to reversal. The 60 accepted order regions are disjoint, even if the
    envelopes overlap. The probability multiplier already includes all 60.
    """
    triples = list(combinations(range(5), 3))
    long_edges = [(i, j) for i, j in combinations(range(5), 2) if j > i + 1]
    print(f"Fixed-order sampling for (1,3,0), PCG64, N={n} per k, batch={batch}")
    rows = []
    for k in (0, 1, 2):
        rng = np.random.Generator(np.random.PCG64(seed + k))
        L = 10 - 4 * k
        weight = (L / (10 - k))**10 / 84
        assert np.isclose(weight, float(uniform_length_upper_bound(k)), atol=0., rtol=1e-13)
        ordered = hits = 0
        for start in range(0, n, batch):
            m = min(batch, n - start)
            # The six free lengths give a marginal density proportional to
            # (10-S)^6 for the four successive lengths, whose sum is S.
            draws = L * rng.dirichlet((1, 1, 1, 1, 7), size=m)
            a, width = k + draws[:, :4], draws[:, 4]
            d = {(i, i + 1): a[:, i] for i in range(4)}
            for i, j in long_edges:
                d[i, j] = a[:, i:j].sum(axis=1) + width * rng.random(m)
            keep = np.ones(m, dtype=bool)
            for i, j, h in triples:
                keep &= d[i, h] > d[i, j] + d[j, h]
            size = int(keep.sum())
            ordered += size
            # Independent inertia test with vertex 4 as origin.
            q = np.zeros((size, 5, 5))
            for (i, j), lengths in d.items():
                q[:, i, j] = q[:, j, i] = lengths[keep]**2
            r = q[:, :4, 4]
            eig = np.linalg.eigvalsh((r[:, :, None] + r[:, None, :] - q[:, :4, :4]) / 2)
            if np.any(np.abs(eig) < 1.e-11):
                raise ArithmeticError("Nearly singular candidate. Check before classifying.")
            hits += int(np.count_nonzero((eig < 0).sum(axis=1) == 3))
        # The denominator includes every proposal, also those failing the order test.
        rate = hits / n
        prob = weight * rate
        se = weight * np.sqrt(rate * (1 - rate) / (n - 1))
        rows.append((k, ordered, hits, prob, float(se)))
        print(f"k={k} rigorous upper bound={float(ordered_upper_bound(k)):.12g}")
        print(f"k={k} seed={seed+k} ordered={ordered} hits={hits} "
              f"P={prob:.10g} MC_SE={se:.10g} expected_per_million={1.e6*prob:.8g}")
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    main()
    b2 = ordered_upper_bound(2)
    assert b2 == Fraction(5, 25367150592)
    print(f"Exact order fraction = {order_volume()}, k=2 upper bound = {b2}.")
    print(f"Improved lower bound on zero hits in one million cells = {float(1-N*b2):.10f}.")
    results = estimate_rare_signatures()
    assert [(r[1], r[2]) for r in results] == [(173343, 19731), (173266, 26014), (173737, 29096)]
    print("Supplement Table S.1 reproduced.")
