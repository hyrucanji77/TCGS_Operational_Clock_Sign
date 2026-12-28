"""Numerical checks for 'Can an operational clock determine the Lorentzian sign?'

Run python verify_clock_sign.py for the clock and algebraic checks.
Add --paired for the paired Monte Carlo difference (same directory as
simplex_signature_audit.py). All numerical controls are synthetic.
Henry Arellano-Peña, 2026. CC BY 4.0.
"""
from decimal import Decimal as D, getcontext
from itertools import combinations, product
import argparse
import platform
import numpy as np

getcontext().prec = 70
I = np.eye(3)


def check(actual, expected, tol=2e-11):
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def inertia(sym, tol=1e-10):
    d = np.linalg.eigvalsh(sym)
    return tuple(int(k) for k in ((d > tol).sum(), (d < -tol).sum(), (abs(d) <= tol).sum()))


def branch_action(v, e0, a, b):
    """Invert the odd, strictly increasing cubic by Newton iteration."""
    p = v / (2 * a)
    for j in range(40):
        delta = (2*a*p + 4*b*p**3 - v) / (2*a + 12*b*p*p)
        p -= delta
        if abs(delta) < D("1e-65"):
            break
    assert abs(2*a*p + 4*b*p**3 - v) < D("1e-63")
    return e0 + a*p**2 + b*p**4 - p*v


def quartic_rate(a, v):
    return branch_action(v, 2, a, 2) - branch_action(v, 1, D(1), 1)


def rate_tables():
    print("Table 1. eta, normalized response at z=1, inertia at reference")
    for eta, expected in [(-1, "0.60653"), (0, "1.00000"), (1, "1.64872")]:
        rate = (D(eta)/2).exp()
        assert f"{rate:.5f}" == expected
        print(eta, f"{rate:.5f}", inertia(np.diag([1, eta, eta, eta])))
    print("Table 2. a, r(0.1), centered contrast at epsilon=0.001, limit")
    refs = [("0.5", "0.997667790", "-0.4999961"),
            ("1", "1.000006069", "0.0000001"),
            ("2", "1.001244591", "0.2499999")]
    step = D("0.001")
    for anum, ref_rate, ref_contrast in refs:
        a = D(anum)
        r = quartic_rate(a, D("0.1"))
        c = (quartic_rate(a, step) + quartic_rate(a, -step)
             - 2*quartic_rate(a, D(0))) / step**2
        limit = (1 - 1/a)/2
        assert (f"{r:.9f}", f"{c:.7f}") == (ref_rate, ref_contrast)
        print(anum, f"{r:.9f}", f"{c:.7f}", limit)


def check_inertia():
    rng = np.random.default_rng(2781)
    for _ in range(96):
        r, p = rng.uniform(.7, 2), rng.normal(size=3)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        hess = (q * rng.choice([-2., -.5, 0., .4, 1.3], 3)) @ q.T
        B = np.empty((4, 4))
        B[0, 0] = r*r
        B[1:, 0] = B[0, 1:] = r*p
        B[1:, 1:] = np.outer(p, p) + r*hess
        n = inertia(hess)
        assert inertia(B) == (n[0]+1, n[1], n[2])
        check(B[1:, 1:] - np.outer(B[1:, 0], B[0, 1:])/r**2, r*hess)
    # Noncommuting positive matrices with a strict Loewner ordering.
    Ag = np.array([[4., .6, .1], [.6, 3., .25], [.1, .25, 2.]])
    Ae = Ag-np.diag([.9, .7, .5])
    assert np.linalg.norm(Ag@Ae-Ae@Ag) > .01
    assert inertia(Ae) == (3, 0, 0) and inertia(Ae-Ag) == (0, 3, 0)
    assert inertia(np.linalg.inv(Ae)-np.linalg.inv(Ag)) == (3, 0, 0)
    for z, expected in [(.5, (0, 3, 0)), (1., (0, 2, 1)), (1.5, (1, 2, 0))]:
        assert inertia(np.diag([z-1, -1, -1])) == expected
    print("Inertia, Schur complement, inverse ordering and radial curvature checks passed.")


def check_family():
    h = np.array([[2., .2, .1], [.2, 1.2, .0], [.1, .0, 1.5]])
    k = .35
    for v in (np.zeros(3), np.array([.2, -.3, .1]), np.array([.7, .15, -.4])):
        q = np.sqrt(1-k*v@h@v)
        flat = h@v
        en = np.array([.8, 1.2, 2.4])
        for alpha in (0., .3, 2.):
            W = en*q - alpha*(v@h@v)/2
            p = np.outer(en*k/q+alpha, flat)
            for j, ej in enumerate(en):
                M = (ej*k/q+alpha)*h + ej*k**2*np.outer(flat, flat)/q**3
                assert inertia(M) == (3, 0, 0)
                # Central derivative of the momentum map checks Eq. (25).
                def momentum(y):
                    return (ej*k/np.sqrt(1-k*y@h@y) + alpha)*(h@y)
                step = 1e-5
                numerical = np.column_stack([(momentum(v+step*u)-momentum(v-step*u))/(2*step) for u in I])
                check(M, numerical, 5e-9)
            for i, j in combinations(range(3), 2):
                gap = en[j]-en[i]
                rij = (W[j]-W[i])/gap
                check(rij, q)
                check(rij*(p[j]-p[i])/gap, k*flat)
            check(W[2]-W[0], (W[2]-W[1])+(W[1]-W[0]))
    print("Metric residual, common action and three-level closure checks passed.")


def check_bound():
    H = np.array([[-1., .25, 0.], [.25, -1., 0.], [0., 0., -.5]])
    dirs = [*I, I[0]+I[1], I[0]+I[2], I[1]+I[2]]
    step, delta = .1, .00001
    def rate(v):
        return 1 + v@H@v/2
    data = np.array([(rate(step*u)+rate(-step*u)-2)/step**2 for u in dirs])
    check(data, [-1., -1., -.5, -1.5, -1.5, -1.5])
    HH = np.diag(data[:3])
    for n, (i, j) in enumerate(combinations(range(3), 2)):
        HH[i,j] = HH[j,i] = (data[n+3]-data[i]-data[j])/2
    check(HH, H)
    margin = 4*(4*delta/step**2 + delta*np.max(abs(data)))
    check(margin, .01606)
    top = np.linalg.eigvalsh(HH)[-1]
    assert top < -margin
    other = -I.copy()
    other[0,1] = other[1,0] = 1.2
    check(np.linalg.eigvalsh(other)[-1], .2)
    print(f"Six-direction test: lambda_max={top:.6f}, 4b={margin:.6f}.")
    check_sharp_bound(HH, 4*delta/step**2 + delta*abs(data))


def check_sharp_bound(HH, bounds):
    """Enumerate the contrast-error box, using unnormalized pairwise sums."""
    def reconstruct(err):
        out = np.diag(err[:3])
        for n, (i, j) in enumerate(combinations(range(3), 2), start=3):
            out[i, j] = out[j, i] = (err[n]-err[i]-err[j])/2
        return out

    vertices = np.array(list(product((-1., 1.), repeat=6)))
    assert vertices.shape == (64, 6)
    spectra = np.linalg.eigvalsh([reconstruct(s) for s in vertices])
    sharp = (3 + np.sqrt(73))/4
    check(np.max(np.abs(spectra)), sharp)
    check([spectra.min(), spectra.max()], [-sharp, sharp])
    E = reconstruct(np.array([1., 1., 1., -1., -1., 1.]))
    check(np.linalg.eigvalsh(E), [(3-np.sqrt(73))/4, 1.5, sharp])
    b = max(bounds)
    check(b, .004015)
    check(sharp*b, .01158729375936247)
    # At the exact threshold the admissible perturbation can give a zero mode.
    assert inertia(-sharp*b*I + b*E) == (0, 2, 1)
    assert np.linalg.eigvalsh(HH)[-1] < -sharp*b
    # Also check every vertex with its own directional error allowance.
    assert all(np.linalg.eigvalsh(HH+reconstruct(s*bounds))[-1] < 0 for s in vertices)
    print(f"64 vertices: C6=(3+sqrt(73))/4={sharp:.12f}, b={b:.6f}, C6*b={sharp*b:.12f}.")


def check_twins_and_newtonian():
    """Homogeneous, additive readings with instantaneous, cost-free turns."""
    T, eps = 4.5, .15
    v, u = np.array([.25, -.1, .2]), np.array([1., 0., 1.])
    segments = np.array([v+eps*u, v-eps*u])
    check((T/2)*segments.sum(axis=0), T*v)
    for rate in (lambda y: np.sqrt(1-y@y), lambda y: np.exp(-(y@y)/2)):
        straight = T*rate(v)
        turned = sum((T/2)*rate(y) for y in segments)
        contrast = (rate(v+eps*u)+rate(v-eps*u)-2*rate(v))/(eps**2*rate(v))
        check((turned-straight)/straight, eps**2*contrast/2)
        assert turned < straight

    # Newtonian dispersions with separately specified rest energies and masses.
    rest = np.array([1., 3.])
    gap = rest[1]-rest[0]
    for excited in (1., 2., 3.):
        mass = np.array([2., excited])
        k = (mass[1]-mass[0])/gap
        p = np.outer(mass, v)
        energy = rest + np.sum(p*p, axis=1)/(2*mass)
        W = energy-p@v
        r = (W[1]-W[0])/gap
        check(r, 1-k*(v@v)/2)
        check(r*(p[1]-p[0])/gap - k*v, -k**2*(v@v)*v/2)
        check(r*r-(1-k*(v@v)), k**2*(v@v)**2/4)
        if k > 0:
            assert inertia(-k*I) == (0, 3, 0) and r*r > 1-k*(v@v)
    print("Homogeneous twin paths and Newtonian equal- and unequal-mass controls passed.")


def check_anchor():
    """Recover the common action from one independently calibrated level."""
    h = np.array([[1.4, .2, .1], [.2, 1., -.1], [.1, -.1, 1.2]])
    k, rest = .6, np.array([.8, 1.3, 2.1, 1.9])
    for v in (np.zeros(3), np.array([.4, -.1, .3]), np.array([-.25, .6, .2])):
        v2, flat = v@h@v, h@v
        q = np.sqrt(1-k*v2)
        for alpha in (0., .45):
            # Parametric strictly convex branches C(v)=-alpha*h(v,v)/2.
            p = np.outer(rest*k/q + alpha, flat)
            energy = rest/q + alpha*v2/2
            W = energy-p@v
            C = W[0]-rest[0]*q
            DC = rest[0]*k*flat/q-p[0]
            check(C, -alpha*v2/2)
            check(DC, -alpha*flat)
            check(W, rest*q + C)
            # Composite and constituents must belong to one comparison graph.
            for c in (2, 3):  # Additive and nonadditive rest energies.
                J = W[c]-W[0]-W[1]
                delta = rest[c]-rest[0]-rest[1]
                DJ = p[0]+p[1]-p[c]
                check(delta*q-J, C)
                check(-delta*k*flat/q-DJ, DC)
            for i, j in combinations(range(3), 2):
                check(p[j]/rest[j]-p[i]/rest[i], (1/rest[i]-1/rest[j])*DC)
                check((p[j]-p[i])/(rest[j]-rest[i]), k*flat/q)
                check((p[j]+DC)/rest[j], (p[i]+DC)/rest[i])
            for j, ej in enumerate(rest):
                corrected_p = p[j]+DC
                corrected_E = energy[j]-C+DC@v
                check(corrected_E, ej/q)
                check(corrected_p, ej*k*flat/q)
                check(corrected_E**2, ej**2 + corrected_p@np.linalg.solve(h, corrected_p)/k)
                if alpha == 0:
                    check(energy[j]**2, ej**2 + p[j]@np.linalg.solve(h, p[j])/k)
    print("Zero and calibrated nonzero common actions and branch energy relations passed.")
    print("Composite action and normalized momenta passed.")


def check_anchor_v3():
    """Separate a known action reference from equality of the calibrated rates."""
    K = np.array([[.6, .1, 0.], [.1, .8, .05], [0., .05, .5]])
    G = np.array([[-.12, .03, .01], [.03, .08, 0.], [.01, 0., -.06]])
    energies = (1., 2.5)
    v = np.array([.3, -.2, .1])
    q = 1-v@K@v/2
    for scale in (0., 1.):
        HC = scale*G
        C = v@HC@v/2
        W = [e*q+C for e in energies]
        check((W[1]-W[0])/(energies[1]-energies[0]), q)
        for e, w in zip(energies, W):
            # With W_0 identically zero, the reference rate is w/e.
            q_ref = w/e
            check(q_ref-q, C/e)
            if scale == 0:
                check(q_ref, q)
            else:
                assert abs(q_ref-q) > 1e-5
            # An independently specified nonzero reference can also mismatch.
            e0, w0 = .4, .4-.03*(v@v)
            departure = (w-w0)/(e-e0)-q
            check(C, w0-e0*q+(e-e0)*departure)
            # Here D^2q=-K, D^2C=HC, and M=-D^2W.
            M = e*K-HC
            check(-M/e - (-K), HC/e)
            check((M+HC)/e, K)
            radius = np.linalg.norm(HC, ord=2)
            margin = (np.linalg.eigvalsh(M)[0]-radius)/e
            assert 0 < margin <= np.linalg.eigvalsh(K)[0]+1e-13
            if scale:
                assert np.linalg.norm(M@HC-HC@M) > 1e-4
    print("Shared and mismatched reference rates, perturbed identity and operator-norm margin passed.")

    # Isotropy reduces each rest Hessian to one coefficient times I. Compute
    # it from independent branch-action values at 70-digit working precision.
    h = D("1e-10")
    def rest_curvature(f):
        return (f(h)+f(-h)-2*f(D(0)))/h**2

    print("Table 2 audit: a, D2(Wg/eg), D2(We/ee), D2q, D2C (coefficients of I)")
    for a, expected in [(D(".5"), [-.5, -.5, -.5, 0.]),
                        (D(1), [-.5, -.25, 0., -.5]),
                        (D(2), [-.5, -.125, .25, -.75])]:
        def wg(x):
            return branch_action(x, 1, D(1), 1)
        def we(x):
            return branch_action(x, 2, a, 2)
        def common(x):
            return 2*wg(x)-we(x)
        hg, he, hq, hc = map(float, (rest_curvature(wg), rest_curvature(we)/2,
                                     rest_curvature(lambda x: quartic_rate(a, x)),
                                     rest_curvature(common)))
        check([hg, he, hq, hc], expected)
        check([hg-hq, he-hq], [hc, hc/2])
        check([-hg+hc, (-2*he+hc)/2], [-hq, -hq])
        assert hg < 0 and he < 0
        # The strict margin holds, saturates, and fails in successive rows.
        check(-hg-abs(hc), -hq)
        x = D(".1")
        qx = quartic_rate(a, x)
        check([float(wg(x)-qx), float(we(x)/2-qx)],
              [float(common(x)), float(common(x)/2)])
        # Even the first row has nonzero common action away from rest.
        assert abs(common(x)) > D("1e-6")
        if a == D(".5"):
            step = D("1e-5")
            check(float(common(step)/step**4), -15/8, 1e-8)
            print("Leading fourth-order common term for a=1/2 agrees with -15/8.")
        print(a, *(f"{round(y, 6) or 0.:.6f}" for y in (hg, he, hq, hc)))


def check_spectral_bound():
    """Quadratic levels E_e(p)=e+p^T M_e^{-1}p/2, M_e=alpha I-e H."""
    alpha, kappa = 4., .5
    finite = (1., 2., 4., 6.)
    ladder = (1., 4., 32., 1024., 2.**20)  # Finite probes of the unbounded laws.
    u = np.array([.5, .5, 0.])
    for H, levels, expected in (
        (kappa*I, finite, (3, 0, 0)),
        (0.*I, ladder, (0, 0, 3)),
        (-kappa*I, ladder, (0, 3, 0)),
        (-np.outer(u, u), ladder, (0, 1, 2)),
    ):
        M = [alpha*I-e*H for e in levels]
        assert inertia(H) == expected
        for v in (np.zeros(3), np.array([.25, -.125, .375])):
            q = 1 + (v@H@v)/2
            assert q > 0
            W = []
            for e, mass in zip(levels, M):
                assert e > 0 and inertia(mass) == (3, 0, 0)
                p = mass@v
                grad = np.linalg.solve(mass, p)
                check(grad, v)
                energy = e + p@grad/2
                assert energy > 0
                W.append(energy - p@v)
                check(W[-1], e*q-alpha*(v@v)/2)
            for i, j in combinations(range(len(levels)), 2):
                gap = levels[j]-levels[i]
                for shift in (0., -16.):
                    d = (levels[j]+shift)-(levels[i]+shift)
                    check(d, gap)
                    check(((W[j]+shift)-(W[i]+shift))/d, q)
                check(M[j], M[i]-gap*H)
                check(M[i]/gap-H, M[j]/gap)
                assert inertia(M[i]/gap-H) == (3, 0, 0)
                # The normalized matrix in the limiting identity has exact
                # residual P_i / gap in every finite comparison.
                check(M[j]/gap + H, M[i]/gap)
                if np.linalg.eigvalsh(H)[-1] <= 0.:
                    check(np.linalg.eigvalsh(M[j]/gap)[0],
                          np.linalg.eigvalsh(-H)[0] + np.linalg.eigvalsh(M[i])[0]/gap)
                    assert inertia(M[j]-M[i])[2] == expected[2]
    # Stable upper levels can approach the cutoff, saturating the bound
    # only in the limit. At the endpoint the upper inertia vanishes.
    cutoff = alpha/kappa
    for eps in (1., 2.**-8, 2.**-24):
        gap = cutoff-eps-finite[0]
        slack = (alpha-kappa*finite[0])/gap-kappa
        check(slack, kappa*eps/gap)
        assert slack > 0
    assert alpha-kappa*cutoff == 0.
    print("Spectral bound: shared rates, energy shifts and sharp finite gap passed.")
    print("Ladder examples: equal masses, strict concavity and partial degeneracy passed.")


def check_harmonic_velocity():
    """Average a synthetic response over three full periods in a unit direction."""
    periods, omega, n = 3, 1.7, 2048
    s = np.arange(n)*(periods*2*np.pi/omega/n)
    cosine = np.cos(omega*s)
    check([np.mean(cosine**j) for j in range(1, 5)], [0., .5, 0., 3/8])
    # Mixed odd and even powers check both odd cancellation and the quartic remainder.
    r0, d1, d2, d3, d4 = 1.3, .25, -.8, .5, 2.4
    errors = []
    for amplitude in (.2, .1):
        speed = amplitude*cosine
        rates = r0 + d1*speed + d2*speed**2/2 + d3*speed**3/6 + d4*speed**4/24
        assert np.all(rates > 0)
        shift = np.mean(rates)/r0-1
        leading = amplitude**2*d2/(4*r0)
        errors.append(shift-leading)
        check(shift, leading + amplitude**4*d4/(64*r0))
        # Equation (42). The positive quartic attains the Taylor allowance.
        calibration = -d2/r0
        allowance = abs(d4)*amplitude**2/(16*r0)
        check(4*shift/amplitude**2+calibration, allowance)
        sigma, xi = 2e-7, 3e-5
        for sign_d, sign_m in product((-1,1),repeat=2):
            residual = 4*(shift+sign_d*sigma)/amplitude**2 + calibration + sign_m*xi
            assert abs(residual) <= 4*sigma/amplitude**2 + allowance + xi + 1e-12
    check(errors[0], 16*errors[1])
    print("Equation (42) passed at the Taylor bound and all four error corners.")
    print("Harmonic velocity: quadratic fractional shift and fourth-order remainder passed.")


def check_height():
    h = np.array([[1.5, .2, .0], [.2, 1., .3], [.0, .3, 1.3]])
    A, k = .82, 1.2
    ell = np.array([.13, -.74, .3])
    N2 = A+ell@np.linalg.solve(h, ell)/k
    g = np.zeros((4, 4))
    g[0,0], g[0,1:], g[1:,0], g[1:,1:] = -A, -ell, -ell, k*h
    for t in (.25, 1., 4.):
        for x in (np.zeros(3), np.array([2., -4., .1])):
            P = np.zeros((4, 4))
            P[1:,:3] = np.array([[1., .3, .0], [0., 1., .4], [.2, .0, 1.]])
            P[0,3], P[1:,3] = t, x
            vertices = np.vstack((np.zeros(4), P.T))
            diff = vertices[:,None,:]-vertices[None,:,:]
            squares = np.einsum('abi,ij,abj->ab', diff, g, diff)
            radial = squares[0, 1:]
            K = (radial[:,None]+radial[None,:]-squares[1:,1:])/2
            check(K, P.T@g@P)
            assert inertia(K) == (3,1,0)
            S, c, d = K[:3,:3], K[:3,3], K[3,3]
            check(d-c@np.linalg.solve(S, c), -N2*t*t)
    import simplex_signature_audit as sm
    sm.test_examples()
    print("Signed heights for two lateral displacements at each of three marks passed.")
    print("Side-8 tetrahedral controls: squared heights -1 and +1, all faces positive.")


def paired_difference():
    import simplex_signature_audit as sm
    rng = np.random.Generator(np.random.PCG64(sm.SEED))
    cross = np.zeros((2, 2), dtype=np.int64)
    def hit(edges):
        s = np.zeros((len(edges), 5, 5))
        for j, (u, v) in enumerate(sm.EDGES):
            s[:,u,v] = s[:,v,u] = edges[:,j]
        return (sm.classify(sm.gram(s, tuple(range(5)))) == 1).astype(int)
    for start in range(0, sm.N, sm.BATCH):
        u = rng.random((min(sm.N-start, sm.BATCH), 10))
        a, b = hit((2+8*u)**2), hit(4+96*u)
        cross += np.bincount(2*a+b, minlength=4).reshape(2,2)
    assert cross[1,:].sum() == 853430 and cross[:,1].sum() == 754237
    np.testing.assert_array_equal(cross, [[87394, 59176], [158369, 695061]])
    mean = (cross[1,0]-cross[0,1])/sm.N
    se = np.sqrt(((cross[1,0]+cross[0,1])/sm.N - mean**2)/(sm.N-1))
    print("Rows = uniform length, columns = uniform squared length. Index 1 means (3,1,0).")
    print(cross)
    print(f"Paired difference = {100*mean:.4f} percentage points, SE = {100*se:.8f} points.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true", help="repeat paired cell draws")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, decimal precision {getcontext().prec}")
    rate_tables()
    check_inertia()
    check_family()
    check_bound()
    check_height()
    check_twins_and_newtonian()
    check_anchor()
    check_anchor_v3()
    check_spectral_bound()
    check_harmonic_velocity()
    if args.paired:
        paired_difference()
    print("Checks completed.")

