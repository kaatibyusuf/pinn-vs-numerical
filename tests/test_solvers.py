import numpy as np

from pinnlab.heat import HeatParams, crank_nicolson, exact, ftcs
from pinnlab.projectile import ProjectileParams, reference_solution, rk4, scipy_rk45


def _rk4_error(p, n):
    t, s = rk4(p, n)
    ref = reference_solution(p, t)
    return np.abs(s - ref).max()


def test_projectile_stays_above_ground_and_drag_matters():
    p = ProjectileParams()
    t = np.linspace(0, p.T, 201)
    ref = reference_solution(p, t)
    assert ref[:, 1].min() >= 0.0
    assert ref[-1, 1] > 1.0, "choose T so the projectile is clearly airborne at the end"
    # drag must reduce the range compared with the vacuum parabola
    vacuum_x = p.vx0 * p.T
    assert ref[-1, 0] < vacuum_x * 0.8


def test_rk4_is_fourth_order():
    p = ProjectileParams()
    e1, e2 = _rk4_error(p, 20), _rk4_error(p, 40)
    order = np.log2(e1 / e2)
    assert 3.6 < order < 4.4


def test_scipy_rk45_meets_tolerance():
    p = ProjectileParams()
    t = np.linspace(0, p.T, 201)
    ref = reference_solution(p, t)
    sol, nfev = scipy_rk45(p, t, rtol=1e-9)
    assert np.abs(sol - ref).max() < 1e-6
    assert nfev > 0


def test_heat_exact_satisfies_pde_and_conditions():
    p = HeatParams()
    x = np.linspace(0, 1, 401)
    t = np.array([0.05, 0.1])
    h, dt = x[1] - x[0], 1e-6
    u = exact(p, x, t)
    uxx = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / h ** 2
    ut = (exact(p, x, t + dt) - exact(p, x, t - dt))[:, 1:-1] / (2 * dt)
    assert np.abs(ut - p.alpha * uxx).max() < 1e-2
    assert np.allclose(u[:, 0], 0) and np.allclose(u[:, -1], 0)
    assert np.allclose(exact(p, x, np.array([0.0]))[0], p.initial(x))


def _heat_error(scheme, p, nx):
    out = scheme(p, nx)
    return np.abs(out["U"] - exact(p, out["x"], out["t"])).max()


def test_fdm_converge_with_refinement_and_are_stable():
    p = HeatParams()
    ftcs_errors = [_heat_error(ftcs, p, nx) for nx in (11, 21, 41)]
    cn_errors = [_heat_error(crank_nicolson, p, nx) for nx in (11, 21, 41)]
    assert ftcs_errors[0] > ftcs_errors[1] > ftcs_errors[2]
    assert cn_errors[0] > cn_errors[1] > cn_errors[2]
    assert ftcs(p, 41)["r"] <= 0.5
    # second-order behaviour: halving dx cuts the error by roughly 4
    assert 3.0 < ftcs_errors[1] / ftcs_errors[2] < 5.5
