#!/usr/bin/env python
r"""B8 -- Rotation and projection: what the mean line-of-sight velocity says about the
rotation strength lambda and the inclination i.

The question
------------
A Plummer cluster rotates by Lynden-Bell's (1960) velocity reversal with reversal
probability lambda (0 <= lambda <= 1) and is seen at inclination i. Along the sky
x-axis the mean line-of-sight velocity is lambda sin(i) times a fixed profile, so that
channel measures only the product. The red-team (2026-12-18) measured that the 2-D map
of the same mock separates lambda from i (Delta chi^2 = 10.7 and 15.1 between the truth
and two points of the lambda sin i ridge, 16 x 4 bins, N = 2e4). This script derives the
exact projected mean-velocity map, checks it against large library draws, and measures
what each channel constrains.

Model and derivation
--------------------
Isotropic Plummer, f_2(E) ~ (-E)^(7/2), potential psi = G M / sqrt(r^2 + a^2), density
rho = (3 M a^2 / 4 pi) (a^2 + r^2)^(-5/2). ``build_cluster(rotation=lam)`` reflects v_phi
of each star with L_z < 0 with probability lam, which samples f = f_2 [1 + lam Sgn(L_z)].

(1) Mean velocity. Given its speed v, an isotropic star has |v_phi|/v distributed as
    |cos| of a uniform direction, mean 1/2, and the reversal gives <v_phi> = lam <|v_phi|>:
        u(x) = (lam / 2) <v>(r) phi_hat,   <v>(r) = c_v sqrt(2 psi),
    c_v = B(2, 9/2) / B(3/2, 9/2) = 1024 / (693 pi) for f_2 ~ (-E)^(7/2). Hence
        rho <v> = Q0 (a^2 + r^2)^(-11/4),   Q0 = (3 M a^2 / 4 pi) c_v sqrt(2 G M).
(2) Projection. ``project_los`` tilts the cluster by i about sky x, observer on +z: sky
    X = x, Y = y cos i - z sin i, depth Z = y sin i + z cos i, and v_los = v . l with
    l = (0, sin i, cos i) in the cluster frame (positive towards the observer). So
    u . l = (lam / 2) <v> x sin i / R, R = sqrt(x^2 + y^2) the cylindrical radius about
    the rotation axis, with y = Y cos i + Z sin i. Substituting y = |X| sinh s along the
    sight line (dZ / R = ds / sin i) removes the 1/R:
        Sigma(X,Y) <v_los>(X,Y) = (lam/2) X Q0 int ds [a^2 + X^2 + Y^2 + Z(s)^2]^(-11/4),
        Z(s) = (|X| sinh s - Y cos i) / sin i,   Sigma = M a^2 / [pi (a^2 + X^2 + Y^2)^2].
    The integrand is analytic in a strip of half-width >= i about the real s-axis and
    decays as exp(-11 |s| / 2), so the trapezoid rule converges exponentially (error of
    order exp(-2 pi i / h)). lambda multiplies the map; i enters only through Z(s): at
    fixed lam sin i, the depth at which a sight line crosses a given cylindrical radius
    about the rotation axis depends on i, so the shape of the 2-D map does too. The map
    is even in Y and in cos i, so d<v_los>/di = 0 at i = 90 deg: an edge-on view carries
    no first-order inclination information.
(3) Sky-x profile. Integrating over Y rotates (Y, Z) into (y, z) with unit Jacobian, and
    y = |X| sinh s again removes the 1/R:
        int dY Sigma <v_los> = (lam sin i / 2) X Q0 beta int ds (a^2 + X^2 cosh^2 s)^(-9/4),
    beta = sqrt(pi) Gamma(9/4) / Gamma(11/4), Sigma_X = (M a^2 / 2)(a^2 + X^2)^(-3/2):
    E[v_los | X] = lam sin(i) g(X), exactly. Only the product enters this channel.
(4) Second moment. The reversal flips v_phi, so <v v^T> = sigma^2(r) I is unchanged
    (sigma^2 = psi / 6) and
        <v_los^2>(X,Y) = 3 pi G M / (64 sqrt(a^2 + X^2 + Y^2)),
        <v_los^2>(X)   = G M / (8 sqrt(a^2 + X^2)),
    with Var = <v_los^2> - <v_los>^2 in each channel.

Method
------
Per-star estimating equation with the exact conditional mean and variance (a
quasi-score, not a likelihood):
    U(theta) = sum_j (d mu_j / d theta) (v_j - mu_j) / V_j,
    J(theta) = sum_j (d mu_j / d theta)(d mu_j / d theta)^T / V_j,
with mu_j = E[v_los | X_j, Y_j] (2-D map, theta = (lam, i)) or E[v_los | X_j] (sky-x
profile, theta = A = lam sin i). Because mu and V are exact, E[U] = 0 and Var[U] = J at
the truth, so J^-1 is the covariance of the root; among estimating equations linear in
the velocities it is the most efficient. Bins are not needed. The full line-of-sight
velocity distribution (its skewness) would carry more; it is not used.
* Root: Newton's method (Jacobian of U by forward-mode AD) in a jitted lax.while_loop
  from the truth, stopped when every component of the step is below 1e-10 of its
  forecast Fisher error (a cap of 100 steps only reports a failure).
* Quasi-likelihood. V_j = c_j - mu_j^2 with c_j = <v_los^2>_j fixed, so each star's
  quasi-score term is the mu-derivative of
      q_j(mu) = (v_j / sqrt c_j) artanh(mu / sqrt c_j) + (1/2) ln(1 - mu^2 / c_j),
  and U = grad Q with Q = sum_j q_j(mu_j(theta)): the root of U is a stationary point
  of a closed-form objective, and 2 [Q(theta_hat) - Q(theta)] is the quasi-likelihood
  deviance (asymptotically chi^2, since Var U = J).

Revision after run 1 (2026-12-18, run1.log; method of the fit only, gates unchanged)
-------------------------------------------------------------------------------------
Run 1 passed every forward-model, quadrature and sky-x gate, but the 2-D Newton fit from
the truth left the basin and stopped at the trivial root sin i = 0, where the map and U
vanish identically (lam = 0, i = 360 deg; its convergence gate passed on that root and
its goodness of fit failed, chi^2_64 = 1641). Cause: along the soft direction the Fisher
information at N = 2e4 (eigenvalue 49) is comparable to the sampling fluctuation of the
observed curvature, so the observed Jacobian of U need not be negative definite one
error from the maximum. The 2-D estimate is therefore the maximum of Q: lam is profiled
by Newton at each inclination of a 1-deg grid over 25-90 deg (Q is concave in lam),
the joint maximum is refined by Newton on Q from the best grid point, and the profile
deviance in i gives the interval. The convergence gate also requires a negative-definite
Hessian of Q at the root (a maximum, not a saddle or the trivial root).
* Forecast: expected information N E_sky[dmu dmu^T / V], by quadrature over the sky
  (trapezoid in ln R, tanh-sinh in azimuth on each quadrant, so the X = 0 line, where
  the map behaves as X ln|X|, is an endpoint).
* Cells for the checks, fixed from the truth model before any draw: equal-probability
  quantiles of the Plummer sky marginal on each axis, X_k = a q / sqrt(1 - q^2),
  q = 2k/K - 1: 16 (x) by 4 (y) for the mock, 32 by 16 for the library samples.

Prediction (written before the run)
-----------------------------------
* Red-team, binned 16 x 4 map at N = 2e4: Delta chi^2 = 10.7 (0.9, 35.3 deg), 15.1
  (1.0, 31.3 deg), 2.5 (0.52, 90 deg). The per-star map is the fine-bin limit and
  carries at least as much: expected per-star Delta chi^2 to the far end (1.0, 31.3 deg)
  15-25 at N = 2e4, so N(3 sigma) = 9 N / Delta chi^2 = 7e3 to 1.2e4 stars; to edge-on
  2.5-4.
* The map is even in cos i, so the natural variable is u = cos^2 i. Fitting
  Delta chi^2 = c du^2 + d du^3 to the three binned values gives c = 48, i.e.
  sigma(u) = 0.144, sigma(i) = sigma(u) / sin 2i = 9.5 deg for the binned map; per star
  7-9.5 deg. Along the ridge |d lam / d i| = A cos i / sin^2 i = 0.35 per rad, so
  sigma(lam) = 0.045-0.06, and rho(lam, i) = -0.97 (the ridge, tilted only by the 2-D
  shape). The stiff Fisher eigenvector is close to grad(lam sin i).
* Sky-x channel: sigma_A = 0.011-0.012 (old binned fit with a Monte Carlo template:
  0.012, of which the errors-in-both term was 0.7 per cent). Same mock as the old run
  (seed 0), so A_hat within half an error of the old 0.507.
* Library check, 1e6 stars per sample, 512 cells: own map chi^2 = 512 +- 32; the other
  end of the ridge chi^2 = 512 + (1e6 / 2e4) x 15-25 = 1300-1800.

Gates (frozen before the run; exit 0 = all pass)
-----------------------------------------------
1. Forward model at the truth: a library sample of N_LIB stars (lam = 0.6, i = 60 deg,
   ``build_cluster`` + ``project_los``) against the exact map, residual sums in the
   32 x 16 cells with the exact variance: chi^2_512, p > 0.01.
2. Forward model at the far end of the ridge (lam = 1, i = asin(0.6 sin 60 deg)), same
   test, p > 0.01.
3. Sky-x degeneracy: both library samples against the same exact lam sin(i) g(X) in 16
   sky-x bins: chi^2_16, each p > 0.01.
4. The check can fail: each library sample against the other's map, p < 0.01.
5. Quadrature: halving the s-step and widening the s-range changes mu at every mock star
   by less than 1e-10 of its sqrt(V); the 2-D map integrated over sky Y equals the 1-D
   formula (and the two second moments agree) to 1e-10 relative; halving every sky
   quadrature step changes the expected information by less than 1e-8 relative.
6. Both fits converged (step below 1e-10 of the Fisher error).
7. At the truth: score test U^T J^-1 U ~ chi^2 (2 dof for the map, 1 for the profile)
   and Wald test (theta_hat - theta)^T J(theta_hat) (theta_hat - theta), each p > 0.01.
8. Goodness of fit at the root: residual sums in the 16 x 4 cells (16 sky-x bins for the
   profile) with their exact covariance diag(S) - G J^-1 G^T: chi^2_64 (chi^2_16),
   p > 0.01.

Assumptions (stated, not tested): equal-mass tracers, exact velocities, a complete
census, centre and systemic velocity known (the library re-centres each sample on its
centre of mass, an O(1/sqrt N) constraint), a pure inclination about sky x.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_rotation.py
"""

import math
import os
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

jax.config.update("jax_enable_x64", True)

from jaxstro.units import STELLAR

from progenax import PlummerProfile, build_cluster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/demo_rotation.png"

R_H = 1.0  # pc, 3-D half-mass radius
LAM_TRUE = 0.6  # reversal probability
INCL_TRUE = np.pi / 3.0  # 60 deg
A_TRUE = LAM_TRUE * np.sin(INCL_TRUE)
LAM_FAR = 1.0  # far end of the lambda sin i ridge (lambda <= 1)
INCL_FAR = float(np.arcsin(A_TRUE))
N_STARS = 20_000  # the mock (1 Msun stars)
N_LIB = 1_000_000  # each library sample (same total mass)
SEED = 0
P_MIN = 0.01
STEP_TOL = 1e-10  # Newton stop, fraction of the forecast Fisher error
MAX_STEPS = 100  # reports non-convergence; not a stopping rule
CHUNK = 2_000  # stars per vectorised block (memory only)
KMS = STELLAR.velocity_scale_km_s  # km/s per pc/Myr

G = float(STELLAR.G)  # pc^3 Msun^-1 Myr^-2
M_TOT = float(N_STARS)  # Msun
A_PL = float(PlummerProfile(r_h=R_H).a)
A2 = A_PL**2
C_V = 1024.0 / (693.0 * np.pi)  # <v> / sqrt(2 psi), isotropic Plummer
Q0 = 3.0 * M_TOT * A2 / (4.0 * np.pi) * C_V * np.sqrt(2.0 * G * M_TOT)
BETA = math.sqrt(math.pi) * math.gamma(9.0 / 4.0) / math.gamma(11.0 / 4.0)


def s_grid(s_max, h):
    s = jnp.linspace(-s_max, s_max, int(round(2 * s_max / h)) + 1)
    return jnp.sinh(s), jnp.cosh(s) ** 2, h


GRID = s_grid(40.0, 0.1)  # sight-line variable s
GRID_FINE = s_grid(48.0, 0.05)


# --------------------------------------------------------------------------- #
# Exact projected moments
# --------------------------------------------------------------------------- #
def los_sum(X, Y, incl, grid):
    """int ds [a^2 + X^2 + Y^2 + Z(s)^2]^(-11/4), Z = (|X| sinh s - Y cos i)/sin i."""
    sh, _, h = grid
    Z = (jnp.abs(X)[..., None] * sh - (Y * jnp.cos(incl))[..., None]) / jnp.sin(incl)
    q = A2 + (X * X + Y * Y)[..., None] + Z * Z
    return h * jnp.sum(jnp.sqrt(jnp.sqrt(q)) / (q * q * q), axis=-1)


def surface_density(R2):
    return M_TOT * A2 / (np.pi * (A2 + R2) ** 2)


def mean_map(X, Y, lam, incl, grid=GRID):
    """E[v_los | X, Y] (pc/Myr)."""
    return 0.5 * lam * X * Q0 * los_sum(X, Y, incl, grid) / surface_density(X * X + Y * Y)


def vlos2_map(R2):
    """E[v_los^2 | X, Y], independent of the rotation."""
    return 3.0 * np.pi * G * M_TOT / (64.0 * jnp.sqrt(A2 + R2))


def g_profile(X, grid=GRID):
    """g(X) with E[v_los | X] = lam sin(i) g(X)."""
    _, ch2, h = grid
    q = A2 + (X * X)[..., None] * ch2
    integral = h * jnp.sum(1.0 / (q * q * jnp.sqrt(jnp.sqrt(q))), axis=-1)
    sigma_x = 0.5 * M_TOT * A2 * (A2 + X * X) ** -1.5
    return 0.5 * X * Q0 * BETA * integral / sigma_x


def vlos2_profile(X):
    return G * M_TOT / (8.0 * jnp.sqrt(A2 + X * X))


def mu_and_jac(X, Y, th, grid=GRID):
    mu = mean_map(X, Y, th[0], th[1], grid)
    D = jax.jacfwd(lambda t: mean_map(X, Y, t[0], t[1], grid))(th)
    return mu, D


def _blocks(*arrays):
    return tuple(map(lambda a: a.reshape((-1, CHUNK) + a.shape[1:]), arrays))


def _pad(*arrays):
    pad = (-arrays[0].size) % CHUNK
    return tuple(map(lambda a: jnp.concatenate([a, jnp.ones(pad)]), arrays))


@jax.jit
def mean_map_many(X, Y, lam, incl):
    return jax.lax.map(lambda c: mean_map(c[0], c[1], lam, incl), _blocks(X, Y)).ravel()


@jax.jit
def mean_map_many_fine(X, Y, lam, incl):
    return jax.lax.map(lambda c: mean_map(c[0], c[1], lam, incl, GRID_FINE),
                       _blocks(X, Y)).ravel()


@jax.jit
def g_many(X):
    return jax.lax.map(g_profile, _blocks(X)[0]).ravel()


# --------------------------------------------------------------------------- #
# Estimating equation, 2-D map
# --------------------------------------------------------------------------- #
def _uj(th, X, Y, v):
    mu, D = mu_and_jac(X, Y, th)
    w = 1.0 / (vlos2_map(X * X + Y * Y) - mu**2)
    return D.T @ ((v - mu) * w), (D * w[:, None]).T @ D


@jax.jit
def score_info(th, X, Y, v):
    U, J = jax.lax.map(lambda c: _uj(th, *c), _blocks(X, Y, v))
    return U.sum(0), J.sum(0)


def quasi_loglik(mu, v, c):
    """q(mu) = int_0^mu (v - t)/(c - t^2) dt: the quasi-log-likelihood of one star."""
    rc = jnp.sqrt(c)
    return v / rc * jnp.arctanh(mu / rc) + 0.5 * jnp.log1p(-mu * mu / c)


def _q_block(th, X, Y, v, c):
    return jnp.sum(quasi_loglik(mean_map(X, Y, th[0], th[1]), v, c))


@jax.jit
def q_grad_hess(th, X, Y, v, c):
    """Q, grad Q (= the quasi-score U) and the Hessian of Q (blocked)."""

    def one(blk):
        def f(t):
            return _q_block(t, *blk)

        return f(th), jax.grad(f)(th), jax.hessian(f)(th)

    q, g, H = jax.lax.map(one, _blocks(X, Y, v, c))
    return q.sum(), g.sum(0), H.sum(0)


@jax.jit
def newton_q(X, Y, v, c, th0, sig):
    """Newton's method on Q from th0, stopped at a step below STEP_TOL of sig."""

    def cond(s):
        return (jnp.max(jnp.abs(s[1]) / sig) > STEP_TOL) & (s[2] < MAX_STEPS)

    def body(s):
        th, _, k = s
        _, g, H = q_grad_hess(th, X, Y, v, c)
        step = -jnp.linalg.solve(H, g)
        return th + step, step, k + 1

    th, step, k = jax.lax.while_loop(cond, body, (th0, jnp.full(2, jnp.inf), 0))
    q, _, H = q_grad_hess(th, X, Y, v, c)
    return th, jnp.max(jnp.abs(step) / sig), k, q, H


def _profile_lambda(m, v, c, lam0):
    """max over lam of Q(lam m): Newton in lam, stopped at a step below STEP_TOL of the
    conditional error at fixed i; ok also requires d2Q/dlam2 < 0 at the root (a maximum:
    Q is concave in lam in expectation, -sum m^2/V, not star by star)."""
    sig = 1.0 / jnp.sqrt(jnp.sum(m * m / (c - (lam0 * m) ** 2)))
    def Ql(lam):
        return jnp.sum(quasi_loglik(lam * m, v, c))

    d1, d2 = jax.grad(Ql), jax.grad(jax.grad(Ql))

    def cond(s):
        return (jnp.abs(s[1]) > STEP_TOL * sig) & (s[2] < MAX_STEPS)

    def body(s):
        lam, _, k = s
        step = -d1(lam) / d2(lam)
        return lam + step, step, k + 1

    lam, step, _ = jax.lax.while_loop(cond, body, (lam0, jnp.inf, 0))
    return lam, Ql(lam), (jnp.abs(step) <= STEP_TOL * sig) & (d2(lam) < 0.0)


@jax.jit
def profile_one(incl, X, Y, v, c, a0):
    m = mean_map_many(X, Y, 1.0, incl)
    return _profile_lambda(m, v, c, a0 / jnp.sin(incl))


@jax.jit
def profile_scan(i_grid, X, Y, v, c, a0, lam_grid):
    """Profile of Q in i, and Q on a (lam, i) grid, from one map per inclination."""

    def one(incl):
        m = mean_map_many(X, Y, 1.0, incl)
        lam, qp, ok = _profile_lambda(m, v, c, a0 / jnp.sin(incl))
        qg = jax.lax.map(lambda lam_k: jnp.sum(quasi_loglik(lam_k * m, v, c)), lam_grid)
        return lam, qp, ok, qg

    return jax.lax.map(one, i_grid)


@jax.jit
def map_moments(th, X, Y):
    """mu, d mu / d theta and V at every star (blocked)."""

    def one(c):
        mu, D = mu_and_jac(c[0], c[1], th)
        return mu, D, vlos2_map(c[0] ** 2 + c[1] ** 2) - mu**2

    mu, D, V = jax.lax.map(one, _blocks(X, Y))
    return mu.ravel(), D.reshape(-1, 2), V.ravel()


# --------------------------------------------------------------------------- #
# Estimating equation, sky-x profile (A = lam sin i)
# --------------------------------------------------------------------------- #
def _u_profile(A, g, v2, v):
    return jnp.sum(g * (v - A * g) / (v2 - (A * g) ** 2))


def _j_profile(A, g, v2):
    return jnp.sum(g * g / (v2 - (A * g) ** 2))


@jax.jit
def newton_profile(g, v2, v, A0, sig):
    def cond(s):
        return (jnp.abs(s[1]) / sig > STEP_TOL) & (s[2] < MAX_STEPS)

    def body(s):
        A, _, k = s
        step = -_u_profile(A, g, v2, v) / jax.grad(_u_profile)(A, g, v2, v)
        return A + step, step, k + 1

    A, step, k = jax.lax.while_loop(cond, body, (jnp.asarray(A0), jnp.inf, 0))
    return A, jnp.abs(step) / sig, k


# --------------------------------------------------------------------------- #
# Expectations over the sky (forecast)
# --------------------------------------------------------------------------- #
def sky_nodes(h_t, h_u, t_max=20.0, u_max=4.0):
    """Nodes and weights for E[h] = int (Sigma/M) h dX dY of an h even in X and Y:
    trapezoid in t = ln(R/a), tanh-sinh in the azimuth psi on [0, pi/2] (x 4)."""
    t = jnp.linspace(-t_max, t_max, int(round(2 * t_max / h_t)) + 1)
    R = A_PL * jnp.exp(t)
    w_t = h_t * R**2 * A2 / (np.pi * (A2 + R**2) ** 2)
    u = jnp.linspace(-u_max, u_max, int(round(2 * u_max / h_u)) + 1)
    p = 0.5 * np.pi * jnp.sinh(u)
    d_up, d_lo = 2.0 / (1.0 + jnp.exp(2.0 * p)), 2.0 / (1.0 + jnp.exp(-2.0 * p))
    w_u = 0.25 * np.pi * h_u * 0.5 * np.pi * jnp.cosh(u) / jnp.cosh(p) ** 2
    X = (R[:, None] * jnp.sin(0.25 * np.pi * d_up)[None, :]).ravel()
    Y = (R[:, None] * jnp.sin(0.25 * np.pi * d_lo)[None, :]).ravel()
    W = (4.0 * w_t[:, None] * w_u[None, :]).ravel()
    pad = (-X.size) % CHUNK  # zero-weight padding to whole blocks
    return (jnp.concatenate([X, jnp.ones(pad)]), jnp.concatenate([Y, jnp.ones(pad)]),
            jnp.concatenate([W, jnp.zeros(pad)]))


SKY = sky_nodes(0.25, 0.125)
SKY_FINE = sky_nodes(0.125, 0.0625)


def _info_block(th, X, Y, W, grid):
    mu, D = mu_and_jac(X, Y, th, grid)
    w = W / (vlos2_map(X * X + Y * Y) - mu**2)
    return (D * w[:, None]).T @ D


@jax.jit
def info_per_star(th, sky):
    X, Y, W = sky
    return jax.lax.map(lambda c: _info_block(th, *c, GRID), _blocks(X, Y, W)).sum(0)


@jax.jit
def info_per_star_fine(th, sky):
    X, Y, W = sky
    return jax.lax.map(lambda c: _info_block(th, *c, GRID_FINE), _blocks(X, Y, W)).sum(0)


@jax.jit
def separation_per_star(th0, th1, sky):
    """E[(mu(th0) - mu(th1))^2 / V(th0)]: expected Delta chi^2 per star."""
    X, Y, W = sky

    def one(c):
        x, y, w = c
        m0 = mean_map(x, y, th0[0], th0[1])
        m1 = mean_map(x, y, th1[0], th1[1])
        return jnp.sum(w * (m0 - m1) ** 2 / (vlos2_map(x * x + y * y) - m0**2))

    return jax.lax.map(one, _blocks(X, Y, W)).sum()


def profile_info_per_star(A, h_t=0.25, t_max=20.0):
    """E_X[g^2 / V_1] (trapezoid in ln X, both signs) and the weight sum."""
    t = jnp.linspace(-t_max, t_max, int(round(2 * t_max / h_t)) + 1)
    X = A_PL * jnp.exp(t)
    w = 2.0 * h_t * X * 0.5 * A2 * (A2 + X * X) ** -1.5
    g = g_profile(X)
    return jnp.sum(w * g * g / (vlos2_profile(X) - (A * g) ** 2)), jnp.sum(w)


# --------------------------------------------------------------------------- #
# Projection, cells and statistics
# --------------------------------------------------------------------------- #
def project_los(pos, vel, incl):
    """Tilt by ``incl`` about sky x, observer on +z: sky (X, Y) and v_los (+ towards
    the observer)."""
    ci, si = jnp.cos(incl), jnp.sin(incl)
    return pos[:, 0], pos[:, 1] * ci - pos[:, 2] * si, vel[:, 1] * si + vel[:, 2] * ci


def model_edges(k):
    """Interior edges of k equal-probability bins of the Plummer sky marginal."""
    q = 2.0 * jnp.arange(1, k) / k - 1.0
    return A_PL * q / jnp.sqrt(1.0 - q * q)


def cell_index(X, Y, xe, ye):
    return jnp.searchsorted(xe, X) * (ye.size + 1) + jnp.searchsorted(ye, Y)


def cell_chi2(idx, n_cells, r, V):
    """Residual sums per cell over their exact variance; chi^2 with n_cells dof."""
    a = jax.ops.segment_sum(r, idx, n_cells)
    S = jax.ops.segment_sum(V, idx, n_cells)
    return float(jnp.sum(a * a / S)), a, S


def gof_chi2(idx, n_cells, r, V, D, J):
    """Residual sums per cell at the root, with covariance diag(S) - G J^-1 G^T."""
    a = jax.ops.segment_sum(r, idx, n_cells)
    S = jax.ops.segment_sum(V, idx, n_cells)
    Gm = jax.ops.segment_sum(D, idx, n_cells)
    C = jnp.diag(S) - Gm @ jnp.linalg.solve(J, Gm.T)
    return float(a @ jnp.linalg.solve(C, a))


def draw(lam, incl, n, key, total_mass):
    ic = build_cluster(
        PlummerProfile(r_h=R_H),
        masses=jnp.full(n, total_mass / n),
        key=jax.random.PRNGKey(key),
        rotation=lam,
    )
    return project_los(ic.positions, ic.velocities, incl)


def library_checks(lib, lam, incl, other):
    """Own-map and other-map cell chi^2, sky-x profile chi^2, amplitude sensitivity."""
    X, Y, v = lib
    xe, ye = model_edges(32), model_edges(16)
    idx, K = cell_index(X, Y, xe, ye), 32 * 16
    mu = mean_map_many(X, Y, lam, incl)
    V = vlos2_map(X * X + Y * Y) - mu**2
    chi_own, _, S = cell_chi2(idx, K, v - mu, V)
    mu_o = mean_map_many(X, Y, *other)
    chi_other, _, _ = cell_chi2(idx, K, v - mu_o, vlos2_map(X * X + Y * Y) - mu_o**2)
    m_sum = jax.ops.segment_sum(mu, idx, K)
    eps3 = 3.0 / float(jnp.sqrt(jnp.sum(m_sum**2 / S)))
    g = g_many(X)
    V1 = vlos2_profile(X) - (lam * np.sin(incl) * g) ** 2
    idx1 = jnp.searchsorted(model_edges(16), X)
    chi_1d, _, S1 = cell_chi2(idx1, 16, v - lam * np.sin(incl) * g, V1)
    n1 = jax.ops.segment_sum(jnp.ones_like(X), idx1, 16)
    xm = jax.ops.segment_sum(X, idx1, 16) / n1
    vm = jax.ops.segment_sum(v, idx1, 16) / n1
    return dict(chi_own=chi_own, chi_other=chi_other, eps3=eps3, chi_1d=chi_1d,
                xm=np.asarray(xm), vm=np.asarray(vm), se=np.asarray(jnp.sqrt(S1) / n1))


def p_chi2(x, k):
    return float(stats.chi2.sf(x, k))


# --------------------------------------------------------------------------- #
def main():
    t_start = time.perf_counter()
    th_true = jnp.array([LAM_TRUE, INCL_TRUE])
    print("=" * 78)
    print("ROTATION AND PROJECTION (B8): lambda and i from the mean line-of-sight velocity")
    print("=" * 78)
    print(f"  Plummer r_h = {R_H} pc (a = {A_PL:.4f} pc), M = {M_TOT:.0f} Msun, "
          f"G = {G:.6e} pc^3/(Msun Myr^2); 1 pc/Myr = {KMS:.4f} km/s")
    print(f"  truth lam = {LAM_TRUE}, i = {np.degrees(INCL_TRUE):.1f} deg, A = lam sin i = "
          f"{A_TRUE:.4f}; far end of the ridge lam = {LAM_FAR}, "
          f"i = {np.degrees(INCL_FAR):.2f} deg")
    print(f"  central projected dispersion {float(jnp.sqrt(vlos2_map(0.0))) * KMS:.3f} km/s")

    # ---------------- quadrature checks ----------------
    norm_sky = float(jnp.sum(SKY[2]))
    _, w1 = profile_info_per_star(A_TRUE)
    x_chk = jnp.array([1e-4, 0.05, 0.3, 1.0, 3.0]) * A_PL
    ty = jnp.linspace(-25.0, 25.0, 1001)
    Yq = A_PL * jnp.sinh(ty)
    wy = (ty[1] - ty[0]) * A_PL * jnp.cosh(ty)

    def y_integrals(x):
        xx = jnp.full_like(Yq, x)
        m = mean_map(xx, Yq, LAM_TRUE, INCL_TRUE)
        sig = surface_density(xx**2 + Yq**2)
        return (jnp.sum(wy * sig * m), jnp.sum(wy * sig * vlos2_map(xx**2 + Yq**2)),
                jnp.sum(wy * sig))

    yi = jax.lax.map(y_integrals, x_chk)
    sig_x = 0.5 * M_TOT * A2 * (A2 + x_chk**2) ** -1.5
    rel_mean = jnp.max(jnp.abs(yi[0] / (sig_x * A_TRUE * g_profile(x_chk)) - 1.0))
    rel_m2 = jnp.max(jnp.abs(yi[1] / (sig_x * vlos2_profile(x_chk)) - 1.0))
    rel_sig = jnp.max(jnp.abs(yi[2] / sig_x - 1.0))
    print(f"\n  quadrature: sky weights sum to 1 {norm_sky - 1:+.1e}, sky-x weights "
          f"{float(w1) - 1:+.1e}")
    print(f"  2-D map integrated over sky Y vs the 1-D formula (X/a = 1e-4 ... 3): mean "
          f"{float(rel_mean):.1e}, second moment {float(rel_m2):.1e}, "
          f"Sigma {float(rel_sig):.1e} (relative)")
    quad_1d2d = max(float(rel_mean), float(rel_m2), float(rel_sig))

    # ---------------- library samples: the forward-model gates ----------------
    t0 = time.perf_counter()
    lib_t = draw(LAM_TRUE, INCL_TRUE, N_LIB, SEED + 1, M_TOT)
    lib_f = draw(LAM_FAR, INCL_FAR, N_LIB, SEED + 2, M_TOT)
    chk_t = library_checks(lib_t, LAM_TRUE, INCL_TRUE, (LAM_FAR, INCL_FAR))
    chk_f = library_checks(lib_f, LAM_FAR, INCL_FAR, (LAM_TRUE, INCL_TRUE))
    print(f"\n  library samples, {N_LIB} stars each ({time.perf_counter() - t0:.0f} s):")
    print("\n".join(map(
        lambda t: (f"    ({t[0]}): own map chi2_512 = {t[1]['chi_own']:.1f} "
                   f"(p = {p_chi2(t[1]['chi_own'], 512):.3f}); other end of the ridge "
                   f"chi2_512 = {t[1]['chi_other']:.0f} "
                   f"(p = {p_chi2(t[1]['chi_other'], 512):.1e}); sky-x profile chi2_16 = "
                   f"{t[1]['chi_1d']:.1f} (p = {p_chi2(t[1]['chi_1d'], 16):.3f}); a "
                   f"{100 * t[1]['eps3']:.2f} per cent amplitude error would show at "
                   "Delta chi2 = 9"),
        [("0.6, 60 deg", chk_t), (f"1.0, {np.degrees(INCL_FAR):.1f} deg", chk_f)])))
    print(f"  [{time.perf_counter() - t_start:.0f} s]", flush=True)

    # ---------------- forecast: expected information ----------------
    i1 = info_per_star(th_true, SKY)
    i1_fine = info_per_star_fine(th_true, SKY_FINE)
    quad_info = float(jnp.max(jnp.abs(i1_fine / i1 - 1.0)))
    F = N_STARS * np.asarray(i1)
    cov = np.linalg.inv(F)
    sig_f = np.sqrt(np.diag(cov))
    rho_f = cov[0, 1] / (sig_f[0] * sig_f[1])
    ev, evec = np.linalg.eigh(F)
    gradA = np.array([np.sin(INCL_TRUE), LAM_TRUE * np.cos(INCL_TRUE)])
    ang = np.degrees(np.arccos(abs(evec[:, 1] @ gradA) / np.linalg.norm(gradA)))
    print(f"\n  2-D map, expected Fisher matrix of (lam, i[rad]) at N = {N_STARS}:")
    print(f"    [[{F[0, 0]:.2f}, {F[0, 1]:.2f}], [{F[1, 0]:.2f}, {F[1, 1]:.2f}]]; "
          f"halving every quadrature step changes it by {quad_info:.1e} (relative)")
    print(f"    eigenvalues {ev[1]:.1f} and {ev[0]:.2f} (ratio {ev[1] / ev[0]:.0f}); stiff "
          f"eigenvector ({evec[0, 1]:+.4f}, {evec[1, 1]:+.4f}), {ang:.2f} deg from "
          f"grad(lam sin i); soft ({evec[0, 0]:+.4f}, {evec[1, 0]:+.4f})")
    print(f"    forecast sigma(lam) = {sig_f[0]:.4f}, sigma(i) = {np.degrees(sig_f[1]):.2f} deg, "
          f"rho = {rho_f:+.4f}; sigma(lam) at fixed i = {1 / np.sqrt(F[0, 0]):.4f}")
    iA, _ = profile_info_per_star(A_TRUE)
    sigA_f = 1.0 / np.sqrt(N_STARS * float(iA))
    print(f"  sky-x profile: forecast sigma(A) = {sigA_f:.5f} at N = {N_STARS} "
          f"(information per star in A: {float(iA):.4f})")

    # ridge scan: expected Delta chi^2 along lam = A / sin i
    i_ridge = jnp.radians(jnp.linspace(np.degrees(INCL_FAR), 90.0, 59))
    th_ridge = jnp.stack([A_TRUE / jnp.sin(i_ridge), i_ridge], axis=1)
    sep = jax.lax.map(lambda th: separation_per_star(th_true, th, SKY), th_ridge)
    named = jnp.array([[0.9, np.arcsin(A_TRUE / 0.9)], [LAM_FAR, INCL_FAR],
                       [A_TRUE, 0.5 * np.pi]])
    sep_named = jax.lax.map(lambda th: separation_per_star(th_true, th, SKY), named)
    n3 = 9.0 / np.asarray(sep_named)
    print(f"\n  expected Delta chi^2 at N = {N_STARS}, 2-D map per star, against the truth:")
    print("\n".join(map(
        lambda t: (f"    (lam, i) = ({t[0][0]:.3f}, {np.degrees(t[0][1]):5.1f} deg): "
                   f"{N_STARS * t[1]:6.2f} ({np.sqrt(N_STARS * t[1]):.2f} sigma); 3 sigma "
                   f"(Delta chi^2 = 9) at N = {t[2]:.0f}"),
        zip(np.asarray(named), np.asarray(sep_named), n3))))
    print(f"  [{time.perf_counter() - t_start:.0f} s]", flush=True)

    # ---------------- the mock ----------------
    X, Y, v = draw(LAM_TRUE, INCL_TRUE, N_STARS, SEED, M_TOT)
    mu_c = mean_map_many(X, Y, LAM_TRUE, INCL_TRUE)
    mu_fine = mean_map_many_fine(X, Y, LAM_TRUE, INCL_TRUE)
    V_t = vlos2_map(X * X + Y * Y) - mu_c**2
    quad_star = float(jnp.max(jnp.abs(mu_fine - mu_c) / jnp.sqrt(V_t)))
    print(f"\n  mock: {N_STARS} stars (seed {SEED}); halving the s-step and widening its range "
          f"changes mu by at most {quad_star:.1e} of sqrt(V)")

    # sky-x profile channel
    g = g_many(X)
    v2 = vlos2_profile(X)
    A_hat, conv_A, k_A = newton_profile(g, v2, v, A_TRUE, sigA_f)
    A_hat = float(A_hat)
    JA_hat = float(_j_profile(A_hat, g, v2))
    sig_A = 1.0 / np.sqrt(JA_hat)
    U0 = float(_u_profile(A_TRUE, g, v2, v))
    J0 = float(_j_profile(A_TRUE, g, v2))
    score_A = U0**2 / J0
    wald_A = (A_hat - A_TRUE) ** 2 * JA_hat
    V1_hat = v2 - (A_hat * g) ** 2
    idx1 = jnp.searchsorted(model_edges(16), X)
    gof_A = gof_chi2(idx1, 16, v - A_hat * g, V1_hat, g[:, None], jnp.array([[JA_hat]]))
    z95 = float(stats.norm.ppf(0.95))
    i_point = np.degrees(np.arcsin(A_hat))
    i_95 = np.degrees(np.arcsin(A_hat - z95 * sig_A))
    print(f"  sky-x profile: A = {A_hat:.4f} +- {sig_A:.4f} (truth {A_TRUE:.4f}, pull "
          f"{(A_hat - A_TRUE) / sig_A:+.2f}); {int(k_A)} Newton steps")
    print(f"    score chi2_1 = {score_A:.2f} (p = {p_chi2(score_A, 1):.3f}), Wald chi2_1 = "
          f"{wald_A:.2f} (p = {p_chi2(wald_A, 1):.3f}); goodness of fit chi2_16 = {gof_A:.1f} "
          f"(p = {p_chi2(gof_A, 16):.3f})")
    print(f"    lam <= 1 -> sin i >= A: i > {i_point:.1f} deg at the point estimate; one-sided "
          f"95 per cent limit sin i >= A - {z95:.3f} sigma -> i > {i_95:.1f} deg")

    print(f"  [{time.perf_counter() - t_start:.0f} s]", flush=True)

    # 2-D map channel: why Newton from the truth is not safe at this N
    c_t = vlos2_map(X * X + Y * Y)
    U_t, J_t = score_info(th_true, X, Y, v)
    Q_true, _, Hq_t = q_grad_hess(th_true, X, Y, v, c_t)
    soft = evec[:, 0]
    curv_J = float(soft @ np.asarray(J_t) @ soft)
    curv_H = float(-soft @ np.asarray(Hq_t) @ soft)
    print(f"  2-D map, curvature of Q along the soft Fisher direction at the truth: "
          f"Fisher {curv_J:.1f}, observed {curv_H:.1f} (the difference is sampling noise of "
          "the same order as the information)")

    # profile of Q in i (lam by Newton at each i), joint maximum by Newton on Q
    i_grid = jnp.radians(jnp.linspace(25.0, 90.0, 66))
    lam_grid = jnp.linspace(0.3, 1.2, 181)
    lam_p, Q_p, ok_p, Q_grid = profile_scan(i_grid, X, Y, v, c_t, A_hat, lam_grid)
    k_best = int(jnp.argmax(Q_p))
    th0 = jnp.array([lam_p[k_best], i_grid[k_best]])
    th_hat, conv_th, k_th, Q_hat, Hq_h = newton_q(X, Y, v, c_t, th0, jnp.asarray(sig_f))
    Q_hat = float(Q_hat)
    max_eig_H = float(jnp.max(jnp.linalg.eigvalsh(Hq_h)))
    D_p = 2.0 * (Q_hat - np.asarray(Q_p))
    D_true = 2.0 * (Q_hat - float(Q_true))
    print(f"  profile of Q over i = 25-90 deg (1 deg): every lam fit converged "
          f"{bool(jnp.all(ok_p))}; grid maximum at i = {np.degrees(float(i_grid[k_best])):.0f} "
          f"deg; joint Newton from there: {int(k_th)} steps, largest Hessian eigenvalue "
          f"{max_eig_H:.2f} (< 0: a maximum); smallest profile deviance on the grid "
          f"{float(D_p.min()):.3f}")

    def crossing(level, side):
        """Profile-deviance crossing of ``level`` below (side -1) or above (+1) the
        maximum, by Brent's method between grid nodes; None if it lies beyond 90 deg."""
        above = np.nonzero(D_p > level)[0]
        k = above[above < k_best][-1:] if side < 0 else above[above > k_best][:1]
        if k.size == 0:
            return None
        a, b = (k[0], k[0] + 1) if side < 0 else (k[0] - 1, k[0])

        def f(incl):
            return 2.0 * (Q_hat - float(profile_one(incl, X, Y, v, c_t, A_hat)[1])) - level

        return float(np.degrees(optimize.brentq(f, float(i_grid[a]), float(i_grid[b]),
                                                xtol=STEP_TOL * float(sig_f[1]))))

    levels = (1.0, float(stats.chi2.ppf(0.95, 1)))
    ints = list(map(lambda lv: (crossing(lv, -1), crossing(lv, +1)), levels))
    lam_at = list(map(lambda e: None if e is None else float(profile_one(
        jnp.radians(e), X, Y, v, c_t, A_hat)[0]), [ints[0][0], ints[0][1]]))
    print("  profile-deviance intervals for i: "
          + "; ".join(map(lambda t: (f"{t[0]:.0f} per cent ["
                                     + ("<25" if t[1][0] is None else f"{t[1][0]:.2f}") + ", "
                                     + ("90 (edge-on)" if t[1][1] is None else f"{t[1][1]:.2f}")
                                     + "] deg"), zip((68, 95), ints)))
          + f"; lam on the profile at the 68 per cent ends: {lam_at}")
    i_named = jnp.array([float(named[0, 1]), float(named[1, 1]), 0.5 * np.pi])
    D_named = list(map(lambda incl: 2.0 * (Q_hat - float(profile_one(
        incl, X, Y, v, c_t, A_hat)[1])), i_named))
    print("  profile deviance in i at "
          + ", ".join(map(lambda t: f"{np.degrees(float(t[0])):.1f} deg: {t[1]:.2f}",
                          zip(i_named, D_named))))
    print(f"  quasi-likelihood deviance at the truth 2[Q(hat) - Q(truth)] = {D_true:.2f} "
          f"(chi2_2: p = {p_chi2(D_true, 2):.3f})")

    _, J_h = score_info(th_hat, X, Y, v)
    cov_h = np.linalg.inv(np.asarray(J_h))
    sig_h = np.sqrt(np.diag(cov_h))
    rho_h = cov_h[0, 1] / (sig_h[0] * sig_h[1])
    score_th = float(U_t @ jnp.linalg.solve(J_t, U_t))
    d_th = th_hat - th_true
    wald_th = float(d_th @ J_h @ d_th)
    mu_h, D_h, V_h = map_moments(th_hat, X, Y)
    idx2, K2 = cell_index(X, Y, model_edges(16), model_edges(4)), 64
    gof_th = gof_chi2(idx2, K2, v - mu_h, V_h, D_h, J_h)
    lam_h, inc_h = float(th_hat[0]), float(th_hat[1])
    A2d = lam_h * np.sin(inc_h)
    gA = np.array([np.sin(inc_h), lam_h * np.cos(inc_h)])
    sigA2d = float(np.sqrt(gA @ cov_h @ gA))
    cov_obs = np.linalg.inv(-np.asarray(Hq_h))
    print(f"  2-D map: lam = {lam_h:.4f} +- {sig_h[0]:.4f}, i = {np.degrees(inc_h):.2f} +- "
          f"{np.degrees(sig_h[1]):.2f} deg, rho = {rho_h:+.3f} (Fisher at the estimate); "
          f"observed-curvature errors {np.sqrt(cov_obs[0, 0]):.4f}, "
          f"{np.degrees(np.sqrt(cov_obs[1, 1])):.2f} deg")
    print(f"    pulls lam {(lam_h - LAM_TRUE) / sig_h[0]:+.2f}, i "
          f"{(inc_h - INCL_TRUE) / sig_h[1]:+.2f}; lam sin i = {A2d:.4f} +- {sigA2d:.4f}")
    print(f"    realised J at the truth / expected (lam-lam, lam-i, i-i): "
          f"{np.asarray(J_t).ravel()[[0, 1, 3]] / F.ravel()[[0, 1, 3]]}")
    print(f"    score chi2_2 = {score_th:.2f} (p = {p_chi2(score_th, 2):.3f}), Wald chi2_2 = "
          f"{wald_th:.2f} (p = {p_chi2(wald_th, 2):.3f}); goodness of fit chi2_64 = "
          f"{gof_th:.1f} (p = {p_chi2(gof_th, 64):.3f})")

    # realised separations at the mock's positions: per star and binned 16 x 4
    mu_n = jax.lax.map(lambda th: mean_map_many(X, Y, th[0], th[1]), named)
    per_star = jnp.sum((mu_c[None] - mu_n) ** 2 / V_t[None], axis=1)
    S2 = jax.ops.segment_sum(V_t, idx2, K2)
    binned = jnp.sum(jax.vmap(lambda m: jax.ops.segment_sum(mu_c - m, idx2, K2))(mu_n) ** 2
                     / S2[None], axis=1)
    print("  realised Delta chi^2 at the mock's positions (per star | 16 x 4 cells):")
    print("\n".join(map(
        lambda t: (f"    ({t[0][0]:.3f}, {np.degrees(t[0][1]):5.1f} deg): {t[1]:6.2f} | "
                   f"{t[2]:6.2f}; binned 3 sigma at N = {9 * N_STARS / t[2]:.0f}"),
        zip(np.asarray(named), np.asarray(per_star), np.asarray(binned)))))
    print(f"  [{time.perf_counter() - t_start:.0f} s]", flush=True)

    # ---------------- gates ----------------
    checks = [
        ("forward model, truth (chi2_512)", f"p = {p_chi2(chk_t['chi_own'], 512):.3f}",
         p_chi2(chk_t["chi_own"], 512) > P_MIN),
        ("forward model, far end (chi2_512)", f"p = {p_chi2(chk_f['chi_own'], 512):.3f}",
         p_chi2(chk_f["chi_own"], 512) > P_MIN),
        ("sky-x profile, truth sample (chi2_16)", f"p = {p_chi2(chk_t['chi_1d'], 16):.3f}",
         p_chi2(chk_t["chi_1d"], 16) > P_MIN),
        ("sky-x profile, far-end sample (chi2_16)", f"p = {p_chi2(chk_f['chi_1d'], 16):.3f}",
         p_chi2(chk_f["chi_1d"], 16) > P_MIN),
        ("check rejects the other map (truth)", f"p = {p_chi2(chk_t['chi_other'], 512):.1e}",
         p_chi2(chk_t["chi_other"], 512) < P_MIN),
        ("check rejects the other map (far end)", f"p = {p_chi2(chk_f['chi_other'], 512):.1e}",
         p_chi2(chk_f["chi_other"], 512) < P_MIN),
        ("quadrature: mu per star (of sqrt V)", f"{quad_star:.1e}", quad_star < 1e-10),
        ("quadrature: 2-D map over Y = 1-D", f"{quad_1d2d:.1e}", quad_1d2d < 1e-10),
        ("quadrature: expected information", f"{quad_info:.1e}", quad_info < 1e-8),
        ("sky-x fit converged", f"{float(conv_A):.0e}", float(conv_A) <= STEP_TOL),
        ("2-D map fit converged, a maximum of Q", f"{float(conv_th):.0e}",
         (float(conv_th) <= STEP_TOL) & (max_eig_H < 0.0) & bool(jnp.all(ok_p))),
        ("score at truth, sky-x (chi2_1)", f"p = {p_chi2(score_A, 1):.3f}",
         p_chi2(score_A, 1) > P_MIN),
        ("Wald at truth, sky-x (chi2_1)", f"p = {p_chi2(wald_A, 1):.3f}",
         p_chi2(wald_A, 1) > P_MIN),
        ("score at truth, 2-D map (chi2_2)", f"p = {p_chi2(score_th, 2):.3f}",
         p_chi2(score_th, 2) > P_MIN),
        ("Wald at truth, 2-D map (chi2_2)", f"p = {p_chi2(wald_th, 2):.3f}",
         p_chi2(wald_th, 2) > P_MIN),
        ("goodness of fit, sky-x (chi2_16)", f"p = {p_chi2(gof_A, 16):.3f}",
         p_chi2(gof_A, 16) > P_MIN),
        ("goodness of fit, 2-D map (chi2_64)", f"p = {p_chi2(gof_th, 64):.3f}",
         p_chi2(gof_th, 64) > P_MIN),
    ]
    print("-" * 78)
    all_ok = all(map(lambda c: c[2], checks))
    print("\n".join(map(lambda c: f"  [{'PASS' if c[2] else 'FAIL'}] {c[0]:<44s} {c[1]:>12s}",
                        checks)))
    print("-" * 78)

    make_figure(dict(X=X, v=v, g=g, v2=v2, A_hat=A_hat, sig_A=sig_A, i_95=i_95,
                     th_hat=np.asarray(th_hat), cov_h=cov_h, chk_t=chk_t, chk_f=chk_f,
                     i_ridge=np.asarray(i_ridge), sep=np.asarray(sep),
                     named=np.asarray(named), binned=np.asarray(binned),
                     i_grid=np.asarray(i_grid), lam_grid=np.asarray(lam_grid),
                     D_grid=2.0 * (Q_hat - np.asarray(Q_grid)), D_p=D_p))
    print(f"  wall {time.perf_counter() - t_start:.0f} s")
    print("  B8 DEMO: ALL PASS" if all_ok else "  B8 DEMO: FAILED")
    return 0 if all_ok else 1


def make_figure(d):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.4))

    # (a) exact maps at the truth (colour, solid contours) and the far end (dashed)
    ax = axes[0, 0]
    lim = 2.4
    xs = jnp.linspace(-lim, lim, 121)
    XX, YY = jnp.meshgrid(xs, xs)
    n_pix = XX.size
    fx, fy = _pad(XX.ravel(), YY.ravel())
    m_t = np.asarray(mean_map_many(fx, fy, LAM_TRUE, INCL_TRUE))[:n_pix].reshape(XX.shape)
    m_f = np.asarray(mean_map_many(fx, fy, LAM_FAR, INCL_FAR))[:n_pix].reshape(XX.shape)
    m_t, m_f = m_t * KMS, m_f * KMS
    vmax = float(np.max(np.abs(m_t)))
    im = ax.imshow(m_t, origin="lower", extent=(-lim, lim, -lim, lim), cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    levels = np.array([-1.2, -0.8, -0.4, 0.4, 0.8, 1.2])
    ax.contour(np.asarray(XX), np.asarray(YY), m_t, levels=levels, colors="k",
               linewidths=0.8, linestyles="-")
    ax.contour(np.asarray(XX), np.asarray(YY), m_f, levels=levels, colors="k",
               linewidths=0.8, linestyles="--")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$\langle v_{\rm los}\rangle$ [km s$^{-1}$]")
    ax.set_xlabel(r"sky $X$ [pc]")
    ax.set_ylabel(r"sky $Y$ [pc]")
    ax.set_aspect("equal")
    panel_label(ax, "(a)")

    # (b) the sky-x profile: mock and both library samples on one exact curve
    ax = axes[0, 1]
    X, v = np.asarray(d["X"]), np.asarray(d["v"])
    idx = np.searchsorted(np.asarray(model_edges(16)), X)
    n = np.bincount(idx, minlength=16)
    xm = np.bincount(idx, weights=X, minlength=16) / n
    vm = np.bincount(idx, weights=v, minlength=16) / n
    V1 = np.asarray(d["v2"] - (d["A_hat"] * d["g"]) ** 2)
    se = np.sqrt(np.bincount(idx, weights=V1, minlength=16)) / n
    xc = jnp.linspace(-3.2, 3.2, 401)
    ax.plot(np.asarray(xc), d["A_hat"] * np.asarray(g_profile(xc)) * KMS, "-",
            color=OI["vermilion"], lw=1.4,
            label=rf"$\hat A\,g(X)$, $\hat A = {d['A_hat']:.3f}$")
    ax.errorbar(xm, vm * KMS, yerr=se * KMS, fmt="o", ms=3.5, color="k",
                label=r"mock, $N = 2\times10^4$", zorder=4)
    ax.plot(d["chk_t"]["xm"], d["chk_t"]["vm"] * KMS, "s", ms=3.2, mfc="none",
            color=OI["blue"], label=r"library, $(0.6,\,60^\circ)$")
    ax.plot(d["chk_f"]["xm"], d["chk_f"]["vm"] * KMS, "^", ms=3.2, mfc="none",
            color=OI["green"], label=rf"library, $(1,\,{np.degrees(INCL_FAR):.1f}^\circ)$")
    ax.set_xlim(-3.2, 3.2)
    ax.set_xlabel(r"sky $X$ [pc]")
    ax.set_ylabel(r"$\langle v_{\rm los}\rangle(X)$ [km s$^{-1}$]")
    ax.legend(fontsize=6.5, loc="lower right")
    panel_label(ax, "(b)")

    # (c) the (lambda, i) plane
    ax = axes[1, 0]
    ii = np.linspace(20.0, 90.0, 400)
    s_ii = np.sin(np.radians(ii))
    ax.fill_between(ii, (d["A_hat"] - d["sig_A"]) / s_ii, (d["A_hat"] + d["sig_A"]) / s_ii,
                    color=OI["purple"], alpha=0.35, lw=0,
                    label=r"sky-$X$ profile, $\lambda\sin i = \hat A\pm1\sigma$")
    ax.axhline(1.0, color="0.4", ls=":", lw=1.0)
    ax.axvline(d["i_95"], color="0.4", ls="--", lw=1.0)
    ax.text(d["i_95"] + 0.8, 0.08, rf"$i>{d['i_95']:.1f}^\circ$ (95%)", fontsize=7,
            color="0.3")
    # exact quasi-likelihood regions (joint 68 and 95 per cent) and the Fisher ellipse
    II, LL = np.meshgrid(np.degrees(d["i_grid"]), d["lam_grid"], indexing="ij")
    ax.contour(II, LL, d["D_grid"], levels=[2.30, 6.18], colors=[OI["blue"]] * 2,
               linewidths=[1.5, 1.0], linestyles=["-", "--"])
    ax.plot([], [], "-", color=OI["blue"], lw=1.5, label=r"2-D map, 68%, 95% (exact)")
    to_deg = 180.0 / np.pi
    cov_deg = d["cov_h"] * np.array([[1.0, to_deg], [to_deg, to_deg**2]])
    w, U = np.linalg.eigh(cov_deg[::-1, ::-1])  # axes (i [deg], lambda)
    angle = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
    centre = (np.degrees(d["th_hat"][1]), d["th_hat"][0])
    ax.add_patch(Ellipse(centre, 2 * np.sqrt(2.30 * w[1]), 2 * np.sqrt(2.30 * w[0]),
                         angle=angle, fill=False, color="0.25", lw=0.9, ls=":",
                         label=r"68%, Fisher ellipse"))
    ax.plot([centre[0]], [centre[1]], "o", ms=3.5, color=OI["blue"], zorder=5)
    ax.plot([np.degrees(INCL_TRUE)], [LAM_TRUE], "*", ms=11, color="k", label="truth",
            zorder=5)
    ax.plot([np.degrees(INCL_FAR)], [LAM_FAR], "D", ms=4.5, color=OI["vermilion"],
            label="far end of the ridge", zorder=5)
    ax.set_xlim(20, 90)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel(r"inclination $i$ [deg]")
    ax.set_ylabel(r"reversal probability $\lambda$")
    ax.legend(fontsize=6.3, loc="upper right")
    panel_label(ax, "(c)", loc="lower left")

    # (d) the inclination: forecast along the ridge and the measured profile
    ax = axes[1, 1]
    ax.plot(np.degrees(d["i_ridge"]), N_STARS * d["sep"], "-", color=OI["blue"],
            label=r"expected $\Delta\chi^2$ to the truth, along $\lambda=A/\sin i$")
    ax.plot(np.degrees(d["named"][:, 1]), d["binned"], "s", ms=4, mfc="none",
            color=OI["vermilion"], label=r"same, $16\times4$ cells")
    ax.plot(np.degrees(d["i_grid"]), d["D_p"], "-", color="k", lw=1.2,
            label=r"mock: profile deviance $2[\hat Q - \max_\lambda Q]$")
    ax.axhline(1.0, color="0.5", ls=":", lw=0.9)
    ax.axhline(9.0, color="0.4", ls="--", lw=1.0)
    ax.text(26, 9.5, r"$3\sigma$", fontsize=8, color="0.3")
    ax.set_xlabel(r"inclination $i$ [deg]")
    ax.set_ylabel(r"$\Delta\chi^2$ at $N = 2\times10^4$")
    ax.set_xlim(25, 90)
    ax.set_ylim(0, 30)
    ax.legend(fontsize=6.3, loc="upper right")
    panel_label(ax, "(d)", loc="lower left")

    fig.tight_layout()
    save_fig(fig, OUTPUT_DIR, "demo_rotation")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_rotation.png", DOCS_FIGURE)


if __name__ == "__main__":
    sys.exit(main())
