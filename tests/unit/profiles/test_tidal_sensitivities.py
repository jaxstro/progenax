"""Error-controlled forward sensitivities of the tidal Poisson solve.

The solve's first derivatives come from the sensitivity equations integrated with
the state under one step control (CVODES-style), not from differentiating the
solver's steps. Checked here: agreement with a fourth-order central difference,
forward = reverse, no step-to-step noise along a parameter scan, second derivatives
with adjoint=diffrax.ForwardMode() (and a clear error without it).
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.profiles.king import solve_king_profile
from progenax.profiles.michie import solve_michie_profile


def _observables(sol):
    return jnp.stack(
        [
            sol.xi_t,
            sol.mu,
            sol.potential(jnp.asarray(1.0)),
            sol.enclosed_mass(jnp.asarray(3.0)),
        ]
    )


def _king(W0):
    return _observables(solve_king_profile(W0))


def _michie(theta, adjoint=None):
    return _observables(solve_michie_profile(theta[0], theta[1], adjoint=adjoint))


def _central_difference(f, x, h):
    return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h)


def test_king_sensitivities_match_difference_and_modes():
    W0 = 5.0
    f = jax.jit(_king)
    forward = jax.jit(jax.jacfwd(_king))(W0)
    reverse = jax.jit(jax.jacrev(_king))(W0)
    fd = _central_difference(f, W0, 1e-3)
    # the difference's own error: O(h^4) truncation, rounding 1e-11 / 1e-3
    np.testing.assert_allclose(forward, fd, rtol=2e-8)
    np.testing.assert_allclose(reverse, forward, rtol=1e-13)


def test_king_sensitivities_are_smooth_along_a_parameter_scan():
    """Tangents over +-1e-8 relative in W0 lie on a line to rounding (differentiating
    the solver's steps scattered them by 1.5e-8, B2 2026-12-18)."""
    W0 = 5.0
    g = jax.jit(jax.jacfwd(_king))
    ts = np.linspace(-1e-8, 1e-8, 21) * W0
    T = np.array([g(W0 + t) for t in ts])
    A = np.vstack([np.ones_like(ts), ts]).T
    residual = T - A @ np.linalg.lstsq(A, T, rcond=None)[0]
    assert np.max(np.abs(residual) / np.abs(T).max(axis=0)) < 1e-12


def test_michie_second_derivatives_with_forward_mode():
    theta = jnp.array([7.0, 6.0])

    def fm(t):
        return _michie(t, diffrax.ForwardMode())

    H = np.asarray(jax.jit(jax.jacfwd(jax.jacfwd(fm)))(theta))
    assert np.max(np.abs(H - np.swapaxes(H, 1, 2))) < 1e-14 * np.max(np.abs(H))
    g = jax.jit(jax.jacfwd(fm))
    eye = np.eye(2)
    H_fd = np.stack(
        [
            _central_difference(lambda u: g(theta + u * eye[i]), 0.0, 1e-3)
            for i in range(2)
        ],
        axis=-1,
    )
    assert np.max(np.abs(H - H_fd)) < 1e-8 * np.max(np.abs(H))


def test_second_derivative_without_forward_mode_raises():
    with pytest.raises(ValueError, match="Second derivatives"):
        jax.jacfwd(jax.jacfwd(_michie))(jnp.array([7.0, 6.0]))
