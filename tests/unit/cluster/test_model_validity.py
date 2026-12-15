"""Public model boundaries reject failed numerical states under tracing."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.imf import Maschberger
from progenax.profiles import EFFProfile, PlummerProfile
from progenax.profiles.limepy_multimass import _bin_imf, find_alpha_for_masses


def _imf_model(alpha, *, n_iter, adjoint=None, fit_tol=1e-10):
    return MultiComponentCluster.from_imf(
        Maschberger(alpha=alpha, m_min=0.1, m_max=20.0),
        n_comp=2,
        W0=5.0,
        g=1.0,
        delta=0.4,
        m_range=(0.1, 20.0),
        n_iter=n_iter,
        fit_tol=fit_tol,
        adjoint=adjoint,
    )


@pytest.mark.parametrize("mode", ["eager", "jit", "forward", "reverse"])
def test_failed_imf_fit_cannot_return_model_fields(mode):
    """An exhausted fit must fail even when the caller reads an unrelated field."""
    adjoint = diffrax.ForwardMode() if mode == "forward" else None

    def construct(alpha):
        return _imf_model(alpha, n_iter=0, adjoint=adjoint).r_c

    transform = {
        "eager": lambda f: f,
        "jit": jax.jit,
        "forward": jax.jacfwd,
        "reverse": jax.jacrev,
    }[mode]
    with pytest.raises((ValueError, RuntimeError), match="fit did not converge"):
        jax.block_until_ready(transform(construct)(jnp.array(2.3)))


def test_failed_fit_diagnostics_remain_available():
    """The low-level solver retains the failed fractions and measured residual."""
    masses, budgets = _bin_imf(
        Maschberger(alpha=2.3, m_min=0.1, m_max=20.0), 2, (0.1, 20.0)
    )
    alpha, residual = find_alpha_for_masses(masses, budgets, 5.0, 1.0, 0.4, n_iter=0)
    assert bool(jnp.all(jnp.isfinite(alpha)))
    assert float(residual) > 1e-6


def _imf_r_c(tol):
    return _imf_model(jnp.array(2.3), n_iter=0, fit_tol=tol).r_c


# One compiled program serves every traced tolerance case: the checks are runtime
# checks on the traced value, so recompiling per case (about 100 s each) tests nothing
# more.
_imf_r_c_jit = jax.jit(_imf_r_c)


@pytest.mark.parametrize("fit_tol", [jnp.nan, jnp.inf, -1.0])
@pytest.mark.parametrize("mode", ["eager", "jit"])
def test_invalid_fit_tolerance_rejected(fit_tol, mode):
    construct = _imf_r_c_jit if mode == "jit" else _imf_r_c
    with pytest.raises((ValueError, RuntimeError), match="fit_tol must"):
        jax.block_until_ready(construct(jnp.array(fit_tol)))


@pytest.mark.parametrize("mode", ["eager", "jit"])
def test_zero_fit_tolerance_requires_exact_convergence(mode):
    construct = _imf_r_c_jit if mode == "jit" else _imf_r_c
    with pytest.raises((ValueError, RuntimeError), match="fit did not converge"):
        jax.block_until_ready(construct(jnp.array(0.0)))


@pytest.mark.parametrize("mode", ["eager", "jit", "forward", "reverse"])
def test_converged_imf_model_preserves_low_level_fractions(mode):
    adjoint = diffrax.ForwardMode() if mode == "forward" else None

    def raw_fractions(alpha):
        masses, budgets = _bin_imf(
            Maschberger(alpha=alpha, m_min=0.1, m_max=20.0), 2, (0.1, 20.0)
        )
        fractions, _ = find_alpha_for_masses(
            masses,
            budgets,
            5.0,
            1.0,
            0.4,
            n_iter=60,
            adjoint=adjoint,
        )
        return fractions

    def model_fractions(alpha):
        return _imf_model(alpha, n_iter=60, adjoint=adjoint).alpha_j

    transform = {
        "eager": lambda f: f,
        "jit": jax.jit,
        "forward": jax.jacfwd,
        "reverse": jax.jacrev,
    }[mode]
    actual = transform(model_fractions)(jnp.array(2.3))
    expected = transform(raw_fractions)(jnp.array(2.3))
    # The model normalizes the fractions to alpha_j / sum_k alpha_k (Gieles & Zocchi
    # 2015 Eq. 28): the identity for fractions already summing to 1, but one
    # division and a two-term sum, so equal only to a few ulp (measured 1 ulp in
    # reverse mode).
    eps = np.finfo(np.float64).eps
    np.testing.assert_allclose(actual, expected, rtol=4.0 * eps, atol=0.0)


def _density_model(*, fractions=None, ra=None, halo_radius=2.0):
    return MultiComponentCluster.from_density_profiles(
        [PlummerProfile(r_h=halo_radius), EFFProfile(a=0.8, gamma=5.0, r_t=9.0)],
        jnp.array([0.6, 0.4]) if fractions is None else fractions,
        jnp.array([0.5, 1.0]),
        r_a_j=ra,
    )


def _density_r_t(fractions, ra0, halo_radius):
    return _density_model(
        fractions=fractions, ra=jnp.stack([ra0, jnp.inf]), halo_radius=halo_radius
    ).r_t


# One compiled program serves every traced rejection below (each check is a runtime
# check on traced inputs); a fresh jit per case recompiled the Engine B build, about
# 100 s each. Component 1 is isotropic (r_a = inf) throughout.
_density_r_t_jit = jax.jit(_density_r_t)
_GOOD_F, _GOOD_RA, _GOOD_RH = jnp.array([0.6, 0.4]), jnp.array(jnp.inf), jnp.array(2.0)


@pytest.mark.parametrize("mode", ["jit", "forward", "reverse"])
def test_unrealizable_density_model_cannot_return_unrelated_field(mode):
    if mode == "jit":
        construct = lambda ra: _density_r_t_jit(_GOOD_F, ra, _GOOD_RH)  # noqa: E731
    else:
        transform = jax.jacfwd if mode == "forward" else jax.jacrev
        construct = transform(lambda ra: _density_r_t(_GOOD_F, ra, _GOOD_RH))
    with pytest.raises((ValueError, RuntimeError), match="component 0"):
        jax.block_until_ready(construct(jnp.array(0.05)))


@pytest.mark.parametrize(
    "fractions, message",
    [
        ([0.0, 1.0], "strictly positive"),
        ([-0.1, 1.1], "strictly positive"),
        ([jnp.nan, 0.4], "strictly positive"),
        ([jnp.inf, 0.4], "strictly positive"),
        ([0.6, 0.6], "sum to 1"),
    ],
)
def test_invalid_density_amplitudes_rejected_under_jit(fractions, message):
    with pytest.raises((ValueError, RuntimeError), match=message):
        jax.block_until_ready(
            _density_r_t_jit(jnp.array(fractions), _GOOD_RA, _GOOD_RH)
        )


def test_zero_density_anisotropy_radius_rejected_under_jit():
    with pytest.raises((ValueError, RuntimeError), match="r_a_j.*> 0"):
        jax.block_until_ready(_density_r_t_jit(_GOOD_F, jnp.array(0.0), _GOOD_RH))


def test_nonfinite_density_df_rejected_under_jit():
    with pytest.raises((ValueError, RuntimeError), match="component 0"):
        jax.block_until_ready(_density_r_t_jit(_GOOD_F, _GOOD_RA, jnp.array(jnp.nan)))


def test_shared_density_program_accepts_a_valid_model():
    """The shared program is not rejecting everything: a valid model returns r_t."""
    r_t = float(_density_r_t_jit(_GOOD_F, _GOOD_RA, _GOOD_RH))
    assert np.isfinite(r_t) and r_t > 0.0


@pytest.mark.parametrize("mode", ["eager", "jit", "forward", "reverse"])
def test_realizable_density_model_preserves_raw_df(mode):
    from progenax.cluster.eddington_engine import build_engine_b_state

    def raw_df(ra):
        state = build_engine_b_state(
            [PlummerProfile(r_h=2.0), EFFProfile(a=0.8, gamma=5.0, r_t=9.0)],
            jnp.array([0.6, 0.4]),
            jnp.stack([ra, jnp.inf]),
            None,
            0.995,
        )
        return state.df.coeffs[0]

    def model_df(ra):
        return _density_model(ra=jnp.stack([ra, jnp.inf])).engine_b.df.coeffs[0]

    transform = {
        "eager": lambda f: f,
        "jit": jax.jit,
        "forward": jax.jacfwd,
        "reverse": jax.jacrev,
    }[mode]
    actual = transform(model_df)(jnp.array(5.0))
    expected = transform(raw_df)(jnp.array(5.0))
    # The same DF up to XLA fusion order under jit (a few ulp of the series
    # coefficients), far below its certified error DF_RTOL = 1e-9. The highest
    # coefficients are themselves at rounding level, so the comparison is
    # absolute against the DF's scale.
    scale = float(jnp.max(jnp.abs(expected)))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12 * scale)
