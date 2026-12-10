# tests/unit/profiles/test_density_poisson.py
"""Prescribed-density shared potential + derived domain (Engine B, design c)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax import EFFProfile, KingProfile, PlummerProfile


class TestComponentExtent:
    def test_plummer_is_infinite(self):
        from progenax.profiles.density_poisson import component_extent

        assert component_extent(PlummerProfile(r_h=1.0)) is None

    def test_eff_and_king_finite(self):
        from progenax.profiles.density_poisson import component_extent

        assert float(component_extent(EFFProfile(a=1.0, gamma=4.0, r_t=8.0))) == 8.0
        k = KingProfile.from_W0_rc(W0=5.0, r_c=1.0)
        assert float(component_extent(k)) == pytest.approx(float(k.r_t))


class TestDeriveRt:
    def test_max_of_finite_extents(self):
        from progenax.profiles.density_poisson import derive_r_t

        rt, prov = derive_r_t(
            [PlummerProfile(2.0), EFFProfile(a=0.3, gamma=5.0, r_t=8.0)],
            jnp.array([0.7, 0.3]),
        )
        assert float(rt) == 8.0 and "EFF" in prov

    def test_all_infinite_uses_f_enc_mass_radius(self):
        """Pure-Plummer mix: r_t = radius enclosing f_enc of the SUMMED mass.
        Single Plummer analytic check: M(<r)/M = x^3/(1+x^2)^{3/2} = f_enc."""
        from progenax.profiles.density_poisson import derive_r_t

        p = PlummerProfile(r_h=1.0)
        rt, prov = derive_r_t([p], jnp.array([1.0]), f_enc=0.995)
        c = 0.995 ** (2.0 / 3.0)
        x_exact = float(jnp.sqrt(c / (1.0 - c)))  # ~17.27
        assert float(rt) == pytest.approx(float(p.a) * x_exact, rel=2e-2), prov

    def test_explicit_override_wins(self):
        from progenax.profiles.density_poisson import derive_r_t

        rt, prov = derive_r_t([PlummerProfile(1.0)], jnp.array([1.0]), r_t=30.0)
        assert float(rt) == 30.0 and "override" in prov

    def test_king_conflict_with_override_raises(self):
        from progenax.profiles.density_poisson import derive_r_t

        k = KingProfile.from_W0_rc(W0=5.0, r_c=1.0)
        with pytest.raises(ValueError, match="King"):
            derive_r_t([k], jnp.array([1.0]), r_t=0.5 * float(k.r_t))


class TestDeriveRtGradient:
    """AD-vs-FD on the all-infinite branch, which locates r_t by bisection.

    A bisection's answer is built purely from arithmetic on its bracket endpoints; the
    profile parameters enter only through the comparison ``summed_enclosed(mid) < f_enc``,
    a hard threshold with zero derivative. So ``r_t = c * hi0`` with ``c`` piecewise
    constant, and ``d c/d(params)`` is dropped.

    Crucially, a HOMOGENEOUS test cannot detect that. When every component scales with the
    same parameter, ``r_t`` is degree-1 homogeneous, ``c`` really is constant, and the
    gradient comes out exactly right through ``hi0`` alone -- so the check passes while the
    mechanism is broken. These tests therefore break the scale-invariance the bug hides
    behind, which is the only way the comparison discriminates.
    """

    STEPS = (1e-4, 1e-5, 1e-6, 1e-7)

    def _grad_check(self, f, x):
        g_ad = float(jax.grad(f)(x))
        best = None
        for h in self.STEPS:
            g_fd = float((f(x + h) - f(x - h)) / (2.0 * h))
            rel = abs(g_ad - g_fd) / (abs(g_ad) + abs(g_fd) + 1e-30)
            if best is None or rel < best[2]:
                best = (g_ad, g_fd, rel)
        return best

    @pytest.mark.parametrize("a1", [1.0, 2.0])
    def test_gradient_wrt_one_component(self, a1):
        """Vary ONE component; the other is fixed, so r_t is not homogeneous in a1."""
        from progenax.profiles.density_poisson import derive_r_t

        def f(x):
            return derive_r_t(
                [PlummerProfile(r_h=x), PlummerProfile(r_h=3.0)], jnp.array([0.5, 0.5])
            )[0]

        g_ad, g_fd, rel = self._grad_check(f, a1)
        assert rel < 1e-5, f"AD={g_ad:.6e} FD={g_fd:.6e} rel={rel:.2e}"
        assert abs(g_ad) > 1e-8, "gradient is zero -- the bisection lost its derivative"

    @pytest.mark.parametrize("a2", [1.0, 2.0])
    def test_gradient_when_hi0_is_set_by_another_component(self, a2):
        """The sharpest case: hi0 = 1e4*max(a) is pinned by the OTHER component.

        With hi0 independent of the varied parameter, a bisection-only r_t has *no*
        differentiable path at all, so AD is exactly zero while the true derivative is
        order unity.
        """
        from progenax.profiles.density_poisson import derive_r_t

        def f(x):
            return derive_r_t(
                [PlummerProfile(r_h=5.0), PlummerProfile(r_h=x)], jnp.array([0.5, 0.5])
            )[0]

        g_ad, g_fd, rel = self._grad_check(f, a2)
        assert rel < 1e-5, f"AD={g_ad:.6e} FD={g_fd:.6e} rel={rel:.2e}"
        assert abs(g_ad) > 1e-8, "gradient is zero -- the bisection lost its derivative"

    def test_homogeneous_case_still_correct(self):
        """Regression guard for the scale-invariant case, which was already right.

        Kept explicitly so a future fix cannot break what previously worked -- and
        labelled so nobody mistakes it for a discriminating test.
        """
        from progenax.profiles.density_poisson import derive_r_t

        def f(x):
            return derive_r_t(
                [PlummerProfile(r_h=x), PlummerProfile(r_h=2.0 * x)],
                jnp.array([0.5, 0.5]),
            )[0]

        g_ad, g_fd, rel = self._grad_check(f, 1.0)
        assert rel < 1e-5, f"AD={g_ad:.6e} FD={g_fd:.6e} rel={rel:.2e}"

    def test_forward_value_unchanged_by_the_gradient_fix(self):
        """The single-Plummer analytic anchor must be untouched to full precision.

        ``M(<r)/M = x^3/(1+x^2)^{3/2} = f_enc`` has the closed-form solution below; the
        differentiable inversion must not move the VALUE, only supply the derivative.
        """
        from progenax.profiles.density_poisson import derive_r_t

        p = PlummerProfile(r_h=1.0)
        rt, _ = derive_r_t([p], jnp.array([1.0]), f_enc=0.995)
        c = 0.995 ** (2.0 / 3.0)
        x_exact = float(jnp.sqrt(c / (1.0 - c)))
        assert float(rt) == pytest.approx(float(p.a) * x_exact, rel=1e-9)


def test_finite_extent_jit_keeps_provenance_static_when_winner_changes():
    from progenax.profiles.density_poisson import derive_r_t

    def resolve(extents):
        profiles = [EFFProfile(a=1.0, gamma=5.0, r_t=r) for r in extents]
        return derive_r_t(profiles, jnp.array([0.5, 0.5]))[0]

    for extents, gradient in [
        (jnp.array([8.0, 9.0]), [0.0, 1.0]),
        (jnp.array([10.0, 9.0]), [1.0, 0.0]),
    ]:
        assert float(jax.jit(resolve)(extents)) == float(jnp.max(extents))
        np.testing.assert_allclose(jax.jit(jax.grad(resolve))(extents), gradient)
