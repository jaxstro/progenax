"""
Physics validation for the Cartwright & Whitworth (2004) Q substructure diagnostic.

Q = m_bar / s_bar distinguishes centrally-concentrated clusters (Q > 0.8) from
fractal/substructured ones (Q < 0.8). CW04 Table 1 (3D projected to 2D) anchors:
  uniform sphere (3D0) Q ~ 0.79; r^-1 (3D1) ~ 0.84; r^-2 (3D2) ~ 0.93;
  fractal D=1.5/2.0/2.5 -> Q ~ 0.47/0.58/0.70.

These tests validate the SciPy `compute_q_parameter`; the JAX `q_parameter`
(progenax.diagnostics.mst, exact MST with exact derivatives) is checked equal to it
in tests/unit/diagnostics/test_mst_exact.py.

Reference: Cartwright & Whitworth (2004), MNRAS 348, 589.
"""

import numpy as np

from progenax.diagnostics.substructure import compute_q_parameter


def _uniform_sphere(n, seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 1, n)
    r = u ** (1 / 3)
    cos_t = rng.uniform(-1, 1, n)
    sin_t = np.sqrt(1 - cos_t**2)
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack(
        [r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t]
    )


def _plummer(n, seed, a=0.5):
    rng = np.random.default_rng(seed)
    u = np.clip(rng.uniform(0, 1, n), 1e-9, 1 - 1e-9)
    r = a * u ** (1 / 3) / np.sqrt(1 - u ** (2 / 3))
    cos_t = rng.uniform(-1, 1, n)
    sin_t = np.sqrt(1 - cos_t**2)
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack(
        [r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t]
    )


def _concentrated(n, seed):
    """r^-2 number density (radial CDF ~ r, i.e. r = u*R): CW04 '3D2', Q ~ 0.93,
    inside the CW04-calibrated range (unlike a steep Plummer, whose Q > 1)."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(0, 1, n)
    cos_t = rng.uniform(-1, 1, n)
    sin_t = np.sqrt(1 - cos_t**2)
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack(
        [r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t]
    )


def _clumpy(n, seed, k=8, spread=0.06):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-1, 1, (k, 3))
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
    centers *= rng.uniform(0.2, 1.0, (k, 1))
    which = rng.integers(0, k, n)
    return centers[which] + rng.normal(0, spread, (n, 3))


class TestCW04Baselines:
    def test_uniform_sphere_matches_cw04_3d0(self):
        """Uniform sphere Q ~ 0.79 (CW04 '3D0')."""
        Qs = [compute_q_parameter(_uniform_sphere(300, s)) for s in range(8)]
        Qm = np.mean(Qs)
        assert 0.75 < Qm < 0.85, f"uniform-sphere Q = {Qm:.3f} (CW04 3D0 ~ 0.79)"

    def test_concentration_raises_Q(self):
        """Centrally concentrated (Plummer) gives Q > uniform sphere (> 0.8)."""
        Qu = np.mean([compute_q_parameter(_uniform_sphere(300, s)) for s in range(6)])
        Qp = np.mean([compute_q_parameter(_plummer(300, s)) for s in range(6)])
        assert Qp > Qu and Qp > 0.80, (
            f"Plummer Q={Qp:.3f} should exceed uniform {Qu:.3f} and 0.80"
        )

    def test_substructure_lowers_Q(self):
        """Clumpy/substructured distribution gives Q < 0.80."""
        Qc = np.mean([compute_q_parameter(_clumpy(300, s)) for s in range(6)])
        assert Qc < 0.80, f"clumpy Q={Qc:.3f} should be < 0.80 (substructured)"

    def test_full_ordering(self):
        """Q orders the regimes: clumpy < uniform < concentrated."""
        Qc = np.mean([compute_q_parameter(_clumpy(300, s)) for s in range(5)])
        Qu = np.mean([compute_q_parameter(_uniform_sphere(300, s)) for s in range(5)])
        Qp = np.mean([compute_q_parameter(_plummer(300, s)) for s in range(5)])
        assert Qc < Qu < Qp, (
            f"ordering failed: clumpy={Qc:.3f}, unif={Qu:.3f}, plummer={Qp:.3f}"
        )


class TestQNIndependence:
    def test_q_roughly_n_independent(self):
        """CW04: Q is ~N-independent for N > 100 (range/mean < 0.25)."""
        Qs = []
        for N in (150, 300, 600, 1200):
            Qs.append(
                np.mean([compute_q_parameter(_uniform_sphere(N, s)) for s in range(4)])
            )
        Qs = np.array(Qs)
        assert (Qs.max() - Qs.min()) / Qs.mean() < 0.25, f"Q vs N not flat: {Qs}"
