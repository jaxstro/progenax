"""Calibrated proxies for Q and mass segregation (repo-only, not released).

``q_approx`` multiplies (N-1) times the mean nearest-neighbour distance by a
constant fitted on uniform spheres at N = 500; ``segregation_approx`` uses a
sigmoid mass cut with a tuned width. Neither converges to the statistic it
imitates. The released, exact statistics are ``progenax.diagnostics.q_parameter``,
``lambda_msr`` and ``radial_concentration`` (exact MST and hard selections, with
exact derivatives). Kept here for reproducing earlier results only.
"""
