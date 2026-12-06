"""Batched surrogate of check.simulate_verlet for P2-SQ9 on the lattice grid (search only).

Same model and velocity-Verlet scheme as check.py, written with array slices on
the 9 x 9 host grid and the 8 x 8 interstitial grid. An empty site has stiffness
0 on its four edges, so its sphere feels no force and never moves. Returns the
discrete-time maximum single-sphere wall force / F_REF (no parabolic refinement)
for each configuration of the batch.
"""
import math

import numpy as np

M = 9
W = M - 1
JC = (M - 1) // 2
R_INT = math.sqrt(2.0) - 1.0
INV_M_INT = 1.0 / R_INT ** 3
F_REF = 2.0 * (5.0 / 8.0) ** 0.6
KHH = math.sqrt(0.5)
KHI = math.sqrt(R_INT / (1.0 + R_INT))
S = 1.0 / math.sqrt(2.0)


def _p15(d):
    d = np.maximum(d, 0.0)
    return d * np.sqrt(d)


def grid_J(occ, dt=0.01, T=25.0):
    """occ: (B, 64) 0/1 occupancy, site index a * 8 + b. Returns (B,) J values."""
    occ = np.atleast_2d(np.asarray(occ, dtype=np.float64))
    B = occ.shape[0]
    kap = KHI * occ.reshape(B, W, W)
    hx = np.zeros((B, M, M)); hy = np.zeros((B, M, M))
    hvx = np.zeros((B, M, M)); hvy = np.zeros((B, M, M))
    wx = np.zeros((B, W, W)); wy = np.zeros((B, W, W))
    wvx = np.zeros((B, W, W)); wvy = np.zeros((B, W, W))
    sx = np.zeros(B); svx = np.ones(B)

    def forces():
        fx = np.zeros((B, M, M)); fy = np.zeros((B, M, M))
        F = KHH * _p15(sx - hx[:, 0, JC])          # striker -> host (0, jc)
        fs = -F
        fx[:, 0, JC] += F
        F = KHH * _p15(hx[:, :-1, :] - hx[:, 1:, :])  # host-host along x
        fx[:, :-1, :] -= F; fx[:, 1:, :] += F
        F = KHH * _p15(hy[:, :, :-1] - hy[:, :, 1:])  # host-host along y
        fy[:, :, :-1] -= F; fy[:, :, 1:] += F
        # host -> intruder edges, normals (s,s), (-s,s), (s,-s), (-s,-s)
        F1 = S * kap * _p15(S * ((hx[:, :-1, :-1] - wx) + (hy[:, :-1, :-1] - wy)))
        F2 = S * kap * _p15(S * (-(hx[:, 1:, :-1] - wx) + (hy[:, 1:, :-1] - wy)))
        F3 = S * kap * _p15(S * ((hx[:, :-1, 1:] - wx) - (hy[:, :-1, 1:] - wy)))
        F4 = S * kap * _p15(S * (-(hx[:, 1:, 1:] - wx) - (hy[:, 1:, 1:] - wy)))
        fx[:, :-1, :-1] -= F1; fy[:, :-1, :-1] -= F1
        fx[:, 1:, :-1] += F2; fy[:, 1:, :-1] -= F2
        fx[:, :-1, 1:] -= F3; fy[:, :-1, 1:] += F3
        fx[:, 1:, 1:] += F4; fy[:, 1:, 1:] += F4
        gx = F1 - F2 + F3 - F4
        gy = F1 + F2 - F3 - F4
        Fw = 2.0 * _p15(hx[:, M - 1, :])            # rigid back wall
        fx[:, M - 1, :] -= Fw
        return fs, fx, fy, gx, gy, Fw.max(axis=1)

    fs, fx, fy, gx, gy, mw = forces()
    best = mw.copy()
    h = 0.5 * dt
    for _ in range(int(round(T / dt))):
        svx += h * fs; hvx += h * fx; hvy += h * fy; wvx += (h * INV_M_INT) * gx; wvy += (h * INV_M_INT) * gy
        sx += dt * svx; hx += dt * hvx; hy += dt * hvy; wx += dt * wvx; wy += dt * wvy
        fs, fx, fy, gx, gy, mw = forces()
        svx += h * fs; hvx += h * fx; hvy += h * fy; wvx += (h * INV_M_INT) * gx; wvy += (h * INV_M_INT) * gy
        np.maximum(best, mw, out=best)
    return best / F_REF


def occ_from_sites(sites):
    o = np.zeros(W * W)
    for a, b in sites:
        o[a * W + b] = 1.0
    return o
