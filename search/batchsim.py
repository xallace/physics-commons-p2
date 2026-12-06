"""Batched surrogate of check.simulate_verlet for P2-SQ9 (search only).

All 64 interstitial slots always exist as nodes; an empty slot gets kappa = 0 on
its four edges, so it feels no force and never moves. Returns the discrete-time
maximum single-sphere wall force / F_REF (no parabolic refinement) per config.
"""
import math
import numpy as np

M = 9
NS = (M - 1) ** 2
R_INT = math.sqrt(2.0) - 1.0
M_INT = R_INT ** 3
F_REF = 2.0 * (5.0 / 8.0) ** 0.6
S2 = 1.0 / math.sqrt(2.0)


def host(i, j):
    return 1 + i * M + j


def build():
    jc = (M - 1) // 2
    N = 1 + M * M + NS
    P, Q, NX, NY, K, SITE = [], [], [], [], [], []

    def e(p, q, nx, ny, k, s=-1):
        P.append(p); Q.append(q); NX.append(nx); NY.append(ny); K.append(k); SITE.append(s)

    khh = math.sqrt(0.5)
    khi = math.sqrt(R_INT / (1.0 + R_INT))
    e(0, host(0, jc), 1.0, 0.0, khh)
    for i in range(M):
        for j in range(M):
            if i + 1 < M:
                e(host(i, j), host(i + 1, j), 1.0, 0.0, khh)
            if j + 1 < M:
                e(host(i, j), host(i, j + 1), 0.0, 1.0, khh)
    for a in range(M - 1):
        for b in range(M - 1):
            s = a * (M - 1) + b
            v = 1 + M * M + s
            e(host(a, b), v, S2, S2, khi, s)
            e(host(a + 1, b), v, -S2, S2, khi, s)
            e(host(a, b + 1), v, S2, -S2, khi, s)
            e(host(a + 1, b + 1), v, -S2, -S2, khi, s)
    mass = np.ones(N)
    mass[1 + M * M:] = M_INT
    E = len(P)
    D = np.zeros((N, E))  # +1 at p, -1 at q
    D[P, np.arange(E)] = 1.0
    D[Q, np.arange(E)] = -1.0
    wall = np.array([host(M - 1, j) for j in range(M)])
    return dict(N=N, E=E, D=D, nx=np.array(NX), ny=np.array(NY), k=np.array(K),
                site=np.array(SITE), inv_m=1.0 / mass, wall=wall)


G = build()


def kappas(occ):
    """occ: (B, 64) 0/1 -> (B, E) edge stiffness."""
    occ = np.asarray(occ, dtype=np.float64)
    B = occ.shape[0]
    k = np.broadcast_to(G["k"], (B, G["E"])).copy()
    m = G["site"] >= 0
    k[:, m] *= occ[:, G["site"][m]]
    return k


def batch_J(occ, dt=0.005, T=30.0):
    occ = np.atleast_2d(occ)
    B = occ.shape[0]
    N, D, nx, ny, wall, inv_m = G["N"], G["D"], G["nx"], G["ny"], G["wall"], G["inv_m"]
    DT = np.ascontiguousarray(D.T)
    kap = kappas(occ)
    knx = kap * nx
    kny = kap * ny
    ux = np.zeros((B, N)); uy = np.zeros((B, N))
    vx = np.zeros((B, N)); vy = np.zeros((B, N))
    vx[:, 0] = 1.0
    best = np.zeros(B)

    def forces():
        d = (ux @ D) * nx + (uy @ D) * ny
        np.maximum(d, 0.0, out=d)
        f = d * np.sqrt(d)
        fx = -(f * knx) @ DT
        fy = -(f * kny) @ DT
        w = ux[:, wall]
        np.maximum(w, 0.0, out=w)
        fw = 2.0 * w * np.sqrt(w)
        fx[:, wall] -= fw
        return fx, fy, fw.max(axis=1)

    fx, fy, mw = forces()
    h = 0.5 * dt
    for _ in range(int(round(T / dt))):
        vx += h * fx * inv_m; vy += h * fy * inv_m
        ux += dt * vx; uy += dt * vy
        fx, fy, mw = forces()
        vx += h * fx * inv_m; vy += h * fy * inv_m
        np.maximum(best, mw, out=best)
    return best / F_REF


def occ_from_sites(sites):
    o = np.zeros(NS)
    for a, b in sites:
        o[a * (M - 1) + b] = 1.0
    return o
