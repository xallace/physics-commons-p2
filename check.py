#!/usr/bin/env python3
"""Checker for the proposed Physics Commons problem
"Optimal binary intruder placement in a 2D square Hertzian granular protector"
(working name P2-SQ9).

Model (dimensionless, small-strain 2D Hertzian granular crystal Hamiltonian):
  * Host lattice: M x M identical elastic spheres of radius R = 1, mass m = 1,
    at lattice sites (i, j) for i, j in {0, ..., M-1}, initially at rest and
    touching their four nearest neighbors without precompression.
  * Striker: body 0 of radius r_0 = 1, mass m_0 = 1, touching host sphere
    (0, j_c) with j_c = (M - 1) // 2, moving with initial velocity (1, 0).
  * Binary interstitial intruders: a subset S of {(a, b) : 0 <= a, b <= M-2}.
    Each occupied site (a, b) holds a sphere of exact pass radius
    r_int = sqrt(2) - 1 and same material (mass m_int = r_int^3), touching its
    four surrounding host spheres along the 45-degree diagonals without
    precompression at t = 0.
  * Rigid flat back wall: touches all rear host spheres (M-1, j) along +x.
    Lateral boundaries are free (open).
  * Contacts (small-strain central Hertzian law):
    For each initial contact edge (p -> q) with unit normal n_pq,
      delta_pq = (u_p - u_q) . n_pq,   F_pq = kappa_pq * (delta_pq)_+^(3/2),
      kappa_pq = sqrt(r_p r_q / (r_p + r_q)),
    and against the rigid back wall for each rear host sphere k = (M-1, j),
      F_w,k = 2 * (u_x,k)_+^(3/2).
  * No gravity, no friction, no dissipation; planar 2D translational motion.
  * Objective J(S): maximum single-sphere wall force over t in [0, T_HORIZON],
    normalized by F_ref = 2 * (5/8)^(3/5) (bare-wall peak force of the striker).
    Because the small-strain Hertzian lattice is homogeneous of degree 3/2 in u,
    J(S) is exactly independent of impact speed, Young's modulus, Poisson ratio,
    and material density.

Pinned numerical score (used for record submissions):
  This file, at the commit pinned in the issue, defines the score of a design.
  J_coarse and J_fine are the largest single-sphere wall forces / F_ref of two
  velocity-Verlet runs over [0, T_HORIZON] at dt_coarse = 0.005 and dt_fine = 0.0025,
  each refined by a 3-point parabola around its discrete maximum. The score is
      benchmark_J = round((4 * J_fine - J_coarse) / 3, 8)    (Richardson extrapolation).
  It is a numerical approximation of the continuous-time objective J(S), not J(S).
  A design is valid if it is feasible, |J_fine - J_coarse| <= 1e-5, and, if a claim is
  given, |claimed_J - benchmark_J| <= 1e-5. It beats the record if
      benchmark_J <= record_cutoff = round(record_J - 1e-4, 8),
  with record_J given to 8 decimals as in the issue.
  error_estimate = |J_fine - J_coarse| / 3 is the Richardson estimate of the time-step
  error of J_fine. It assumes second-order convergence; it is a numerical estimate, not
  a rigorous error bound for J(S). Lower bounds on min J(S) and global-optimality claims
  are not checked here; they need an independently checkable proof with rigorous error
  bounds for every numerical estimate used.

Usage:
  python3 check.py submission.json    check a submission and print JSON verdict
  python3 check.py --selftest         run the self-test suite

Submission format:
  {
    "instance": "P2-SQ9",
    "intruders": [[0, 3], [1, 4], ...],
    "claimed_J": 0.451234
  }
  claimed_J is optional.

Requires Python 3.9+ and NumPy.
"""
import json
import math
import sys
import time
import numpy as np

F_REF = 2.0 * (5.0 / 8.0) ** 0.6
R_INT = math.sqrt(2.0) - 1.0
M_INT = R_INT ** 3
INV_SQRT2 = 1.0 / math.sqrt(2.0)

INSTANCES = {
    "P2-SQ9": {
        "M": 9,
        "K_max": 16,
        "T_horizon": 100.0,
        "dt_coarse": 0.005,
        "dt_fine": 0.0025,
        "record_J": 0.25747934,  # current record, 8 decimals, same value as in the issue
    }
}

TOL_CONV = 1e-5       # max |J(dt) - J(dt/2)| for a valid score
TOL_CLAIM = 1e-5      # max |claimed_J - benchmark_J|
RECORD_MARGIN = 1e-4  # improvement required to beat record_J
SCORE_DECIMALS = 8    # precision of benchmark_J, record_J and record_cutoff
TOP_EPISODES = 5
ERROR_ESTIMATE_NOTE = (
    "Richardson estimate |J_fine - J_coarse| / 3 of the time-step error of J_fine; "
    "a numerical estimate, not a rigorous error bound"
)


def record_cutoff(record_J):
    """Largest score that beats record_J: record_J - RECORD_MARGIN at SCORE_DECIMALS."""
    return round(record_J - RECORD_MARGIN, SCORE_DECIMALS)


def beats_record(score, record_J):
    """Record rule for the pinned score (both values at SCORE_DECIMALS)."""
    return round(score, SCORE_DECIMALS) <= record_cutoff(record_J)


def build_contact_graph(M, intruders):
    """Build node masses, edge arrays (p, q, nx, ny, kappa), and rear wall indices."""
    jc = (M - 1) // 2
    n_host = M * M
    n_tot = 1 + n_host + len(intruders)

    mass = np.ones(n_tot, dtype=np.float64)
    if len(intruders) > 0:
        mass[1 + n_host:] = M_INT

    def host_id(i, j):
        return 1 + i * M + j

    kap_hh = math.sqrt(0.5)  # R=1, R=1
    kap_hi = math.sqrt(R_INT / (1.0 + R_INT))

    p_list, q_list, nx_list, ny_list, k_list = [], [], [], [], []

    def add_edge(p, q, nx, ny, kap):
        p_list.append(p)
        q_list.append(q)
        nx_list.append(nx)
        ny_list.append(ny)
        k_list.append(kap)

    # Striker -> host (0, jc)
    add_edge(0, host_id(0, jc), 1.0, 0.0, kap_hh)

    # Host-host horizontal (+x) and vertical (+y) edges
    for i in range(M):
        for j in range(M):
            u = host_id(i, j)
            if i + 1 < M:
                add_edge(u, host_id(i + 1, j), 1.0, 0.0, kap_hh)
            if j + 1 < M:
                add_edge(u, host_id(i, j + 1), 0.0, 1.0, kap_hh)

    # Interstitial intruder diagonal edges to its 4 surrounding host spheres
    for idx_int, (a, b) in enumerate(intruders):
        v = 1 + n_host + idx_int
        # From host to intruder:
        add_edge(host_id(a, b), v, INV_SQRT2, INV_SQRT2, kap_hi)
        add_edge(host_id(a + 1, b), v, -INV_SQRT2, INV_SQRT2, kap_hi)
        add_edge(host_id(a, b + 1), v, INV_SQRT2, -INV_SQRT2, kap_hi)
        add_edge(host_id(a + 1, b + 1), v, -INV_SQRT2, -INV_SQRT2, kap_hi)

    wall_ids = np.array([host_id(M - 1, j) for j in range(M)], dtype=np.int64)

    return (
        n_tot,
        mass,
        np.array(p_list, dtype=np.int64),
        np.array(q_list, dtype=np.int64),
        np.array(nx_list, dtype=np.float64),
        np.array(ny_list, dtype=np.float64),
        np.array(k_list, dtype=np.float64),
        wall_ids,
    )


def compute_forces(u, p_arr, q_arr, nx_arr, ny_arr, k_arr, wall_ids, kappa_scale=1.0):
    """Small-strain tensionless Hertzian contact forces on the contact graph."""
    delta = (u[p_arr, 0] - u[q_arr, 0]) * nx_arr + (u[p_arr, 1] - u[q_arr, 1]) * ny_arr
    active = delta > 0.0

    fx = np.zeros(len(u), dtype=np.float64)
    fy = np.zeros(len(u), dtype=np.float64)
    pe = 0.0

    if np.any(active):
        d = delta[active]
        kap = kappa_scale * k_arr[active]
        fmag = kap * (d ** 1.5)
        pe += float(np.sum(0.4 * kap * (d ** 2.5)))
        f_x = fmag * nx_arr[active]
        f_y = fmag * ny_arr[active]
        pa = p_arr[active]
        qa = q_arr[active]
        # Force on p is -f_vec (repulsive), force on q is +f_vec
        np.add.at(fx, pa, -f_x)
        np.add.at(fy, pa, -f_y)
        np.add.at(fx, qa, f_x)
        np.add.at(fy, qa, f_y)

    # Rigid back wall on rear host spheres
    dw = u[wall_ids, 0]
    wmask = dw > 0.0
    max_fw = 0.0
    tot_fw = 0.0
    peak_row = -1
    if np.any(wmask):
        w_sel = np.where(wmask)[0]
        w_nodes = wall_ids[w_sel]
        d_w = dw[w_sel]
        fw = kappa_scale * 2.0 * (d_w ** 1.5)
        fx[w_nodes] -= fw
        pe += float(np.sum(0.4 * kappa_scale * 2.0 * (d_w ** 2.5)))
        argm = int(np.argmax(fw))
        max_fw = float(fw[argm])
        peak_row = int(w_sel[argm])
        tot_fw = float(np.sum(fw))

    return fx, fy, max_fw, tot_fw, peak_row, pe


def parabolic_peak(f_prev, f_curr, f_next, t_curr, dt):
    """3-point quadratic refinement around a discrete local maximum."""
    denom = f_prev - 2.0 * f_curr + f_next
    if denom >= -1e-18:
        return f_curr, t_curr
    offset = 0.5 * (f_prev - f_next) / denom
    if abs(offset) > 1.0:
        return f_curr, t_curr
    f_ref = f_curr - 0.25 * (f_prev - f_next) * offset
    return max(f_curr, f_ref), t_curr + offset * dt


def simulate_verlet(M, intruders, dt, T_horizon, v0=1.0, kappa_scale=1.0):
    """Integrate 2D small-strain Hertzian lattice with velocity Verlet over [0, T_horizon]."""
    t0 = time.time()
    n_tot, mass, p_arr, q_arr, nx_arr, ny_arr, k_arr, wall_ids = build_contact_graph(M, intruders)
    inv_m = 1.0 / mass
    u = np.zeros((n_tot, 2), dtype=np.float64)
    vel = np.zeros((n_tot, 2), dtype=np.float64)
    vel[0, 0] = v0

    fx, fy, max_fw, tot_fw, peak_row, pe = compute_forces(
        u, p_arr, q_arr, nx_arr, ny_arr, k_arr, wall_ids, kappa_scale
    )
    E0 = 0.5 * float(np.sum(mass * (vel[:, 0] ** 2 + vel[:, 1] ** 2))) + pe

    n_steps = int(round(T_horizon / dt))
    f_prev2 = 0.0
    f_prev1 = max_fw
    row_prev1 = peak_row
    t_prev2 = 0.0
    t_prev1 = tot_fw

    best_fw = max_fw
    best_t = 0.0
    best_row = peak_row
    best_tot_fw = tot_fw
    best_tot_t = 0.0

    wall_impulse = 0.5 * dt * tot_fw
    last_wall_t = 0.0 if tot_fw > 0.0 else -1.0
    max_edrift = 0.0

    episodes = []
    in_ep = tot_fw > 0.0
    ep_start = 0.0
    ep_peak = max_fw
    ep_peak_t = 0.0

    for step in range(1, n_steps + 1):
        vel[:, 0] += 0.5 * dt * fx * inv_m
        vel[:, 1] += 0.5 * dt * fy * inv_m
        u += dt * vel
        fx, fy, max_fw, tot_fw, peak_row, pe = compute_forces(
            u, p_arr, q_arr, nx_arr, ny_arr, k_arr, wall_ids, kappa_scale
        )
        vel[:, 0] += 0.5 * dt * fx * inv_m
        vel[:, 1] += 0.5 * dt * fy * inv_m

        t_now = step * dt
        wall_impulse += dt * tot_fw * (0.5 if step == n_steps else 1.0)

        if tot_fw > 0.0:
            last_wall_t = t_now
            if not in_ep:
                in_ep = True
                ep_start = t_now
                ep_peak = max_fw
                ep_peak_t = t_now
            elif max_fw > ep_peak:
                ep_peak = max_fw
                ep_peak_t = t_now
        else:
            if in_ep:
                episodes.append((ep_peak, ep_start, t_now, ep_peak_t))
                in_ep = False

        if step >= 2 and f_prev1 >= f_prev2 and f_prev1 >= max_fw and f_prev1 > 0.0:
            f_ref, t_ref = parabolic_peak(f_prev2, f_prev1, max_fw, t_now - dt, dt)
            if f_ref > best_fw:
                best_fw = f_ref
                best_t = t_ref
                best_row = row_prev1
        if max_fw > best_fw:
            best_fw = max_fw
            best_t = t_now
            best_row = peak_row

        if step >= 2 and t_prev1 >= t_prev2 and t_prev1 >= tot_fw and t_prev1 > 0.0:
            tf_ref, tt_ref = parabolic_peak(t_prev2, t_prev1, tot_fw, t_now - dt, dt)
            if tf_ref > best_tot_fw:
                best_tot_fw = tf_ref
                best_tot_t = tt_ref
        if tot_fw > best_tot_fw:
            best_tot_fw = tot_fw
            best_tot_t = t_now

        f_prev2 = f_prev1
        f_prev1 = max_fw
        row_prev1 = peak_row
        t_prev2 = t_prev1
        t_prev1 = tot_fw

        if step % 1000 == 0 or step == n_steps:
            ke = 0.5 * float(np.sum(mass * (vel[:, 0] ** 2 + vel[:, 1] ** 2)))
            drift = abs((ke + pe) - E0) / E0
            if drift > max_edrift:
                max_edrift = drift

    if in_ep:
        episodes.append((ep_peak, ep_start, T_horizon, ep_peak_t))

    episodes.sort(key=lambda e: e[0], reverse=True)
    f_ref_scaled = F_REF * (v0 ** 1.2) * (kappa_scale ** 0.4)

    fwd_mask = vel[:, 0] > 0.0
    ke_fwd_end = 0.5 * float(np.sum(mass[fwd_mask] * (vel[fwd_mask, 0] ** 2)))

    return {
        "dt": dt,
        "steps": n_steps,
        "J_max": best_fw / f_ref_scaled,
        "J_tot": best_tot_fw / f_ref_scaled,
        "t_peak_max": round(best_t, 6),
        "t_peak_tot": round(best_tot_t, 6),
        "peak_wall_row": best_row,
        "last_wall_contact_t": round(last_wall_t, 6),
        "wall_episode_count": len(episodes),
        "top_wall_episodes": [
            {
                "J_peak": round(e[0] / f_ref_scaled, 8),
                "t_start": round(e[1], 4),
                "t_end": round(e[2], 4),
                "t_peak": round(e[3], 4),
            }
            for e in episodes[:TOP_EPISODES]
        ],
        "wall_impulse": round(wall_impulse, 8),
        "ke_forward_end": round(ke_fwd_end, 8),
        "max_rel_energy_drift": max_edrift,
        "runtime_s": round(time.time() - t0, 3),
    }


def validate_submission_obj(obj):
    if not isinstance(obj, dict):
        raise ValueError("Submission must be a JSON object.")
    inst_name = obj.get("instance")
    if inst_name not in INSTANCES:
        raise ValueError(f"Unknown instance '{inst_name}'. Expected one of {sorted(INSTANCES)}.")
    inst = INSTANCES[inst_name]
    M = inst["M"]

    raw_intruders = obj.get("intruders")
    if not isinstance(raw_intruders, list):
        raise ValueError("'intruders' must be a list of [a, b] integer pairs.")

    seen = set()
    intruders = []
    for item in raw_intruders:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or isinstance(item[0], bool)
            or isinstance(item[1], bool)
            or not isinstance(item[0], int)
            or not isinstance(item[1], int)
        ):
            raise ValueError(f"Invalid intruder coordinate {item!r}; must be [int, int].")
        a, b = item
        if not (0 <= a <= M - 2 and 0 <= b <= M - 2):
            raise ValueError(f"Intruder coordinate [{a}, {b}] out of bounds [0, {M-2}]^2.")
        if (a, b) in seen:
            raise ValueError(f"Duplicate intruder coordinate [{a}, {b}].")
        seen.add((a, b))
        intruders.append((a, b))

    K_max = inst.get("K_max")
    if K_max is not None and len(intruders) > K_max:
        raise ValueError(f"Too many intruders: {len(intruders)} > K_max={K_max}.")
    intruders.sort()
    claimed_J = obj.get("claimed_J", None)
    if claimed_J is not None:
        if isinstance(claimed_J, bool) or not isinstance(claimed_J, (int, float)) or not math.isfinite(claimed_J):
            raise ValueError("'claimed_J' must be a finite number if provided.")
        claimed_J = float(claimed_J)

    return inst_name, inst, intruders, claimed_J


def check_submission(obj):
    try:
        inst_name, inst, intruders, claimed_J = validate_submission_obj(obj)
    except ValueError as e:
        return {"valid": False, "error": str(e)}

    M = inst["M"]
    T_h = inst["T_horizon"]
    r_coarse = simulate_verlet(M, intruders, dt=inst["dt_coarse"], T_horizon=T_h)
    r_fine = simulate_verlet(M, intruders, dt=inst["dt_fine"], T_horizon=T_h)

    diff = abs(r_fine["J_max"] - r_coarse["J_max"])
    if diff > TOL_CONV:
        return {
            "valid": False,
            "error": f"Step-halving convergence failed: |J_fine - J_coarse| = {diff:.3e} > {TOL_CONV:.1e}.",
            "instance": inst_name,
            "n_intruders": len(intruders),
            "runs": {"coarse": r_coarse, "fine": r_fine},
        }

    # Pinned numerical score: Richardson extrapolation of the two runs, 8 decimals.
    score = round((4.0 * r_fine["J_max"] - r_coarse["J_max"]) / 3.0, SCORE_DECIMALS)
    err_est = diff / 3.0  # Richardson estimate of the time-step error of J_fine

    if claimed_J is not None and abs(claimed_J - score) > TOL_CLAIM:
        return {
            "valid": False,
            "error": f"claimed_J={claimed_J:.8f} disagrees with benchmark_J={score:.8f} by {abs(claimed_J - score):.3e} > {TOL_CLAIM:.1e}.",
            "instance": inst_name,
            "n_intruders": len(intruders),
            "benchmark_J": score,
            "runs": {"coarse": r_coarse, "fine": r_fine},
        }

    return {
        "valid": True,
        "instance": inst_name,
        "n_intruders": len(intruders),
        "benchmark_J": score,
        "J_coarse": round(r_coarse["J_max"], 8),
        "J_fine": round(r_fine["J_max"], 8),
        "error_estimate": err_est,
        "error_estimate_note": ERROR_ESTIMATE_NOTE,
        "J_tot_fine": round(r_fine["J_tot"], 8),
        "claimed_J": claimed_J,
        "record_J": inst["record_J"],
        "record_cutoff": record_cutoff(inst["record_J"]),
        "beats_record": beats_record(score, inst["record_J"]),
        "runs": {"coarse": r_coarse, "fine": r_fine},
    }


def _simulate_rk4_reference(M, intruders, dt, T_horizon):
    n_tot, mass, p_arr, q_arr, nx_arr, ny_arr, k_arr, wall_ids = build_contact_graph(M, intruders)
    inv_m = 1.0 / mass
    u = np.zeros((n_tot, 2), dtype=np.float64)
    vel = np.zeros((n_tot, 2), dtype=np.float64)
    vel[0, 0] = 1.0

    def acc(pos):
        fx, fy, max_fw, _, _, _ = compute_forces(pos, p_arr, q_arr, nx_arr, ny_arr, k_arr, wall_ids)
        return np.column_stack((fx * inv_m, fy * inv_m)), max_fw

    n_steps = int(round(T_horizon / dt))
    best_fw = 0.0
    for _ in range(n_steps):
        a1, fw1 = acc(u)
        if fw1 > best_fw:
            best_fw = fw1
        k1_p, k1_v = vel, a1
        a2, _ = acc(u + 0.5 * dt * k1_p)
        k2_p, k2_v = vel + 0.5 * dt * k1_v, a2
        a3, _ = acc(u + 0.5 * dt * k2_p)
        k3_p, k3_v = vel + 0.5 * dt * k2_v, a3
        a4, _ = acc(u + dt * k3_p)
        k4_p, k4_v = vel + dt * k3_v, a4
        u = u + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        vel = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return best_fw / F_REF


def run_selftest():
    passed = 0

    def ok(name, cond, detail=""):
        nonlocal passed
        if not cond:
            print(f"FAIL: {name} {detail}", file=sys.stderr)
            sys.exit(1)
        passed += 1
        print(f"PASS [{passed:02d}]: {name}")

    # 1. Bare wall analytic peak force: 1 sphere hitting wall directly -> J = 1
    u = np.array([[0.0, 0.0]], dtype=np.float64)
    vel = np.array([[1.0, 0.0]], dtype=np.float64)
    empty_i = np.array([], dtype=np.int64)
    empty_f = np.array([], dtype=np.float64)
    wall_0 = np.array([0], dtype=np.int64)
    dt = 0.002
    max_fw = 0.0
    fx, fy, fw, _, _, _ = compute_forces(u, empty_i, empty_i, empty_f, empty_f, empty_f, wall_0)
    for _ in range(3000):
        vel[:, 0] += 0.5 * dt * fx
        u += dt * vel
        fx, fy, fw, _, _, _ = compute_forces(u, empty_i, empty_i, empty_f, empty_f, empty_f, wall_0)
        vel[:, 0] += 0.5 * dt * fx
        if fw > max_fw:
            max_fw = fw
    ok("Bare-wall peak force equals F_ref (J=1 to 1e-6)", abs(max_fw / F_REF - 1.0) < 1e-6, f"got {max_fw/F_REF}")

    # 2. Empty 9x9 lattice reproduces pure 1D 9-bead chain
    r_empty = simulate_verlet(9, [], dt=0.005, T_horizon=40.0)
    ok("Empty 9x9 lattice J_max == J_tot (pure 1D)", abs(r_empty["J_max"] - r_empty["J_tot"]) < 1e-12)
    ok("Empty 9x9 wall impulse >= striker momentum (1.0)", r_empty["wall_impulse"] >= 1.0)
    ok("Empty 9x9 energy drift < 1e-5", r_empty["max_rel_energy_drift"] < 1e-5)

    # 3. Mirror symmetry (b -> 7 - b) invariance
    sample = [(0, 3), (1, 4), (2, 3), (3, 4)]
    mirror = [(a, 7 - b) for (a, b) in sample]
    r_s = simulate_verlet(9, sample, dt=0.005, T_horizon=30.0)
    r_m = simulate_verlet(9, mirror, dt=0.005, T_horizon=30.0)
    ok("Mirror symmetry invariance (b -> 7-b) to 1e-12", abs(r_s["J_max"] - r_m["J_max"]) < 1e-12)

    # 4. Hertz scale invariance under v0 and kappa changes
    r_v = simulate_verlet(9, sample, dt=0.005 / (2.0 ** 0.2), T_horizon=30.0 / (2.0 ** 0.2), v0=2.0)
    r_k = simulate_verlet(9, sample, dt=0.005 / (3.0 ** 0.4), T_horizon=30.0 / (3.0 ** 0.4), kappa_scale=3.0)
    ok("Hertz velocity scale invariance to 1e-10", abs(r_s["J_max"] - r_v["J_max"]) < 1e-10, f"diff={abs(r_s['J_max']-r_v['J_max']):.2e}")
    ok("Hertz stiffness scale invariance to 1e-10", abs(r_s["J_max"] - r_k["J_max"]) < 1e-10, f"diff={abs(r_s['J_max']-r_k['J_max']):.2e}")

    # 5. Independent RK4 cross-check on nontrivial 2D intruder pattern
    j_rk4 = _simulate_rk4_reference(9, sample, dt=0.005, T_horizon=30.0)
    ok("Independent RK4 agrees with Velocity Verlet to 1e-5", abs(r_s["J_max"] - j_rk4) < 1e-5, f"diff={abs(r_s['J_max']-j_rk4):.2e}")

    # 6. Invalid submission rejections
    bad_cases = [
        ("unknown instance", {"instance": "P2-NOPE", "intruders": []}),
        ("non-list intruders", {"instance": "P2-SQ9", "intruders": "bad"}),
        ("out-of-bounds coord", {"instance": "P2-SQ9", "intruders": [[8, 3]]}),
        ("negative coord", {"instance": "P2-SQ9", "intruders": [[-1, 3]]}),
        ("duplicate coord", {"instance": "P2-SQ9", "intruders": [[2, 3], [2, 3]]}),
        ("float coord", {"instance": "P2-SQ9", "intruders": [[2.0, 3]]}),
        ("bool coord", {"instance": "P2-SQ9", "intruders": [[True, 3]]}),
        ("budget exceeded (K=17 > 16)", {"instance": "P2-SQ9", "intruders": [[a, b] for a in range(3) for b in range(6)][:17]}),
        ("false claimed_J", {"instance": "P2-SQ9", "intruders": [], "claimed_J": 0.123}),
    ]
    for label, payload in bad_cases:
        v = check_submission(payload)
        ok(f"Rejects {label}", not v["valid"])

    # 7. Valid submission acceptance
    v_ok = check_submission({"instance": "P2-SQ9", "intruders": sample})
    ok("Accepts valid submission", v_ok["valid"] and v_ok["error_estimate"] < TOL_CONV)

    # 8. Record cutoff: record_J has 8 decimals; a score exactly 1e-4 below it beats the
    #    record, a score 1e-8 higher does not.
    rec = INSTANCES["P2-SQ9"]["record_J"]
    cut = record_cutoff(rec)
    ok(
        "Record cutoff = record_J - 1e-4 at 8 decimals",
        rec == round(rec, SCORE_DECIMALS)
        and beats_record(cut, rec)
        and not beats_record(round(cut + 1e-8, SCORE_DECIMALS), rec)
        and not beats_record(rec, rec),
        f"record_J={rec!r}, cutoff={cut!r}",
    )

    print(f"\nAll {passed} self-tests passed.")


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 check.py <submission.json | --selftest>", file=sys.stderr)
        sys.exit(2)
    if sys.argv[1] == "--selftest":
        run_selftest()
        return
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        obj = json.load(f)
    verdict = check_submission(obj)
    print(json.dumps(verdict, indent=2))
    sys.exit(0 if verdict.get("valid") else 1)


if __name__ == "__main__":
    main()