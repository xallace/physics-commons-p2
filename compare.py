"""Reproduce the comparison designs of P2-SQ9 with check.py.

Writes comparison.json (full verdicts) and comparison.md (the table).

Usage: python -I compare.py [--jobs N]

The "full crystal" (|S| = 64) is infeasible for P2-SQ9 (|S| <= 16). It is
evaluated as a reference only, through a copy of the P2-SQ9 instance without
the budget, so it uses the same integrator, step sizes and extrapolation.
The bare wall without lattice is J = 1 by the definition of F_ref; the
script confirms it numerically with check.compute_forces.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check  # noqa: E402

REF_INSTANCE = "P2-SQ9-unbudgeted"
check.INSTANCES[REF_INSTANCE] = dict(check.INSTANCES["P2-SQ9"], K_max=None)


def designs():
    with open(os.path.join(HERE, "example_submission.json"), encoding="utf-8") as fh:
        record = json.load(fh)["intruders"]
    return [
        ("empty", "Empty lattice (pure 1D 9-bead chain)", []),
        ("single_2_3", "Single intruder (2, 3)", [[2, 3]]),
        ("single_0_3", "Single front intruder (0, 3)", [[0, 3]]),
        ("pair_2_3_2_4", "Symmetric pair (2, 3) + (2, 4)", [[2, 3], [2, 4]]),
        ("rear_columns", "Rear 2 columns (a = 6, 7)", [[a, b] for a in (6, 7) for b in range(8)]),
        ("front_columns", "Front 2 columns (a = 0, 1)", [[a, b] for a in (0, 1) for b in range(8)]),
        # Two arms, two sites thick, apex at the impacted row:
        # (k, 3-k), (k+1, 3-k), (k, 4+k), (k+1, 4+k) for k = 0..3.
        ("v_wedge", "V-wedge deflector",
         sorted([k + d, 3 - k] for k in range(4) for d in (0, 1))
         + sorted([k + d, 4 + k] for k in range(4) for d in (0, 1))),
        # (a, 3 + a mod 2); its mirror image (a, 4 - a mod 2) gives the same J.
        ("zigzag", "Alternating 8-layer zigzag along center", [[a, 3 + a % 2] for a in range(8)]),
        ("central_block", "Central 4 x 4 block (a, b in 2..5)", [[a, b] for a in range(2, 6) for b in range(2, 6)]),
        ("mid_rows", "Mid 2 rows flanking center (b = 3, 4)", [[a, b] for a in range(8) for b in (3, 4)]),
        ("record", "Record (example_submission.json)", record),
        ("full_crystal", "Full crystal, |S| = 64 (infeasible, reference only)", [[a, b] for a in range(8) for b in range(8)]),
    ]


def bare_wall_J(dt=0.002, steps=3000):
    """Striker alone against the wall, as in self-test 1."""
    u = np.zeros((1, 2))
    vel = np.array([[1.0, 0.0]])
    e_i = np.array([], dtype=np.int64)
    e_f = np.array([], dtype=np.float64)
    wall = np.array([0], dtype=np.int64)
    fx, _, _, _, _, _ = check.compute_forces(u, e_i, e_i, e_f, e_f, e_f, wall)
    peak = 0.0
    for _ in range(steps):
        vel[:, 0] += 0.5 * dt * fx
        u += dt * vel
        fx, _, fw, _, _, _ = check.compute_forces(u, e_i, e_i, e_f, e_f, e_f, wall)
        vel[:, 0] += 0.5 * dt * fx
        peak = max(peak, fw)
    return peak / check.F_REF


def evaluate(job):
    key, label, sites = job
    instance = REF_INSTANCE if len(sites) > check.INSTANCES["P2-SQ9"]["K_max"] else "P2-SQ9"
    t0 = time.time()
    v = check.check_submission({"instance": instance, "intruders": sites})
    return {
        "key": key,
        "label": label,
        "instance": instance,
        "feasible": instance == "P2-SQ9",
        "n_intruders": len(sites),
        "intruders": sorted(sites),
        "seconds": round(time.time() - t0, 1),
        "verdict": v,
    }


def main():
    jobs = os.cpu_count() or 1
    if "--jobs" in sys.argv:
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1])
    todo = designs()
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            results = list(ex.map(evaluate, todo))
    else:
        results = [evaluate(j) for j in todo]

    out = {
        "instance": "P2-SQ9",
        "bare_wall": {"label": "Bare wall, no lattice", "J_by_definition": 1.0, "J_numerical": bare_wall_J()},
        "designs": results,
    }
    with open(os.path.join(HERE, "comparison.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")

    # "|" inside a cell must be escaped, or GitHub does not render the table.
    rows = ["| Design | \\|S\\| | Score (benchmark_J) | J_tot (total wall) | Richardson error est. |",
            "| --- | :---: | :---: | :---: | :---: |",
            "| Bare wall, no lattice | 0 | 1.00000000 | 1.000000 | by definition |"]
    for r in sorted(results, key=lambda r: (not r["feasible"], -r["verdict"].get("benchmark_J", 9.0))):
        v = r["verdict"]
        label = r["label"].replace("|", "\\|")
        if not v["valid"]:
            rows.append("| %s | %d | invalid: %s | | |" % (label, r["n_intruders"], v["error"].replace("|", "\\|")))
            continue
        rows.append("| %s | %d | %.8f | %.6f | %.1e |" % (
            label, r["n_intruders"], v["benchmark_J"], v["J_tot_fine"], v["error_estimate"]))
    table = "\n".join(rows) + "\n"
    with open(os.path.join(HERE, "comparison.md"), "w", encoding="utf-8") as fh:
        fh.write("# P2-SQ9 comparison designs (computed by compare.py with check.py)\n\n"
                 "Score = pinned numerical score `benchmark_J` of check.py (Richardson extrapolation of "
                 "the runs at dt = 0.005 and 0.0025, 8 decimals). Richardson error est. = "
                 "|J_fine - J_coarse| / 3, a numerical estimate, not a rigorous error bound.\n\n" + table)
    print("bare wall: J_numerical = %.9f" % out["bare_wall"]["J_numerical"])
    print(table)


if __name__ == "__main__":
    main()
