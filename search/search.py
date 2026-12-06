"""Short local search for P2-SQ9 (|S| <= 16), started from an earlier record.

Phase 1: full 1-swap / removal neighbourhood of the start design (surrogate).
Phase 2: parallel simulated-annealing chains (swap / local swap / remove / add),
         8 workers x 32 chains, seeds 1000..1007, budget in wall-clock seconds.
Phase 3: verify the best distinct candidates with check.check_submission.
Surrogate: batchsim.batch_J, dt = 0.01, T = 25 (discrete peak, no refinement).

Usage: python -I search/search.py <seconds_for_phase2> <out.json> [<start.json>]
<start.json> is a submission file; default: the start design of the 2026-12-06
run (J = 0.27565157). Set OPENBLAS_NUM_THREADS=1 for speed. Because phase 2 is
budgeted in seconds, the result depends on machine speed and is not bit-exact.
"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import batchsim as bs  # noqa: E402

REPO = os.path.dirname(HERE)
START_2026_12_06 = [[0, 3], [0, 4], [1, 3], [1, 4], [2, 3], [2, 4], [2, 6], [3, 4],
                    [3, 7], [4, 3], [4, 4], [5, 3], [5, 4], [6, 3], [7, 3], [7, 4]]
DT, TH = 0.01, 25.0
NS, W = 64, 8


def load_check():
    spec = importlib.util.spec_from_file_location("check", os.path.join(REPO, "check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sites_of(o):
    return [[int(s) // W, int(s) % W] for s in np.flatnonzero(o)]


def eval_chunk(occ):
    return bs.batch_J(np.asarray(occ, dtype=np.float64), dt=DT, T=TH)


def nbrs(s):
    a, b = divmod(s, W)
    out = []
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            if (da or db) and 0 <= a + da < W and 0 <= b + db < W:
                out.append((a + da) * W + b + db)
    return out


NB = [nbrs(s) for s in range(NS)]


def propose(o, rng):
    o = o.copy()
    occ = np.flatnonzero(o)
    emp = np.flatnonzero(~o)
    n = len(occ)
    r = rng.random()
    if r < 0.06 and n > 1:
        o[rng.choice(occ)] = False
        return o
    if r < 0.12 and n < 16:
        o[rng.choice(emp)] = True
        return o
    i = rng.choice(occ)
    if rng.random() < 0.6:
        cand = [j for j in NB[i] if not o[j]]
        j = rng.choice(cand) if cand else rng.choice(emp)
    else:
        j = rng.choice(emp)
    o[i] = False
    o[j] = True
    return o


def sa_worker(args):
    seed, starts, budget, T0, T1 = args
    rng = np.random.default_rng(seed)
    cur = np.array(starts, dtype=bool)
    curJ = eval_chunk(cur)
    best = {}
    for o, j in zip(cur, curJ):
        best[tuple(np.flatnonzero(o))] = float(j)
    t0 = time.time()
    it = 0
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        temp = T0 * (T1 / T0) ** frac
        prop = np.array([propose(o, rng) for o in cur])
        pj = eval_chunk(prop)
        for k in range(len(cur)):
            key = tuple(np.flatnonzero(prop[k]))
            if key not in best or pj[k] < best[key]:
                best[key] = float(pj[k])
            d = pj[k] - curJ[k]
            if d <= 0 or rng.random() < np.exp(-d / temp):
                cur[k] = prop[k]
                curJ[k] = pj[k]
        it += 1
    top = sorted(best.items(), key=lambda kv: kv[1])[:40]
    return {"seed": seed, "iterations": it, "evals": it * len(cur), "top": [(list(map(int, k)), j) for k, j in top]}


def verify(sites):
    ck = load_check()
    v = ck.check_submission({"instance": "P2-SQ9", "intruders": sites})
    return sites, v


def main():
    budget = float(sys.argv[1])
    out_path = sys.argv[2]
    t_start = time.time()
    rec_sites = START_2026_12_06
    if len(sys.argv) > 3:
        with open(sys.argv[3], encoding="utf-8") as fh:
            rec_sites = json.load(fh)["intruders"]
    rec = bs.occ_from_sites(rec_sites).astype(bool)
    mid = bs.occ_from_sites([[a, b] for a in range(8) for b in (3, 4)]).astype(bool)
    rec_J = float(eval_chunk(rec[None])[0])
    print(f"surrogate J(start) = {rec_J:.7f}", flush=True)

    # Phase 1: neighbourhood of the record
    neigh = []
    occ_i = np.flatnonzero(rec)
    emp_i = np.flatnonzero(~rec)
    for i in occ_i:
        o = rec.copy(); o[i] = False; neigh.append(o)
        for j in emp_i:
            o = rec.copy(); o[i] = False; o[j] = True; neigh.append(o)
    chunks = [np.array(neigh[k:k + 32]) for k in range(0, len(neigh), 32)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        js = np.concatenate(list(ex.map(eval_chunk, chunks)))
    order = np.argsort(js)
    n_better = int(np.sum(js < rec_J - 1e-9))
    print(f"phase 1: {len(neigh)} neighbours in {time.time() - t_start:.0f} s, "
          f"{n_better} better than record, best {js[order[0]]:.7f}", flush=True)
    top_neigh = [neigh[k] for k in order[:8]]

    # Phase 2: SA chains
    rng = np.random.default_rng(12345)
    jobs = []
    for w in range(8):
        starts = []
        for c in range(32):
            r = c % 4
            if r == 0:
                s = rec.copy()
            elif r == 1:
                s = top_neigh[(w + c) % len(top_neigh)].copy()
            elif r == 2:
                s = mid.copy()
            else:
                s = rec.copy()
                for _ in range(3):
                    s = propose(s, rng)
            starts.append(s)
        T0 = 3e-3 if w < 4 else 1e-2
        jobs.append((1000 + w, starts, budget, T0, 3e-5))
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(sa_worker, jobs))
    pool = {}
    for k in order[:40]:
        pool[tuple(np.flatnonzero(neigh[k]))] = float(js[k])
    evals = len(neigh)
    for r in res:
        evals += r["evals"]
        for key, j in r["top"]:
            key = tuple(key)
            pool[key] = min(j, pool.get(key, 9.0))
    ranked = sorted(pool.items(), key=lambda kv: kv[1])
    print(f"phase 2: {evals} surrogate evaluations total, iterations per worker "
          f"{[r['iterations'] for r in res]}, best surrogate {ranked[0][1]:.7f}", flush=True)

    # Phase 3: verify the best 8 with check.py
    cands = [[[s // W, s % W] for s in key] for key, _ in ranked[:8]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        ver = list(ex.map(verify, cands))
    rows = []
    for (key, sj), (sites, v) in zip(ranked[:8], ver):
        rows.append({"sites": sites, "n": len(sites), "surrogate_J": sj,
                     "benchmark_J": v.get("benchmark_J"), "valid": v.get("valid"),
                     "error": v.get("error"), "beats_record": v.get("beats_record")})
        print(f"  n={len(sites)} surrogate={sj:.7f} check={v.get('benchmark_J')} valid={v.get('valid')}", flush=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"surrogate": {"dt": DT, "T": TH}, "record_surrogate_J": rec_J,
                   "phase1": {"neighbours": len(neigh), "better": n_better, "best": float(js[order[0]])},
                   "evaluations": evals, "wall_s": round(time.time() - t_start, 1), "verified": rows}, fh, indent=1)
    print(f"total {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
