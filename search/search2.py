"""Second search run for P2-SQ9 (|S| <= 16): continue from a start design and end in a
design whose neighbourhood screen (surrogate for all neighbours, check.py for the 40
best) finds nothing better. This is a screen, not a local-optimality proof: neighbours
outside the re-checked set have surrogate values only.

Round 1 and 2: simulated annealing, 8 workers x 32 chains (moves: swap with a random
               or an adjacent empty site, remove, add), surrogate gridsim.grid_J with
               dt = 0.01, T = 25. Round 2 restarts from the best designs of round 1.
Descent:       steepest descent over the full neighbourhood (every swap of an occupied
               with an empty site, every removal, every addition if |S| < 16).
Screen:        (JSON key "certificate") the full neighbourhood of the final design is
               screened with the surrogate; the 40 best neighbours and every neighbour
               within 5e-5 of the
               design's own surrogate value are re-evaluated with check.py. If one of
               them is better according to check.py, the descent continues from it.

Usage: python -I search/search2.py <start.json> <out.json> <seconds_round1> <seconds_round2>
Budgets are wall-clock seconds, so rounds 1 and 2 are not bit-exact on another machine;
descent and screen are deterministic given their start.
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
import gridsim as gs  # noqa: E402

REPO = os.path.dirname(HERE)
DT, TH = 0.01, 25.0
NS, W, KMAX = 64, 8, 16
WORKERS, CHAINS = 8, 32
MARGIN, TOP_VERIFY = 5e-5, 40


def surrogate(occ):
    return gs.grid_J(np.asarray(occ, dtype=np.float64), dt=DT, T=TH)


def nbrs(s):
    a, b = divmod(s, W)
    return [(a + da) * W + b + db for da in (-1, 0, 1) for db in (-1, 0, 1)
            if (da or db) and 0 <= a + da < W and 0 <= b + db < W]


NB = [nbrs(s) for s in range(NS)]


def propose(o, rng):
    o = o.copy()
    occ = np.flatnonzero(o)
    emp = np.flatnonzero(~o)
    r = rng.random()
    if r < 0.06 and len(occ) > 1:
        o[rng.choice(occ)] = False
        return o
    if r < 0.12 and len(occ) < KMAX:
        o[rng.choice(emp)] = True
        return o
    i = rng.choice(occ)
    cand = [j for j in NB[i] if not o[j]]
    j = rng.choice(cand) if (cand and rng.random() < 0.6) else rng.choice(emp)
    o[i] = False
    o[j] = True
    return o


def sa_worker(args):
    seed, starts, budget, T0, T1 = args
    rng = np.random.default_rng(seed)
    cur = np.array(starts, dtype=bool)
    curJ = surrogate(cur)
    seen = {key_of(o): float(j) for o, j in zip(cur, curJ)}
    t0 = time.time()
    it = 0
    while time.time() - t0 < budget:
        temp = T0 * (T1 / T0) ** ((time.time() - t0) / budget)
        prop = np.array([propose(o, rng) for o in cur])
        pj = surrogate(prop)
        for k in range(len(cur)):
            key = key_of(prop[k])
            if pj[k] < seen.get(key, 9.0):
                seen[key] = float(pj[k])
            d = pj[k] - curJ[k]
            if d <= 0 or rng.random() < np.exp(-d / temp):
                cur[k] = prop[k]
                curJ[k] = pj[k]
        it += 1
    top = sorted(seen.items(), key=lambda kv: kv[1])[:40]
    return {"seed": seed, "iterations": it, "evaluations": (it + 1) * len(cur),
            "top": [(list(map(int, k)), j) for k, j in top]}


def neighbourhood(o0):
    out = []
    occ, emp = np.flatnonzero(o0), np.flatnonzero(~o0)
    for i in occ:
        o = o0.copy(); o[i] = False; out.append(o)
        for j in emp:
            o = o0.copy(); o[i] = False; o[j] = True; out.append(o)
    if len(occ) < KMAX:
        for j in emp:
            o = o0.copy(); o[j] = True; out.append(o)
    return out


def check_eval(sites):
    spec = importlib.util.spec_from_file_location("check", os.path.join(REPO, "check.py"))
    ck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ck)
    v = ck.check_submission({"instance": "P2-SQ9", "intruders": sites})
    return v.get("benchmark_J") if v.get("valid") else None


def key_of(o):
    return tuple(int(x) for x in np.flatnonzero(o))


def sites_of(o):
    return [[int(s) // W, int(s) % W] for s in np.flatnonzero(o)]


def eval_many(ex, occs, chunk=64):
    chunks = [np.array(occs[k:k + chunk]) for k in range(0, len(occs), chunk)]
    return np.concatenate(list(ex.map(surrogate, chunks)))


def log(msg, t0):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


def main():
    start_path, out_path = sys.argv[1], sys.argv[2]
    budgets = [float(sys.argv[3]), float(sys.argv[4])]
    t0 = time.time()
    with open(start_path, encoding="utf-8") as fh:
        start_sites = json.load(fh)["intruders"]
    start = gs.occ_from_sites(start_sites).astype(bool)
    result = {"start": start_sites, "surrogate": {"dt": DT, "T": TH}, "rounds": [], "descent": []}
    evaluations = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        nb = neighbourhood(start)
        js = eval_many(ex, nb)
        evaluations += len(nb)
        j_start = float(surrogate(start[None])[0])
        order = np.argsort(js)
        log(f"start surrogate J = {j_start:.7f}; {len(nb)} neighbours, {int(np.sum(js < j_start))} better, "
            f"best {js[order[0]]:.7f}", t0)
        pool = {key_of(start): j_start}
        for k in order[:40]:
            pool[key_of(nb[k])] = float(js[k])
        rng = np.random.default_rng(777)
        for r, budget in enumerate(budgets):
            ranked = [np.isin(np.arange(NS), k) for k, _ in sorted(pool.items(), key=lambda kv: kv[1])[:32]]
            jobs = []
            for w in range(WORKERS):
                starts = []
                for c in range(CHAINS):
                    kind = c % 4
                    if kind == 0:
                        s = ranked[0].copy()
                    elif kind == 1:
                        s = ranked[(w * CHAINS + c) % len(ranked)].copy()
                    elif kind == 2:
                        s = ranked[0].copy()
                        for _ in range(int(rng.integers(2, 5))):
                            s = propose(s, rng)
                    else:
                        s = ranked[int(rng.integers(0, min(8, len(ranked))))].copy()
                        for _ in range(int(rng.integers(1, 3))):
                            s = propose(s, rng)
                    starts.append(s)
                T0 = (1e-2 if w % 2 else 4e-3) if r == 0 else 2e-3
                jobs.append((2000 + 100 * r + w, starts, budget, T0, 3e-5 if r == 0 else 2e-5))
            res = list(ex.map(sa_worker, jobs))
            for x in res:
                evaluations += x["evaluations"]
                for key, j in x["top"]:
                    key = tuple(key)
                    pool[key] = min(j, pool.get(key, 9.0))
            best_key, best_j = min(pool.items(), key=lambda kv: kv[1])
            result["rounds"].append({"round": r + 1, "seconds": budget, "iterations": [x["iterations"] for x in res],
                                     "evaluations": sum(x["evaluations"] for x in res),
                                     "best_surrogate_J": best_j, "best_sites": [[k // W, k % W] for k in best_key]})
            log(f"round {r + 1}: iterations {[x['iterations'] for x in res]}, best surrogate {best_j:.7f}", t0)
            with open(out_path + f".round{r + 1}.json", "w", encoding="utf-8") as fh:
                json.dump([[[k // W, k % W] for k in key] + [j] for key, j in
                           sorted(pool.items(), key=lambda kv: kv[1])[:100]], fh)

        # steepest descent from the best of the pool, then certificate with check.py
        cur = np.isin(np.arange(NS), min(pool.items(), key=lambda kv: kv[1])[0])
        cur_check = check_eval(sites_of(cur))
        log(f"descent start: check.py J = {cur_check}", t0)
        while True:
            cur_j = float(surrogate(cur[None])[0])
            nb = neighbourhood(cur)
            js = eval_many(ex, nb)
            evaluations += len(nb) + 1
            order = np.argsort(js)
            if js[order[0]] < cur_j - 1e-9:
                cand = nb[order[0]]
                cj = check_eval(sites_of(cand))
                if cj is not None and cj < cur_check:
                    result["descent"].append({"sites": sites_of(cand), "surrogate_J": float(js[order[0]]), "check_J": cj})
                    log(f"descent step: surrogate {js[order[0]]:.7f}, check.py {cj}", t0)
                    cur, cur_check = cand, cj
                    continue
            # certificate
            idx = sorted(set(order[:TOP_VERIFY].tolist()) | set(np.flatnonzero(js < cur_j + MARGIN).tolist()))
            checked = list(ex.map(check_eval, [sites_of(nb[k]) for k in idx]))
            better = [(c, k) for c, k in zip(checked, idx) if c is not None and c < cur_check]
            log(f"certificate: {len(nb)} neighbours, {len(idx)} re-checked with check.py, {len(better)} better", t0)
            if better:
                c, k = min(better)
                result["descent"].append({"sites": sites_of(nb[k]), "surrogate_J": float(js[k]), "check_J": c,
                                          "found_by": "certificate"})
                cur, cur_check = nb[k], c
                continue
            result["certificate"] = {
                "neighbours": len(nb), "surrogate_J_design": cur_j,
                "surrogate_better_count": int(np.sum(js < cur_j - 1e-9)),
                "rechecked": len(idx), "margin": MARGIN, "top_verify": TOP_VERIFY,
                "min_check_J_rechecked": min(c for c in checked if c is not None),
                "rechecked_values": [{"sites": sites_of(nb[k]), "surrogate_J": float(js[k]), "check_J": c}
                                     for c, k in sorted(zip(checked, idx), key=lambda t: (t[0] is None, t[0] or 9))],
            }
            break
    result["final"] = {"sites": sites_of(cur), "n": int(cur.sum()), "check_J": cur_check}
    result["surrogate_evaluations"] = evaluations
    result["wall_s"] = round(time.time() - t0, 1)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
        fh.write("\n")
    log(f"final: n = {int(cur.sum())}, check.py J = {cur_check}, {evaluations} surrogate evaluations", t0)


if __name__ == "__main__":
    main()
