"""Scan the full 1-swap / removal neighbourhood of a design (surrogate) and verify
the best neighbour with check.py. Deterministic.

Usage: python -I search/neigh_check.py <search_result.json> <out.json>
The design is the best verified candidate in <search_result.json>.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import batchsim as bs  # noqa: E402
from search import eval_chunk, verify  # noqa: E402

if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fh:
        start = json.load(fh)["verified"][0]["sites"]
    print("start design:", start)
    o0 = bs.occ_from_sites(start).astype(bool)
    j0 = float(eval_chunk(o0[None])[0])
    neigh = []
    for i in np.flatnonzero(o0):
        o = o0.copy(); o[i] = False; neigh.append(o)
        for j in np.flatnonzero(~o0):
            o = o0.copy(); o[i] = False; o[j] = True; neigh.append(o)
    chunks = [np.array(neigh[k:k + 32]) for k in range(0, len(neigh), 32)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        js = np.concatenate(list(ex.map(eval_chunk, chunks)))
    n_better = int(np.sum(js < j0 - 1e-9))
    k = int(np.argmin(js))
    print(f"surrogate J0={j0:.7f}; {len(neigh)} neighbours, {n_better} better, best {js[k]:.7f}")
    out = {"start": start, "start_surrogate_J": j0, "neighbours": len(neigh), "better": n_better,
           "better_surrogate_J": sorted(float(x) for x in js[js < j0 - 1e-9])}
    if n_better:
        sites = [[int(s) // 8, int(s) % 8] for s in np.flatnonzero(neigh[k])]
        _, v = verify(sites)
        print("best neighbour:", sites, "check:", v.get("benchmark_J"), v.get("valid"))
        out["best_neighbour"] = {"sites": sites, "surrogate_J": float(js[k]),
                                 "benchmark_J": v.get("benchmark_J"), "valid": v.get("valid")}
    with open(sys.argv[2], "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
