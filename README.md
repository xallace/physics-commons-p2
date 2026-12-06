# Optimal binary intruder placement in a 2D square Hertzian granular protector (P2-SQ9)

Materials for a problem proposed to [Physics Commons](https://github.com/OpenRSI-Foundation/physics-commons): the checker, an example submission with the current record, its full verdict, reproducible comparison values, and the search code that found the record.

## Problem

A striker hits the center row of a 9 × 9 square lattice of identical elastic spheres that rests against a rigid wall. Up to 16 of the 64 interstitial sites may be filled with small spheres of the same material that just fit into the gap (radius √2 − 1). The task is to choose the sites so that the largest force any single sphere exerts on the wall is as small as possible.

- **Model:** dimensionless, small-strain, frictionless 2D Hertzian lattice: contact forces κ δ₊^{3/2} on the initial contact edges, κ = sqrt(r_p r_q / (r_p + r_q)), wall force 2 u₊^{3/2}, open lateral sides, no dissipation, no gravity.
- **Objective:** J(S) = maximum single-sphere wall force over t ∈ [0, 100], divided by the peak force of the striker on the bare wall, F_ref = 2 (5/8)^{3/5}. J does not depend on impact speed, modulus or density.
- **Instance P2-SQ9:** M = 9, |S| ≤ 16, sites (a, b) with 0 ≤ a, b ≤ 7; a counts from the striker side towards the wall.

The full statement is in the Physics Commons issue.

## Check a design

You need Python 3.9 or later and NumPy.

```console
python check.py --selftest
python check.py example_submission.json
```

The submission format is `{"instance": "P2-SQ9", "intruders": [[a, b], ...], "claimed_J": ...}`; `claimed_J` is optional. The checker validates the sites, integrates with velocity Verlet at Δt = 0.005 and 0.0025, refines the peak with a parabola and combines both runs by Richardson extrapolation. A design gets a benchmark value only if the two runs differ by at most 10⁻⁵; a claim must match it to within 10⁻⁵, and a new record must beat `record_J` by at least 10⁻⁴. The 18 self-tests cover the bare-wall peak, the pure-1D reduction of the empty lattice, mirror symmetry, Hertz scale invariance, an independent RK4 integrator, energy conservation, nine malformed submissions and one valid one.

## Comparison values and record

`python compare.py` evaluates all comparison designs with `check.py` (in parallel) and writes [`comparison.json`](comparison.json) and [`comparison.md`](comparison.md). The site lists of the designs are defined in `compare.py`.

The record is J = **0.25751195** with 16 intruders ([`example_submission.json`](example_submission.json), full verdict in [`record_verdict.json`](record_verdict.json)). It was found on 2026-12-06 by a short local search, starting from an earlier record (J = 0.27565157):

1. `search/search.py`: full single-swap neighbourhood of the start design (63 of 784 neighbours were better), then 256 simulated-annealing chains for 200 s on 8 processes, with a batched surrogate of the checker (`search/batchsim.py`, Δt = 0.01, t ≤ 25). Best verified result: J = 0.25910209 ([`search/search_result.json`](search/search_result.json)). The run was budgeted in seconds, so it is not bit-exact on another machine.
2. `search/neigh_check.py`: full single-swap neighbourhood of that design; 4 of 784 neighbours were better, the best is the record ([`search/neighbour_step.json`](search/neighbour_step.json)). This step is deterministic.

In total this was about 12,700 surrogate evaluations. The record is a numerical benchmark, not a proof of optimality, and better designs very likely exist.

## Files

| File | Content |
|---|---|
| `check.py` | checker and self-tests |
| `example_submission.json` | the record design |
| `record_verdict.json` | output of `python check.py example_submission.json` |
| `compare.py` | reproduces the comparison values |
| `comparison.json`, `comparison.md` | its output |
| `search/` | search code and its results |

## Credits

Walter Lehn (independent researcher, GitHub `xallace`) is the proposer and the checker author. The problem design, checker and baseline values were prepared with the help of Gemini (Google); the comparison script, the search that found the current record and this repository with the help of Claude (Anthropic).
