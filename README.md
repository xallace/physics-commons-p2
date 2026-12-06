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

The submission format is `{"instance": "P2-SQ9", "intruders": [[a, b], ...], "claimed_J": ...}`; `claimed_J` is optional.

**Pinned numerical score.** Record submissions are ranked by the score `benchmark_J` that `check.py` at the commit pinned in the issue computes. The checker validates the sites and integrates with velocity Verlet over t ∈ [0, 100] at Δt = 0.005 and 0.0025. In each run it refines the largest wall force with a parabola (J_coarse, J_fine). The score is the Richardson extrapolation (4 J_fine − J_coarse) / 3, rounded to 8 decimals. It approximates the continuous-time objective J(S); it is not J(S) itself.

- A design is valid only if the two runs differ by at most 10⁻⁵, and a claim must match the score to within 10⁻⁵.
- A new record needs `benchmark_J` ≤ `record_J` − 10⁻⁴, compared at 8 decimals. With `record_J` = 0.25747934 the cutoff is 0.25737934; the verdict reports it as `record_cutoff`.
- `error_estimate` = |J_fine − J_coarse| / 3 is the Richardson estimate of the time-step error of J_fine. It assumes second-order convergence and is a numerical estimate, not a rigorous error bound.
- `check.py` does not check lower bounds or optimality proofs. A lower bound or a global optimum for the continuous-time objective J(S) needs an independently checkable proof, with rigorous error bounds for every numerical estimate used in it.

The 19 self-tests cover the bare-wall peak, the pure-1D reduction of the empty lattice, mirror symmetry, Hertz scale invariance, an independent RK4 integrator, energy conservation, nine malformed submissions, one valid one and the record cutoff at 8 decimals.

## Comparison values and record

`python compare.py` evaluates all comparison designs with `check.py` (in parallel) and writes [`comparison.json`](comparison.json) and [`comparison.md`](comparison.md). The site lists of the designs are defined in `compare.py`.

The record has the score **0.25747934** with 16 intruders ([`example_submission.json`](example_submission.json), full verdict in [`record_verdict.json`](record_verdict.json)): the two center rows of sites (b = 3, 4) for a = 0 … 6 plus the pair (4, 2), (4, 5).

The neighbourhood result is a **surrogate screen of all 784 single-swap/removal neighbours with 40 full `check.py` checks**. The 784 designs that differ by one swap of an occupied with an empty site (16 × 48) or by one removal (16) were evaluated with the surrogate `search/gridsim.py` (Δt = 0.01, t ≤ 25, no peak refinement); none has a lower surrogate value. The 40 with the lowest surrogate values were re-evaluated with `check.py`; none has a lower score (lowest 0.25751195). The other 744 neighbours have surrogate values only, so this is not a numerical local-optimality claim for the pinned score.

It was found on 2026-12-06 in two search runs, starting from an earlier record (J = 0.27565157). Details and commands are in [`log.md`](log.md).

1. **Run 1:** `search/search.py` and `search/neigh_check.py`.
   - Surrogate: `search/batchsim.py`, Δt = 0.01, t ≤ 25.
   - The single-swap neighbourhood of the start design contained 63 designs with a lower surrogate value.
   - Simulated annealing: 256 chains for 200 s, best J = 0.25910209.
   - One further neighbourhood step gave J = 0.25751195.
   - Results: [`search/search_result.json`](search/search_result.json), [`search/neighbour_step.json`](search/neighbour_step.json).
2. **Run 2:** `search/search2.py`, about 18 min.
   - Surrogate: `search/gridsim.py`, the same model written on the lattice grid. At the same batch size it is about twice as fast and agrees with `batchsim.py` to 10⁻¹⁶.
   - Two simulated-annealing rounds: 256 chains, 540 s and 420 s.
   - Then steepest descent and the neighbourhood screen (784 neighbours in the surrogate, 40 with `check.py`). About 115,000 surrogate evaluations.
   - The annealing found nothing better than the one improving neighbour of the run-1 design. That neighbour is the record.
   - Result: [`search/search2_result.json`](search/search2_result.json), with the neighbourhood screen (key `certificate`) and the 40 `check.py` values. The pools after each round are in `search/search2_result.json.round*.json`.

The annealing phases are budgeted in seconds, so they are not bit-exact on another machine. The neighbourhood steps and the screen are deterministic. The record is a pinned numerical score. Neither local nor global optimality is claimed.

## Files

| File | Content |
|---|---|
| `check.py` | checker and self-tests |
| `example_submission.json` | the record design |
| `record_verdict.json` | output of `python check.py example_submission.json` |
| `compare.py` | reproduces the comparison values |
| `comparison.json`, `comparison.md` | its output |
| `search/` | search code (`batchsim.py`, `gridsim.py`, `search.py`, `neigh_check.py`, `search2.py`) and its results |
| `log.md` | work log: checks, search runs, commands, sources opened, duplicate check |

## Sources

What was read of each source is noted in [`log.md`](log.md).

- I. Szelengowicz, P. G. Kevrekidis, C. Daraio, *Wave propagation in square granular crystals with spherical interstitial intruders*, Phys. Rev. E 86, 061306 (2012). https://doi.org/10.1103/PhysRevE.86.061306
- A. Leonard, C. Daraio, *Stress wave anisotropy in centered square highly nonlinear granular systems*, Phys. Rev. Lett. 108, 214301 (2012). https://doi.org/10.1103/PhysRevLett.108.214301
- I. Szelengowicz, M. A. Hasan, Y. Starosvetsky, A. Vakakis, C. Daraio, *Energy equipartition in two-dimensional granular systems with spherical intruders*, Phys. Rev. E 87, 032204 (2013). https://doi.org/10.1103/PhysRevE.87.032204
- I. Szelengowicz, *Analysis and optimization of stress wave propagation in two-dimensional granular crystals with defects*, Ph.D. thesis, California Institute of Technology (2013). https://doi.org/10.7907/te86-1a15
- M. Á. Salazar de Troya, *Design optimization for 2-D granular media with dissipation*, M.S. thesis, University of Illinois at Urbana-Champaign (2015). https://hdl.handle.net/2142/78570
- R. F. Waymel, *Wave management in 1D and 2D granular systems: designs for stress wave mitigation and control*, Ph.D. thesis, University of Illinois at Urbana-Champaign (2017). https://hdl.handle.net/2142/99492
- M. Espinosa, E. P. Calius, A. J. Hall, G. Dodd, R. K. Das, *Pulse mitigation in ordered granular structures: from granular chains to granular networks*, Nonlinear Dyn. 112, 15671–15699 (2024). https://doi.org/10.1007/s11071-024-09853-9

## Credits

Walter Lehn (independent researcher, GitHub `xallace`) is the proposer and the checker author. The problem design, checker and baseline values were prepared with the help of Gemini (Google); the source check, the comparison script, the searches that found the current record and this repository with the help of Claude (Anthropic).
