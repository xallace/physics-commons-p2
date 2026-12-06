# Work log P2-SQ9

Commands are run from the repository root with Python 3.12 and NumPy 2.5 on Windows 11
(8 logical CPUs). `-I` isolates Python from the environment. For the search scripts,
`OPENBLAS_NUM_THREADS=1` was set.

## Starting point (2026-12-05)

The proposer prepared the problem statement, `check.py`, a first comparison table and a first
record (J = 0.27565157, "SA swap search") with Gemini. This log starts with checking those files.

## Checks of the supplied files (2026-12-06)

- `python -I check.py --selftest`: 18/18 passed.
- `python -I check.py example_submission.json`: the verdict matched the supplied
  `record_verdict.json` in every value except the run times (and the last bit of three floats).
- `python -I compare.py`: all 12 J values of the first table were reproduced to 8 decimals. The
  site lists of the designs are now fixed in `compare.py`.
  - V-wedge: J = 0.58081843 is reproduced by two-site-thick arms from the impacted row, but the
    stated J_tot = 0.582599 was not. J does not depend on the arm ends (12 or 16 sites give the same
    J), so the original layout cannot be recovered from J. With the definition in `compare.py`,
    J_tot = 0.583017; the table now uses that value.
  - Alternating zigzag: (a, 3 + a mod 2) and its mirror image give the same J.
- The number of feasible configurations is sum_{k=0..16} C(64, k) = 713,250,450,657,109
  ≈ 7.13·10^14 (the first draft said 6.55·10^14).
- A local check takes about 5–6 s on this machine (coarse run 1.8 s, fine run 3.4 s).

## Search run 1 (2026-12-06, about 4.5 min)

```console
python -I search/search.py 200 search/search_result.json
python -I search/neigh_check.py search/search_result.json search/neighbour_step.json
```

- Surrogate: `search/batchsim.py`, the same model with dense incidence matrices, Δt = 0.01,
  t ≤ 25, discrete peak. It agrees with `check.py` to a few 10^-6.
- The full single-swap neighbourhood of the first record (784 designs: 16 × 48 swaps plus 16
  removals) contained 63 designs with a lower surrogate value, the best with J ≈ 0.26460 (surrogate).
  The search therefore continued from the first record.
- 256 simulated-annealing chains ran for 200 s on 8 processes (seeds 1000–1007, about 45 iterations
  per chain). The best design verified with `check.py` had J = 0.25910209.
- Its neighbourhood contained 4 better designs. The best, J = 0.25751195, was verified with
  `check.py` and became the interim record.
- About 12,700 surrogate evaluations in total. The SA phase is budgeted in seconds and is not
  bit-exact on another machine; the neighbourhood step is deterministic.

## Search run 2 (2026-12-06, about 20 min including a test run)

```console
python -I search/search2.py example_submission.json search/search2_result.json 540 420
```

(`example_submission.json` held the interim record J = 0.25751195 at that time.)

- Surrogate: `search/gridsim.py`, the same model with array slices on the 9 × 9 and 8 × 8 grids.
  It agrees with `batchsim.py` to 10^-16 on 8 test designs. At batch size 32 it takes 28 ms per
  design and process, versus 57 ms for `batchsim.py`.
- A 1.5-min test run with 3-s rounds already reached the final design.
- The neighbourhood of the interim record contained one better design (surrogate 0.2574838).
- SA round 1 (540 s): 8 workers × 32 chains, about 260 iterations per chain, T from 4·10^-3 or
  10^-2 down to 3·10^-5, 67,200 evaluations.
- SA round 2 (420 s): restarts from the best 32 designs, about 180 iterations per chain, 46,080
  evaluations.
- Neither round found anything better than that neighbour.
- Steepest descent from it found no improving neighbour in the surrogate (0 of 784).
- Neighbourhood screen (key `certificate` in the result): the 40 best neighbours by surrogate value
  (which include every neighbour within 5·10^-5 of the design's own surrogate value) were
  re-evaluated with `check.py`. The best of them have J = 0.25751195 and 0.25786082, so none of the
  40 is better. The other 744 neighbours have surrogate values only (see Revision 1).
- 114,849 surrogate evaluations, 1,086 s.

Result: J = 0.25747934, `check.py`-verified. That is the interim record with (3, 2) replaced by
(4, 2), mirror-symmetric under b → 7 − b. The gain over the interim record (3.3·10^-5) is below the
record margin of 10^-4; this design is the end point of the descent and of the neighbourhood screen.

## Sources: what was opened (2026-12-06)

- Szelengowicz, Kevrekidis & Daraio 2012, PRE 86, 061306: full text (CaltechAUTHORS copy). Checked:
  - intruder radius (√2 − 1)R;
  - uncompressed stainless-steel packing;
  - intruders of tungsten carbide, stainless steel, brass and PTFE;
  - 14.32 % of the input energy redirected for a single stainless-steel intruder;
  - optimization of the intruder locations is "an ongoing project led by the authors".
- Leonard & Daraio 2012, PRL 108, 214301: full text (CaltechAUTHORS copy). The interstitials are
  cylinders (19 × 19 in a 20 × 20 sphere array), so the 64-site design here is only their spherical
  analogue.
- Szelengowicz et al. 2013, PRE 87, 032204: full text (CaltechAUTHORS copy). It covers a line of
  intruders between two chains and energy equipartition.
- Espinosa et al. 2024, Nonlinear Dyn. 112: full text (open access, read in a browser).
  - It does **not** say there is a "lack of systematic benchmarks for 2D architectures"; the first
    draft's sentence was removed.
  - Used instead: intruders redirect pulses or give equipartition; granular networks are promising
    for impact mitigation (reversible deformation, low relative density); design complexity is among
    the challenges.
- Salazar de Troya 2015, M.S. thesis, UIUC (hdl 2142/78570): abstract only, because the full text
  is not openly available. It optimizes interstitial bead placement in 2D packings with a limited
  number of intruders and relaxes presence to volume fractions.
- Waymel 2017, Ph.D. thesis, UIUC (hdl 2142/99492): full text, chapter 5. It applies that scheme to
  cylindrical intruders in brass-bead packings with experiments and notes that "for some
  optimization scenarios, the numerical scheme does not outperform the baseline test cases".
- Szelengowicz 2013, Ph.D. thesis, Caltech (doi 10.7907/te86-1a15): open-access PDF, reached via
  thesis.caltech.edu after thesis.library.caltech.edu failed with SSL errors. Chapters 5 and 6 were
  read in part.
  - This is the closest prior work.
  - Chapter 5 optimizes intruder placement by gradient-based transient topology optimization in a
    walled 20 × 20 stainless-steel square packing: volume fractions as design variables, a limit on
    the number of intruders (n_max = 20) and an SRV constraint for discrete designs.
  - Its objectives include the peak energy at the wall opposite the impact (tungsten-carbide
    intruders) and the reaction force at the end wall (steel or brass intruders).
  - Chapter 6 compares this with a breeder genetic algorithm.
  - No dimensionless instance and no checking program are given.
- Two 2012 conference contributions from the first draft (EngOpt 2012, SEM 2012, "Topology
  optimization in two-dimensional ... granular crystals") were not found in Crossref, in OpenAlex or
  in the reference lists above. They were removed.
- Bibliographic data of the four journal articles were checked against Crossref.

## Duplicate check (2026-12-06)

- `data/commons_founding.json` (1,915 problems) and `data/commons.json` (85 problems) from
  openrsi.foundation/openrsi-physics: a keyword search (granular, Hertz, intruder, interstitial,
  solitary wave, protector, wall force, granular crystal, …) found no 2D Hertzian granular-crystal
  or intruder problem. The hits concern gravitational waves, sphere packings, granular flow and
  superconductivity.
- GitHub issues of OpenRSI-Foundation/physics-commons (all states; searches "granular", "Hertz",
  "intruder", "interstitial", "granular crystal", "wall force"): only #3 (wet granular network
  forecasting), #88 (PC-844, 1D dimer chain), #178 (PC-851, 1D protector) and #179 (granular
  stopping height). None is a 2D intruder placement problem.

## Final numbers (2026-12-06)

```console
python -I check.py --selftest                   # 18/18 passed (19/19 since Revision 1)
python -I check.py example_submission.json      # = record_verdict.json
python -I compare.py                            # comparison.json, comparison.md
```

- Record: 16 sites (0..6, 3), (0..6, 4), (4, 2), (4, 5).
  - J = 0.25747934 (coarse 0.25748061, fine 0.25747966, Richardson error estimate 3.2·10^-7).
  - Peak at t = 14.678 on rear row j = 4; J_tot = 0.722686.
  - The largest later wall episode has J = 0.0418 (t ≈ 36).
- `record_J` in `check.py`: 0.257479 (0.25747934 since Revision 1).
- Comparison designs: unchanged from the first table, except V-wedge J_tot = 0.583017. The full
  crystal (64 sites, infeasible) has J = 0.22526174.

## Revision 1 (2026-12-06, review on issue #260)

The maintainer asked for four changes (comment 7452228993, `revision-1`):

1. Replace the exact-checker wording with a definition of the pinned numerical score for record
   submissions, and describe the reported error as a Richardson estimate.
2. State that a lower bound or a global optimum for the continuous-time objective needs an
   independently checkable proof, with rigorous error bounds for every numerical estimate used.
3. Describe the neighbourhood result as a surrogate screen with 40 full checks.
4. Use the same record value and precision in the statement and in the checker's cutoff.

Changes:

- `check.py`
  - The docstring defines the pinned score: `benchmark_J` = round((4 J_fine − J_coarse)/3, 8).
    It also says that `error_estimate` = |J_fine − J_coarse|/3 is a Richardson estimate, not a
    rigorous bound, and that bounds and optimality proofs are not checked by `check.py`.
  - `record_J` = 0.25747934 (was 0.257479). The claim check and the record rule now use the score
    rounded to 8 decimals. A record needs `benchmark_J` ≤ `record_cutoff` = round(`record_J` − 10^-4, 8)
    = 0.25737934.
  - The verdict has two new fields, `record_cutoff` and `error_estimate_note`.
  - New self-test 19 checks the cutoff at 8 decimals. The word "exact" was removed from the
    force docstring and the scale-invariance test names.
- `compare.py`: the table columns are now "Score (benchmark_J)" and "Richardson error est.", the
  bare-wall row says "by definition", and the JSON key is `J_by_definition` (was `J_exact`). The
  "|" in "|S|" is now escaped: before, GitHub did not render `comparison.md` as a table (the same
  fault, `$|S|$` in a table cell, broke the table in the issue; it now uses `\vert`).
- `README.md`, `search/search2.py` (docstring only) and this log: the neighbourhood result is
  described as a surrogate screen of all 784 single-swap/removal neighbours with 40 full
  `check.py` checks. The other 744 neighbours have surrogate values only (`search/gridsim.py`,
  Δt = 0.01, t ≤ 25, no peak refinement), so no local optimality is claimed for the pinned score.
  The full benchmark comparison of all 784 neighbours was not run.

Checks:

```console
python -I check.py --selftest                   # 19/19 passed
python -I check.py example_submission.json      # = record_verdict.json
python -I compare.py                            # comparison.json, comparison.md
```

- Every score, J_coarse, J_fine, J_tot and error estimate in `record_verdict.json` and
  `comparison.json` is the same as before. Only `record_J`, the two new fields and the run times
  changed. For the record, `beats_record` is false: 0.25747934 > 0.25737934.
