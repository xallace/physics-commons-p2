# P2-SQ9 comparison designs (computed by compare.py with check.py)

Score = pinned numerical score `benchmark_J` of check.py (Richardson extrapolation of the runs at dt = 0.005 and 0.0025, 8 decimals). Richardson error est. = |J_fine - J_coarse| / 3, a numerical estimate, not a rigorous error bound.

| Design | \|S\| | Score (benchmark_J) | J_tot (total wall) | Richardson error est. |
| --- | :---: | :---: | :---: | :---: |
| Bare wall, no lattice | 0 | 1.00000000 | 1.000000 | by definition |
| Empty lattice (pure 1D 9-bead chain) | 0 | 0.82666656 | 0.826667 | 8.7e-07 |
| Single intruder (2, 3) | 1 | 0.75725990 | 0.757733 | 8.3e-07 |
| Single front intruder (0, 3) | 1 | 0.75701411 | 0.757024 | 8.2e-07 |
| Symmetric pair (2, 3) + (2, 4) | 2 | 0.69239450 | 0.694024 | 8.0e-07 |
| Rear 2 columns (a = 6, 7) | 16 | 0.61273128 | 0.881305 | 7.9e-07 |
| Front 2 columns (a = 0, 1) | 16 | 0.58086906 | 0.584911 | 7.0e-07 |
| V-wedge deflector | 16 | 0.58081843 | 0.583017 | 7.0e-07 |
| Alternating 8-layer zigzag along center | 8 | 0.42485005 | 0.585870 | 5.4e-07 |
| Central 4 x 4 block (a, b in 2..5) | 16 | 0.41432109 | 0.663682 | 5.5e-07 |
| Mid 2 rows flanking center (b = 3, 4) | 16 | 0.27814240 | 0.771717 | 1.3e-07 |
| Record (example_submission.json) | 16 | 0.25747934 | 0.722686 | 3.2e-07 |
| Full crystal, \|S\| = 64 (infeasible, reference only) | 64 | 0.22526174 | 0.725197 | 2.9e-07 |
