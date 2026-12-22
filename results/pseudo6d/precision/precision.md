# Step 6d: precision planning on pseudo-confirmation data (exploratory, D27)

PSEUDO-CONFIRMATION DATA built from the development data for step 6d (D27); exploratory, not the confirmation data.

Distance from the estimate to the one-sided 95 % limit (percentage points; the registered test needs the limit below the bound), the same at the Holm worst case (alpha / 9), and the width of the two-sided 95 % interval. Median over 20 random subsets of series per size; the series were not refitted, so the subsets only approximate datasets of that size. Decisive analysis (mean of the primary split and four origins), 2000 replicates.

| dataset   | hypothesis   |   n_series | full_set   |   subsets |   to_upper_pp |   to_upper_holm_worst_pp |   width95_pp |
|:----------|:-------------|-----------:|:-----------|----------:|--------------:|-------------------------:|-------------:|
| dff       | H1           |         25 | False      |        20 |          2.93 |                     4.87 |         6.98 |
| dff       | H1           |         50 | False      |        20 |          2.11 |                     3.38 |         5.05 |
| dff       | H1           |         70 | True       |         1 |          1.94 |                     3.16 |         4.34 |
| dff       | H2           |         25 | False      |        20 |          3.24 |                     5.46 |         7.37 |
| dff       | H2           |         50 | False      |        20 |          2.36 |                     4.14 |         5.32 |
| dff       | H2           |         70 | True       |         1 |          2.18 |                     3.94 |         4.81 |
| dff       | H3           |         25 | False      |        20 |          0.49 |                     0.85 |         1.12 |
| dff       | H3           |         50 | False      |        20 |          0.35 |                     0.6  |         0.76 |
| dff       | H3           |         70 | True       |         1 |          0.32 |                     0.53 |         0.69 |
| irpd      | H1           |         25 | False      |        20 |          1.68 |                     2.66 |         4.11 |
| irpd      | H1           |         50 | False      |        20 |          1.24 |                     1.88 |         3    |
| irpd      | H1           |        100 | False      |        20 |          0.95 |                     1.45 |         2.18 |
| irpd      | H1           |        200 | False      |        20 |          0.76 |                     1.19 |         1.7  |
| irpd      | H1           |        300 | True       |         1 |          0.63 |                     0.91 |         1.29 |
| irpd      | H2           |         25 | False      |        20 |          1.5  |                     2.15 |         3.89 |
| irpd      | H2           |         50 | False      |        20 |          1.32 |                     1.84 |         3.25 |
| irpd      | H2           |        100 | False      |        20 |          0.89 |                     1.37 |         2.3  |
| irpd      | H2           |        200 | False      |        20 |          0.76 |                     1.12 |         1.85 |
| irpd      | H2           |        300 | True       |         1 |          0.59 |                     0.86 |         1.47 |
| irpd      | H3           |         25 | False      |        20 |          0.2  |                     0.32 |         0.62 |
| irpd      | H3           |         50 | False      |        20 |          0.14 |                     0.25 |         0.47 |
| irpd      | H3           |        100 | False      |        20 |          0.1  |                     0.18 |         0.37 |
| irpd      | H3           |        200 | False      |        20 |          0.07 |                     0.12 |         0.29 |
| irpd      | H3           |        300 | True       |         1 |          0.05 |                     0.09 |         0.24 |
| spr       | H1           |         25 | False      |        20 |          1.26 |                     1.91 |         3.12 |
| spr       | H1           |         50 | False      |        20 |          0.97 |                     1.56 |         2.54 |
| spr       | H1           |        100 | False      |        20 |          0.78 |                     1.18 |         1.92 |
| spr       | H1           |        200 | False      |        20 |          0.65 |                     0.94 |         1.57 |
| spr       | H1           |        300 | False      |        20 |          0.53 |                     0.8  |         1.27 |
| spr       | H1           |        500 | True       |         1 |          0.45 |                     0.67 |         1.03 |
| spr       | H2           |         25 | False      |        20 |          1.32 |                     2.06 |         3    |
| spr       | H2           |         50 | False      |        20 |          1.22 |                     1.81 |         3.05 |
| spr       | H2           |        100 | False      |        20 |          0.86 |                     1.3  |         2.17 |
| spr       | H2           |        200 | False      |        20 |          0.78 |                     1.1  |         1.92 |
| spr       | H2           |        300 | False      |        20 |          0.62 |                     0.93 |         1.5  |
| spr       | H2           |        500 | True       |         1 |          0.55 |                     0.78 |         1.31 |
| spr       | H3           |         25 | False      |        20 |          0.18 |                     0.31 |         0.5  |
| spr       | H3           |         50 | False      |        20 |          0.14 |                     0.25 |         0.42 |
| spr       | H3           |        100 | False      |        20 |          0.11 |                     0.18 |         0.33 |
| spr       | H3           |        200 | False      |        20 |          0.08 |                     0.13 |         0.25 |
| spr       | H3           |        300 | False      |        20 |          0.07 |                     0.12 |         0.23 |
| spr       | H3           |        500 | True       |         1 |          0.06 |                     0.1  |         0.19 |

Full-set rows against `analysis/hypotheses.csv` (largest absolute difference): {"estimate_pct": 4.377600681948479e-07, "upper_pct": 4.907080784627427e-07, "p_one_sided": 0.0}
