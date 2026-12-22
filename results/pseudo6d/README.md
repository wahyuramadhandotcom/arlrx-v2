# Step 6d: pseudo-split on the development data (D27)

**PSEUDO-CONFIRMATION DATA built from the development data for step 6d (D27); exploratory, not the confirmation data.** Nothing in this folder is a result of the confirmation. The dataset names below are
those of the confirmation datasets only so that the registered code runs its dataset-specific
rules; the data come from the development datasets:

| name | built from |
|---|---|
| dff | M5, weekly store x department totals |
| irpd | M5, one store, items, daily |
| spr | Favorita, two stores of one city, items, daily |
| spr_pandemic | Favorita, the stores of spr, dated origin of D21e moved back six years |

Cut: M5 data end before 2014-10-20, Favorita data before 2016-03-29 (first validation day of the primary
split of Stage 3). Code: `pseudo6d/`, documentation `docs/stage5_pseudo_split.md`. These results
are exploratory; they do not change any hypothesis or rule of D26b.
