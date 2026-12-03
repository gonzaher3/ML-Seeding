# Feature spread with the constructed sets added (2026-12-01)

**Question:** with the 20 constructed sets added to the 20 random sets on every graph (40 total), do we see the
whole range of each feature, and is it filled evenly?

**Data:** traced caches (1000 graphs x 20 random sets) + `data/extended/spread_library_<PAPER / Chung-Lu>.pkl`
(1000 graphs x 20 constructed sets, see `../README.md`). No matcher runs. Code: `code/combined_ribbons.py`.

| File | What |
|---|---|
| `summary_gap.png` | **Headline.** Per feature: median largest empty gap in a graph's values, as a share of its range. Light blue = 20 random only (gap includes the unreached ends), violet = all 40. Dashed = perfectly even 40 sets (1/39 = 2.6%). |
| `PAPER/`, `ChungLu/` | Ribbons, same panels as `../PAPER/`. Violet band = range of all 40, blue band = range of the 20 random, dots = each constructed set. |
| `gap_summary.csv` | Numbers behind `summary_gap.png`. |

**Coverage is 100% by construction** (the top / bottom lines are drawn from these same sets), so the useful
measure is evenness: the largest empty gap.

## Result
- Adding the constructed sets roughly halves the largest gap (PAPER mean seed degree 67% -> 25%; cascade
  after 3 steps 74% -> 41%), but it is still far from even (ideal 2.6%): typically 15-50% of the range is empty.
- Pattern: the random sets sit in one clump, the constructed sets at or near the ends, with a hole between.
- Gaps of 50% / 100% on small-integer features (strong3, cascade_r3 steps, W3_W2 edges) are unavoidable:
  the range is only 2-3 values.
- Chung-Lu distance-to-seed features are an artefact (unreachable = distance 400), as before.
