# Validation and monitoring

Guide pages: https://gchensy.github.io/kivi/en/user_guide/ with `metrics.html`, `calibration.html`, `validation.html` (ECB report ↔ functions), `psi.html` and `monitoring.html`.

Every score below rises with risk: pass a PD, or `-points`.

## Discrimination

```python
import numpy as np
import pandas as pd
from kivi.datasets import make_applications
from kivi.metrics import delong_test, gains_table, gini, ks, roc_auc, roc_auc_interval

apps = make_applications(n_applicants=20000, rng=0)
book = apps[apps["approved"]]
probability, target = book["incumbent_pd"], book["target"]

print(roc_auc(probability, target), gini(probability, target), ks(probability, target))
print(roc_auc_interval(probability, target, level=0.95))  # rows auc, gini; columns estimate, se, lower, upper
print(gains_table(probability, target, bins=10))          # bands fitted on this sample
```

- `delong_test(current, new, target)` compares two scores of the same rows: difference = new − current, with `se`, `z` and `p_value`.
- `generalized_auc(estimated, realized)` measures ordered grades (the ECB's gAUC).

## Master scale and grades

```python
from kivi.calibration import assign_grades, calibration_table, master_scale

# Grade PDs: a geometric grid over the development PDs (or fit_grade_pd on observed rates).
low, high = probability.quantile([0.05, 0.95])
scale = master_scale(np.geomspace(low, high, 7))  # index grade 1..7: lower, probability, upper; covers [0, 1]
grade = assign_grades(probability, scale)         # ordered categorical
table = calibration_table(grade, target, probability)  # total, event, event_rate, mean_probability
```

- `master_scale(probability, labels=[...])` names the grades, and `boundary="arithmetic"` switches the bounds from geometric to arithmetic means.
- `fit_grade_pd(event, total)` fits log-linear grade PDs to observed default rates.

## Calibration tests

```python
from kivi.calibration import binomial_test, hosmer_lemeshow, jeffreys_test

p_binomial = binomial_test(table["event"], table["total"], table["mean_probability"])
p_jeffreys = jeffreys_test(table["event"], table["total"], table["mean_probability"])
# One-sided: a small p-value means more events than predicted (the PD is too low).
statistic, p_value = hosmer_lemeshow(table["event"], table["total"], table["mean_probability"], ddof=0)
```

- **`ddof` of Hosmer-Lemeshow.** On a validation or monitoring sample the PDs were not fitted there, so use `ddof=0`. Keep the default `ddof=2` only on the sample the model was fitted on.
- **IRB test PD.** To test the grade PD itself, pass `scale["probability"]` aligned to the grades instead of `mean_probability`.
- **More tests:**
  - `spiegelhalter_test(probability, target)` tests individual probabilities, two-sided.
  - `brier_decomposition(groups, target, probability)` splits the Brier score.
  - `concentration_test(counts, initial_counts=...)` checks how concentrated the grades are.
  - `long_run_interval(default_rate_table(...))` gives the interval of the long-run average default rate (margin of conservatism).
  - `most_prudent_pd(event, total)` gives upper bounds for low-default grades.
- **Recalibration:**
  - `platt_fit`/`platt_predict` and `isotonic_fit`/`isotonic_predict`;
  - `prior_correction(probability, sample_rate=..., population_rate=...)` for a sample with another event rate;
  - `central_tendency_shift(probability, central_tendency=...)` to shift the PDs to a target mean.

## Stability: PSI, CSI and Train-vs-OOT comparison

```python
from kivi.binning import bin_edges, cut
import matplotlib.pyplot as plt
from kivi.plotting import comparison_chart
from kivi.stability import comparison_table, psi_table

later = make_applications(n_applicants=8000, rng=1)
later = later[later["approved"]]
edges = bin_edges(probability, bins=10)              # bands from the reference sample only
ref_groups = cut(probability, edges)
cur_groups = cut(later["incumbent_pd"], edges)
psi = psi_table(ref_groups, cur_groups)
print(psi, psi["psi"].sum())                          # reference, current, reference_share, current_share, psi

# Side-by-side population shift and risk performance when both samples have targets.
comp = comparison_table(ref_groups, cur_groups, target, later["target"])
print(comp[["reference_share", "current_share", "psi", "reference_event_rate", "current_event_rate", "woe_diff"]])
bars, line = comparison_chart(comp, metric="woe")     # returns (bars_ax, line_ax)
plt.close(bars.figure)
```

- The PSI or comparison of a variable uses its development groups: `BinningSpec.cut(frame)[col]` of both samples.
- Without targets, `comparison_table` returns counts, smoothed shares, `share_diff` and `psi`; with both targets it adds event counts, event rates, WOE, IV contributions, lift and their differences.
- `csi_table(reference_groups, current_groups, points)` weights each group's shift by its points, so the sum is the change of the mean score.

## Monitoring by period

```python
from kivi.monitoring import monitoring_table

months = pd.period_range("2025-01", periods=12, freq="M")
period = pd.Series(months[np.arange(len(later)) * 12 // len(later)], index=later.index)
report = monitoring_table(
    later["incumbent_pd"], period, later["target"],
    reference_score=probability, bins=10,          # or reference_period=<label of period>
)
print(report)  # total, known, event, event_rate, auc, gini, ks, psi per period
```

- `stability_table(groups_frame, period, reference_groups=...)` gives the PSI of every grouped variable by period.
- `information_table(groups_frame, target, period)` gives the IV of each variable per period.
- A missing target is an unknown outcome: it counts in `total` but not in `known` or the rates.
