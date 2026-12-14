# Scorecard development

Guide pages: https://gchensy.github.io/kivi/en/user_guide/risk_workflow.html (short walkthrough), plus `binning.html`, `woe_iv.html`, `spec.html`, `selection.html` and `scorecard.html` under the same path.

## End-to-end recipe (bank data)

```python
import numpy as np
import pandas as pd
from kivi.datasets import load_bank
from kivi.univariate import profile_table
from kivi.spec import BinningSpec, fit_spec
from kivi.selection import correlation_filter, logistic_regression, stepwise, vif
from kivi.scorecard import ScorecardSpec

data = load_bank()                       # binary column "target", 1 = event
dev = data.sample(frac=0.7, random_state=0)
val = data.drop(dev.index)

# Screening. duration is known only after the call (a leak); day and month describe the campaign.
candidates = [c for c in data.columns if c not in ("target", "duration", "day", "month")]
special = {"pdays": [-1]}                # -1 = never contacted: a group of its own
profile = profile_table(dev[candidates], dev["target"], special=special)
print(profile[["iv", "missing_share", "special_share"]].sort_values("iv", ascending=False))

# Binning and WOE of every column, fitted on development only.
# method applies to numeric columns; categorical columns keep their labels unless a
# dict method groups them ("rare" pools small categories, "chimerge" merges similar ones).
method = {c: "optimal" for c in candidates if pd.api.types.is_numeric_dtype(dev[c])}
method["job"] = "chimerge"
spec = fit_spec(dev[candidates], dev["target"], method=method, bins=5, special=special)
summary = spec.summary()                 # kind, bins, iv, trend, min_bin_share, ...
print(summary.sort_values("iv", ascending=False))

X_dev = spec.woe_transform(dev)
X_val = spec.woe_transform(val)

# Selection: IV floor, correlation filter keeping the higher IV, stepwise with positive coefficients.
iv = summary["iv"]
strong = iv[iv >= 0.02].index.tolist()
kept = correlation_filter(X_dev[strong], threshold=0.7, priority=iv[strong])
selected = list(stepwise(X_dev[kept], dev["target"]))   # positive=True is the default
model = logistic_regression(X_dev[selected], dev["target"])  # coef, se, z, p_value; row "intercept"
print(model)
print(vif(X_dev[selected]))

# Scorecard: 600 points at good:bad odds of 50:1, 20 points to double the odds.
card = ScorecardSpec.from_model(
    spec.select(selected),
    model["coef"].drop("intercept"),
    model.loc["intercept", "coef"],
    pdo=20, base_score=600, base_odds=50,
)
score_val = card.score(val)              # higher = better
pd_val = card.probability(val)           # PD implied by the card
points_val = card.points(val)            # points per variable

# Save the pieces production needs and check that they load and reproduce the results.
spec_json = spec.select(selected).to_json(indent=2)
card_json = card.to_json(indent=2)
assert BinningSpec.from_json(spec_json).woe_transform(val).equals(X_val[selected])
assert ScorecardSpec.from_json(card_json).score(val).equals(score_val)
```

Notes:

- **Base odds** are good:bad: `base_odds=50` means 50 goods for every bad at `base_score`. Points rise with quality, so pass `-score` or `card.probability(...)` to the metrics.
- **`ScorecardSpec`** also takes `scale=` (a master scale, then `.grade()`), `calibration=` and `decimals=` for rounded points. `card.reason_codes(frame, top=3)` names the variables that cost each applicant the most points.
- **Single variables.** `bin_edges`/`optimal_edges` → `cut` → `woe_table` → `woe_transform` work one variable at a time. `woe_table(...)` has the columns `non_event, event, total, non_event_share, event_share, total_share, event_rate, woe, iv`.
- **Explicit edges** for policy bands: `fit_spec(..., bins={"age": [-np.inf, 25, 35, 50, np.inf]})`. In a dict `bins`, edges run from `-inf` to `inf` and must not be combined with a `method` for the same column.
- **Missing values** form their own group. `fit_spec(missing={"balance": 0})` puts them in the bin that holds 0 instead, for sparse missing values.
- **Hand-set category groups:** `fit_spec(groups={"education": {"primary": "basic", "unknown": "basic", ...}})`.
- **Separation.** `SeparationError` from `logistic_regression` or `stepwise` means a variable separates the classes perfectly: merge its bins.

## Reject inference

The accepts-only model learns only from the outcomes that the old policy let through. Each method returns rows or weights for a refit:

```python
import numpy as np
from kivi.datasets import make_applications
from kivi.reject_inference import fuzzy_augmentation, parceling, reweighting

apps = make_applications(n_applicants=5000, rng=0)
acc, rej = apps[apps["approved"]], apps[~apps["approved"]]
score_acc, score_rej = acc["incumbent_pd"], rej["incumbent_pd"]    # rises with risk

# Bands are quantiles of both samples pooled. A band with rejects but no accepts raises, and a
# hard cut-off on the same score leaves the top bands without accepts: use few bands, or a
# score on which accepts and rejects overlap, such as the new model's.
weights = reweighting(score_acc, score_rej, bins=3)                # one weight per accept
labels = parceling(score_acc, acc["target"], score_rej, bins=3, factor=1.5, rng=0)  # target, weight per reject
fuzzy = fuzzy_augmentation(score_rej, factor=1.5)                  # two rows per reject: target, weight
```

`factor` scales the accepts' bad rate up for the rejects, which is a judgment call. The weights make the standard errors of a refit too small; say so in the report.
