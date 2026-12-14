# Point-in-time features

Guide page: https://gchensy.github.io/kivi/en/user_guide/features.html

`window_features(events, observations, *, id, time, observation_time, ...)` aggregates each entity's events over windows that end at its observation time, such as the application date.

- **Point in time by default.** Windows are `[t − k, t)`: an event at or after the observation time counts in no window. A transaction extract taken later can therefore be passed whole, and nothing after the application leaks in.
- **Windows.** `"3M"` is three calendar months, `"90D"` is 90 days and `"all"` covers every event before the observation time. A pair is nested in the list: `windows=[("6M", "3M")]` is the period from six months to three months before. A top-level tuple such as `windows=("6M", "3M")` is two windows.
- **Time columns** must already be datetimes (`pd.to_datetime` first). Events and observations are both tz-naive, or both in one time zone.
- **Ids** are matched by equality, so `1` and `"1"` are different entities. Entities without events get counts of 0 and NaN means.

```python
import numpy as np
import pandas as pd
from kivi.datasets import make_applications, make_transactions
from kivi.features import FeatureSpec, window_features

apps = make_applications(n_applicants=2000, rng=0, include_risk=True)
apps["application_date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(apps.index % 365, unit="D")
apps["applicant_id"] = apps.index
events = make_transactions(apps, application_date="application_date", rng=0)
# columns: applicant_id, timestamp, amount, kind, merchant_category

features = window_features(
    events, apps,
    id="applicant_id", time="timestamp", observation_time="application_date",
    windows=["3M", "6M", "all"],
    aggregations={"amount": ["sum", "mean", "max", "days_since_first", "days_since_last"]},
    ratios=[("amount_sum_3m", "amount_sum_all")],
)
# Columns per window: events_3m, amount_sum_3m, amount_mean_3m, amount_max_3m,
# amount_days_since_first_3m, amount_days_since_last_3m, then 6m and all, then amount_sum_3m_over_all.
print(features.columns.tolist())
```

- **Result.** One row per observation, on the index of `observations`, ready for `pd.concat([apps, features], axis=1)`.
- **Aggregations:** `count`, `sum`, `mean`, `min`, `max`, `std`, `nunique`, `first`, `last`, `days_since_first` (tenure from earliest event) and `days_since_last`.
  - Missing values are left out of the aggregations of their column, while `events_{w}` counts rows.
  - An empty window gives 0 for `count`, `sum` and `nunique` and NaN for the others.
- **Event kinds.** To count events of one kind, filter the events first, or make a 0/1 column and `sum` it.
- **Ratios** name output columns, and they are NaN where the denominator is 0.
- **Events at the observation time.** `closed="right"` counts them: `(t − k, t]`. Use it only for events known at their own time, such as end-of-day balances.

## Monthly status panels

`panel_features(panel, observations, *, id, month, status, observation_time, windows=("6M", "12M"), bad="30-59")` uses the months before the observation month. `status` must be an ordered categorical. For each window it gives `months`, `bad_months`, `longest_bad_run`, `longest_good_run` and `worst_status`, and then `months_since_bad`.

## Saving the definitions

```python
spec = FeatureSpec(
    id="applicant_id", observation_time="application_date",
    events=[{"time": "timestamp", "windows": ["3M", "all"], "aggregations": {"amount": ["sum", "days_since_first"]}}],
    ratios=[("amount_sum_3m", "amount_sum_all")],
)
# Specs using "all" or "days_since_first" write format_version 2; others stay version 1.
again = FeatureSpec.from_json(spec.to_json()).compute(apps, events=events)
print(spec.format_version, spec.columns)
```

Then bin the features like any other variable (`fit_spec`, `profile_table`), with the same development and validation split.
