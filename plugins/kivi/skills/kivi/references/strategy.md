# Strategy: cut-offs, profit and policy rules

Guide pages: https://gchensy.github.io/kivi/en/user_guide/ with `strategy.html` and `rules.html`.

Scores rise with risk, and a cut-off approves scores at or below it, ties included.

## Cut-offs

```python
import numpy as np
import pandas as pd
from kivi.datasets import make_applications
from kivi.strategy import confusion_table, cutoff_table, expected_loss, swap_set
from kivi.metrics import expected_maximum_profit

apps = make_applications(n_applicants=20000, rng=0)
book = apps[apps["approved"]]
probability, target = book["incumbent_pd"], book["target"]

table = cutoff_table(probability, target, cutoffs=[0.05, 0.08, 0.10, 0.15])
# approved, approval_rate, approved_event, approved_event_rate, rejected_event_share, rejected_non_event_share
amount = pd.Series(5000.0, index=book.index)
money = cutoff_table(
    probability, target, cutoffs=10,                        # 10 bands of the score
    loss=amount * 0.6 * target,                             # loss per applicant (only events lose)
    revenue=amount * 0.15 * (1 - target),                   # revenue per applicant
)                                                           # adds approved_loss, approved_revenue, profit
best = money["profit"].idxmax()                             # the cut-off with the largest profit
print(confusion_table(probability, target, cutoffs=[0.10]))  # decline = positive prediction
print(expected_maximum_profit(probability, target))        # emp, rejected_share
```

- `loss` and `revenue` are non-negative amounts per applicant. Costs such as funding or acquisition belong in `loss`.
- `swap_set(current, new, target, current_cutoff=..., new_cutoff=...)` gives four rows (approve/decline × approve/decline). A missing target is an unknown outcome.
- `expected_loss(probability, lgd, ead)` broadcasts, and `expected_loss_table(groups, probability, lgd, ead)` sums by grade.

## Policy rules

```python
from kivi.rules import apply_rules, rule_candidates, rule_set_table, rule_table

rules = pd.DataFrame({
    "high_debt": apps["debt_to_income"] > 0.6,
    "young": apps["age"] < 21,
}, index=apps.index)
print(rule_table(rules, apps["target"]))      # hits, hit_rate, unique_hits, known, event, event_rate, lift, recall, unique_event
print(rule_set_table(rules, apps["target"]))  # waterfall in column order: new_hits, ..., approved, approval_rate, ...

candidates = rule_candidates(apps[["age", "income", "debt_to_income", "inquiries"]], apps["target"],
                             min_hit_rate=0.01, min_lift=2.0)   # variable, operator, threshold, ...
flags = apply_rules(apps, candidates)                          # one boolean column per candidate rule
```

- A rule column holds booleans (or 0/1), True where the rule declines. Missing values raise, so decide with `fillna` first.
- A missing target is an unknown outcome: it counts in the hits but not in `known` or the rates. That is how a rule is evaluated on rejected applicants whose outcome is unknown.
