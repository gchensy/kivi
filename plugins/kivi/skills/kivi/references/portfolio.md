# Portfolio analysis, IFRS 9, capital and LGD

Guide pages: https://gchensy.github.io/kivi/en/user_guide/ with `vintage.html`, `lifetime.html`, `capital.html` and `lgd.html`.

## Loan panels, vintages and transition matrices

`make_loan_panel` has the columns `loan_id, cohort, month, month_on_book, term, amount, balance, status`. `status` is an ordered categorical: `current < 1-29 < 30-59 < 60-89 < 90+`. `vintage.delinquency_panel` builds the same kind of panel from instalment schedules and payments.

```python
import numpy as np
import pandas as pd
from kivi.datasets import make_loan_panel
from kivi.vintage import roll_rates, transition_matrix, vintage_table

panel = make_loan_panel(rng=0)

# Cumulative ever-90+ rate by cohort and month on book (NaN where a cohort has not got that far).
curve = vintage_table(panel["loan_id"], panel["cohort"], panel["month_on_book"], panel["status"] == "90+")

# Monthly transitions: pair each loan-month with the same loan's next month (never use a plain shift).
nxt = panel[["loan_id", "month_on_book", "status"]].assign(month_on_book=panel["month_on_book"] - 1)
pairs = panel.merge(nxt, on=["loan_id", "month_on_book"], suffixes=("", "_next"))
counts = transition_matrix(pairs["status"], pairs["status_next"])                 # counts
monthly = transition_matrix(pairs["status"], pairs["status_next"], normalize=True)  # rows sum to 1
rolls = roll_rates(pairs["status"], pairs["status_next"])
```

- **States of plain strings.** Pass `states=[...]` from best to worst. A sorted default would put `1-29` before `current`, and `roll_rates` requires the order.
- **Rating migrations.** `migration_test(before, after, grades=[...])` and `migration_bandwidth` apply to rating grades from best to worst.
- **One-year default rates.** `default_rate_table(loan, month, grade, defaulted)` gives the cohort default rates of each grade, as PD calibration needs them.

## Lifetime PD and IFRS 9 ECL

```python
from kivi.lifetime import (assign_stages, convert_pd, expected_credit_loss,
                           significant_increase, stage_table, transition_pd)

cumulative = transition_pd(monthly, horizons=36)    # state x horizon 1..36; last state (90+) absorbing
marginal = convert_pd(cumulative, kind="cumulative", to="marginal")   # ECL needs MARGINAL PDs

book = panel[(panel["month"] == panel["month"].max()) & (panel["balance"] > 0)].set_index("loan_id")
account_pd = marginal.loc[book["status"]].set_axis(book.index)        # one row per loan, one column per month
ead = book["balance"]                                                 # or a matrix of expected balances per month
defaulted = book["status"] == "90+"
rate = np.where(defaulted, 0.0, 0.01)       # monthly effective rate; a defaulted loan is measured undiscounted
twelve_month = expected_credit_loss(account_pd, 0.45, ead, rate=rate, horizon=12)
lifetime = expected_credit_loss(account_pd, 0.45, ead, rate=rate)     # all 36 months

# Staging: SICR test on PDs of the same horizon, plus the 30/90 days-past-due backstops.
pd12 = cumulative.loc[book["status"], 12].to_numpy()
origination_pd12 = np.full(len(book), cumulative.loc["current", 12])
sicr = significant_increase(pd12, origination_pd12, relative=2.0, absolute=0.01)  # policy thresholds
days_past_due = np.array([0, 15, 45, 75, 105])[book["status"].cat.codes]
stage = assign_stages(sicr, days_past_due, defaulted)                 # 1, 2, 3
allowance = np.where(stage == 1, twelve_month, lifetime)              # stage 1: 12-month ECL; 2 and 3: lifetime
print(stage_table(stage, book["balance"], allowance))  # total, exposure, exposure_share, expected_credit_loss, coverage
```

- **Marginal, not cumulative.** `expected_credit_loss` sums marginal PD × LGD × EAD × (1 + rate)^−t over periods 1, 2, …. Passing cumulative PDs overstates the ECL many times over.
- **Rate per period.** `rate` is per period (monthly here). `horizon=12` gives the 12-month ECL, and no `horizon` gives every column.
- **Other term structures.** `survival_table(duration, event, competing=..., entry=...)` (Kaplan–Meier or Aalen–Johansen) and `vintage_table` curves through `convert_pd` give term structures too.
- **Scenarios.** `conditional_matrix(monthly, correlation=..., factor=...)` shifts the matrix to an economic scenario: weight the ECL of each scenario. `matrix_correlation` and `matrix_factor` estimate its inputs.
- **Thresholds are policy.** The SICR thresholds `relative` and `absolute` are required arguments: state the values you assume.

## IRB capital (Basel CRE31, China 2023)

```python
from kivi.capital import capital_requirement, conditional_pd, vasicek_fit

k = capital_requirement([0.01, 0.05], 0.45, asset_class="other_retail")   # K as a share of EAD
rwa_share = k * 12.5
corp = capital_requirement(0.02, 0.45, asset_class="corporate", maturity=2.5, turnover=20.0)
stressed = conditional_pd(0.02, correlation=0.12, level=0.999)
```

- **Asset classes.** `asset_class` is one of `corporate`, `hvcre`, `mortgage`, `revolving` or `other_retail`.
- **SMEs.** `turnover` and `turnover_range` handle the SME adjustment; China uses `turnover_range=(3.0, 30.0)`.
- **Floors.** kivi applies no PD or LGD floors and no 1.06 scaling: apply the floors of your rules to the inputs.
- **Default-rate series.** `vasicek_fit(default_rates)` returns `(probability, correlation)` from a series of default rates.

## LGD and CCF

```python
from kivi.datasets import make_defaults, make_recoveries
from kivi.lgd import conversion_factor, lgd_table, workout_lgd

defaults = make_defaults(n_defaults=500, rng=0)
flows = make_recoveries(defaults, rng=0)            # loan_id, date, amount (+ recovery, - cost), kind
closed = defaults[defaults["closing_date"].notna()]
flows = flows[flows["loan_id"].isin(closed["loan_id"])]
realized = workout_lgd(closed["loan_id"], closed["default_date"], closed["ead"],
                       flows["loan_id"], flows["date"], flows["amount"],
                       rate=closed["discount_rate"].to_numpy())   # one row per loan: ead, recovery, cost, lgd
print(lgd_table(closed.set_index("loan_id")["segment"], realized["lgd"]))
```

- **Closed workouts only.** Realized LGDs come from closed workouts only, and a loan without flows gets an LGD of 1.
- **Cures** count as recoveries.
- **CCF.** `conversion_factor(ead, drawn, limit)` is NaN where limit ≤ drawn.
- **Models.** `fractional_regression(X, response)` models LGDs in [0, 1]. `calibration.backtest_table(groups, realized, estimated)` back-tests LGD or CCF estimates.
