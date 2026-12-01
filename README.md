<div align="center">

<img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/kivi-mark.svg" width="88" alt="kivi logo">

# kivi

**Credit risk modeling with pandas**

A toolkit for the whole scorecard project:<br>
derive point-in-time features, screen and bin the variables, fit and scale the model, calibrate it, price the cut-offs, monitor and validate the model and provision for the loans it approves.

[![PyPI](https://img.shields.io/pypi/v/kivi?logo=pypi&logoColor=white&color=2f5bd3)](https://pypi.org/project/kivi/)
[![Downloads](https://img.shields.io/pypi/dm/kivi?color=0b7a70)](https://pypi.org/project/kivi/)
[![Documentation](https://github.com/gchensy/kivi/actions/workflows/docs.yml/badge.svg)](https://github.com/gchensy/kivi/actions/workflows/docs.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas 2.0+](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Docs: English | 中文](https://img.shields.io/badge/docs-English%20%7C%20%E4%B8%AD%E6%96%87-2f5bd3)](https://gchensy.github.io/kivi/)
[![License: MIT](https://img.shields.io/badge/license-MIT-0b7a70)](https://github.com/gchensy/kivi/blob/master/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/gchensy/kivi?style=social)](https://github.com/gchensy/kivi)

**English** · [简体中文](https://github.com/gchensy/kivi/blob/master/README.zh-CN.md)

[Documentation](https://gchensy.github.io/kivi/en/) ·
[Quickstart](https://gchensy.github.io/kivi/en/getting_started/quickstart.html) ·
[User guide](https://gchensy.github.io/kivi/en/user_guide/index.html) ·
[API](https://gchensy.github.io/kivi/en/api.html) ·
[Release notes](https://gchensy.github.io/kivi/en/release/index.html)

</div>

---

## ✨ Highlights

- 🏦 **Built for risk teams.** Covers a credit scorecard project end to end: features of transactions and repayment histories, variable profiles, classing, variable selection, reject inference, a logistic fit or expert weights from pairwise comparisons, scaling to points, evaluation, calibration on a master scale and to a long-run average default rate with its margin of conservatism, workout LGDs and CCFs, cut-offs priced by their expected loss and profit, policy rules, the search for new ones and their decision waterfall, deployment and monitoring by period, the one-year default rates and the validation tests that supervisors ask of PD, LGD and CCF models, the IRB capital requirement, plus delinquency panels built from repayment schedules, vintage and roll-rate analysis of the approved loans, survival curves with early repayments, and their IFRS 9 expected credit loss over economic scenarios, with transition matrices that move with the economy.
- 📐 **Fit once, reuse everywhere.** Bin edges, category groupings, WOE tables, master scales and cut-offs are fitted on the development sample and applied unchanged to later samples. `bin_edges` learns quantile or uniform edges, `chimerge_edges`, `tree_edges`, `ks_edges` and `monotonic_edges` also use the target, `optimal_edges` finds the bins with the largest information value that keep a minimum share and number of events in every bin and a required shape of the WOE, `chimerge_groups` merges categories with similar event rates, and `ordinal_groups` joins adjacent levels of an ordered categorical, such as bands of income, into the groups with the largest information value. The outer edges are infinite, so every future value still lands in a bin. `BinningSpec.summary` reviews the bins of every column in one table, with the IV, the WOE trend and the smallest bin, and `BinningSpec.replace_columns` puts a column fitted again with other settings, or with a grouping set by hand through `fit_spec(groups=)`, in place of the old one.
- ⏱️ **Point in time by construction.** `window_features` aggregates transactions and other events over windows of calendar months or days that end just before each observation time, such as an application date, and `panel_features` reads only the month-end repayment statuses before its month, so no later event leaks into a feature.
- 🔍 **Transparent results.** Tables return raw counts, smoothed shares and a contribution per bin, grade, cut-off or selection step, not just one number.
- 📏 **Uncertainty in view.** `roc_auc_interval` gives the DeLong confidence interval of an AUC and a Gini, `delong_test` tests whether two scores rank the same sample equally well, and `long_run_interval` gives the confidence interval of a long-run average default rate, whose upper bound sets the margin of conservatism for the general estimation error.
- 🏛️ **Validation as supervisors ask.** The tools of the ECB's instructions for reporting the validation of IRB models: `backtest_table` back-tests LGDs, ELBEs and CCFs with its t-tests, `generalized_auc` measures their ranking, `migration_bandwidth` and `migration_test` check the migrations between grades, and `concentration_test` the concentration of the grades, next to the Jeffreys test of each grade's PD on the one-year default rates that `default_rate_table` counts by the cohort approach, Spiegelhalter's test and the Brier decomposition.
- 💧 **LGD and EAD from the cash flows.** `workout_lgd` turns the recoveries and costs of each workout into its realized LGD at the discount rate of its default date, `conversion_factor` gives the realized CCF of each credit line, `lgd_table` averages LGDs per default with negative values floored at 0, `variance_edges` fits the bands of a driver to them, and `fractional_regression` models them, as the EBA's guidelines and China's 2023 rules define them.
- 💰 **Profit and policy rules.** `cutoff_table` adds up the revenue, the losses and the profit of the book that each cut-off approves, and `expected_maximum_profit` measures a credit score by the profit of its best cut-off, as the R package EMP and empulse compute it. `rule_table` gives the hits, event rates, lift and unique hits of each policy rule, `rule_set_table` the decision waterfall of a rule set, also where only the approved applicants have outcomes, and `rule_candidates` searches the numeric variables for thresholds that make risky rules, which `apply_rules` applies to any sample.
- 🧮 **Capital by the rulebook.** `capital_requirement` evaluates the IRB risk-weight functions of the Basel framework and of China's 2023 rules, with the SME adjustment, the multiplier for financial institutions and the maturity adjustment, and reproduces the 152 risk weights of Annex 5 of Basel II. `conditional_pd` and `vasicek_fit` work with the one-factor model behind them, and `most_prudent_pd` bounds the PDs of portfolios with few defaults.
- 💾 **Reproducible in production.** `FeatureSpec` saves the definitions of the window and repayment features, `fit_spec` bins a whole data frame, `BinningSpec` saves the edges and WOE tables, and `ScorecardSpec` the whole scorecard with its points, calibration and master scale, all as versioned JSON, so production computes, groups and scores new data exactly as development did. Scores are summed column by column, so identical applicants get identical scores on every computer.
- 🧩 **Nothing silently dropped.** Missing values, special codes such as `-1` and categories seen in only one sample get their own group, and a category that a fitted grouping or WOE table does not know raises an error unless you say where it belongs. A column with too few missing values for a WOE of their own sends them to a group that you name with `fit_spec(missing=)`.
- ⚖️ **Sample weights throughout.** Binning, WOE, PSI, the metrics, calibration, the validation tests, the model fits, the strategy and rule tables, the monitoring report and the IV by period, vintage and default rate tables, survival tables, LGD tables and the stage table take sample weights, and integer weights count like repeated rows: the same counts, rates and coefficients. Only quantile edges differ, because weighted quantiles do not interpolate.
- 🧊 **Honest smoothing.** Empty cells are replaced by `smoothing` (default 0.5) before normalizing, and the reported counts are never altered.
- 📊 **Charts from the tables.** `kivi.plotting` draws WOE, ROC, precision-recall, gains, score distribution, calibration, cut-off, profit, PSI, monitoring, vintage, survival, transition-matrix, decision-waterfall and LGD charts straight from the tables kivi returns, with matplotlib.
- 🐼 **Just pandas and NumPy at runtime.** matplotlib is needed only for the optional charts (`pip install "kivi[plot]"`). No Spark, no database drivers and no global random state in the core.
- 🧪 **Checked against reference libraries.** CI compares the re-implemented algorithms, such as the decision-tree splits, the isotonic and Platt calibrations, the logistic fits, the DeLong variance, the t-tests and Somers' D of the validation tests, the survival curves, the quantiles and integrals of the capital functions, the robust standard errors of the fractional logit and quasi moment matching, with scikit-learn, SciPy and statsmodels, and the expected maximum profit and the optimal binning with values computed by empulse and optbinning.
- 🌏 **Bilingual, tested docs.** Every example in the English and Chinese manuals runs in CI.

## 📊 Gallery

<table>
  <tr>
    <td colspan="2" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/features.html#features-of-synthetic-transactions"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-features.svg" alt="Share and event rate per band of the number of cash withdrawals in the last three months and in the three months before"></a>
      <br><b>Time-window features</b>: share and event rate per band of the cash withdrawals in the last three months and in the three months before, derived from transactions with a <code>FeatureSpec</code>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/woe_iv.html#charting-woe"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-woe.svg" alt="WOE chart for age"></a>
      <br><b>WOE chart</b>: share of customers, event rate and WOE per bin.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/risk_workflow.html"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-iv.svg" alt="Variables ranked by information value"></a>
      <br><b>Variable screening</b>: IV ranking with the usual reading bands; <code>duration</code> is a leak.
    </td>
  </tr>
  <tr>
    <td colspan="2" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/psi.html#monitoring-over-time"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-psi.svg" alt="PSI by month with thresholds"></a>
      <br><b>Monitoring</b>: PSI per period against the development sample, with the 0.1 and 0.25 thresholds and sample sizes.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/metrics.html#gains-table"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-gains.svg" alt="Event rate per score band and the gains curve"></a>
      <br><b>Gains</b>: event rate and lift per score band, and the share of events captured.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/vintage.html#vintage-curves"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-vintage.svg" alt="Cumulative bad rate by month on book for several cohorts"></a>
      <br><b>Vintage curves</b>: cumulative 90+ bad rate of each origination cohort.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/strategy.html#swap-sets"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-strategy.svg" alt="Bad rate of the approved book against the approval rate for a current and a new score"></a>
      <br><b>Cut-off strategy</b>: the bad rate of the approved book at each approval rate, for a current and a new score.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/reject_inference.html#sensitivity-to-the-factor"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-reject.svg" alt="Inferred bad rate and refitted PD of the rejected applicants for several factors"></a>
      <br><b>Reject inference</b>: the inferred bad rate and the refitted PD of the declined applicants for each <code>factor</code>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/monitoring.html#a-monitoring-report"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-monitoring.svg" alt="Population, known outcomes, Gini and PSI of a score by month"></a>
      <br><b>Model monitoring</b>: population, known outcomes, Gini and PSI of the score in every month.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/lifetime.html#term-structures-from-vintage-curves"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-lifetime.svg" alt="Cumulative PD by month on book for each cohort and pooled"></a>
      <br><b>Lifetime PD</b>: the cumulative PD of each cohort and the pooled term structure used for the expected credit loss.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/capital.html#asset-classes"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-capital.svg" alt="Risk weight against the PD for each asset class"></a>
      <br><b>Regulatory capital</b>: the IRB risk weight of each asset class against the PD.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/lifetime.html#early-repayment-as-a-competing-risk"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-survival.svg" alt="Cumulative PD with early repayments as a competing risk and as censored"></a>
      <br><b>Survival curves</b>: the cumulative incidence of default against 1 − Kaplan–Meier, which overstates it when repaid loans count as censored.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/lgd.html#lgd-tables"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-lgd.svg" alt="Distribution of realized LGDs by segment"></a>
      <br><b>Realized LGDs</b>: the bimodal LGDs of closed workouts, cures near 0 and liquidations of unsecured loans near 1.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/lgd.html#lgd-tables"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-lgd-ltv.svg" alt="Mean LGD of secured loans by loan-to-value band"></a>
      <br><b>LGD drivers</b>: the mean LGD of secured loans by loan-to-value band, from <code>lgd_table</code>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/rules.html#decision-waterfall"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-rules.svg" alt="Applicants declined by each policy rule and the event rate of the approved book"></a>
      <br><b>Policy rules</b>: the decision waterfall of four rules, the applicants each one adds to the declines and the event rate of the book they leave.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/strategy.html#revenue-and-profit"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-profit.svg" alt="Revenue, expected loss and profit of the approved book by cut-off"></a>
      <br><b>Profit by cut-off</b>: revenue, expected loss and profit of the approved book, highest near the break-even PD.
    </td>
  </tr>
</table>

## 🧭 How it works

Every step is defined or fitted on the development sample and applied unchanged to later samples:

| Step | Modules | Main functions |
| --- | --- | --- |
| Derive features | `kivi.features` | `window_features`, `panel_features`, `FeatureSpec` |
| Profile the candidates | `kivi.univariate` | `profile_table` |
| Bin and encode | `kivi.binning`, `kivi.woe` | `bin_edges`, `monotonic_edges`, `optimal_edges`, `chimerge_groups`, `ordinal_groups`, `woe_table`, `woe_trend`, `woe_transform` |
| Select and fit | `kivi.selection`, `kivi.reject_inference` | `vif_filter`, `selection_path`, `stepwise`, `logistic_regression`, `fuzzy_augmentation` |
| Scale and evaluate | `kivi.scorecard`, `kivi.metrics` | `points_table`, `roc_auc`, `roc_auc_interval`, `gains_table`, `expected_maximum_profit` |
| Calibrate | `kivi.calibration` | `master_scale`, `assign_grades`, `jeffreys_test`, `central_tendency_shift`, `long_run_interval` |
| Estimate LGD and EAD | `kivi.lgd`, `kivi.binning` | `workout_lgd`, `conversion_factor`, `variance_edges`, `lgd_table`, `fractional_regression` |
| Decide | `kivi.strategy`, `kivi.rules` | `cutoff_table`, `confusion_table`, `swap_set`, `expected_loss_table`, `rule_candidates`, `apply_rules`, `rule_table`, `rule_set_table` |
| Deploy and monitor | `kivi.spec`, `kivi.scorecard`, `kivi.monitoring`, `kivi.stability` | `fit_spec`, `ScorecardSpec`, `monitoring_table`, `stability_table`, `information_table`, `csi_table` |
| Validate | `kivi.calibration`, `kivi.metrics`, `kivi.vintage` | `default_rate_table`, `backtest_table`, `generalized_auc`, `migration_test`, `concentration_test` |
| Hold capital | `kivi.capital` | `capital_requirement`, `conditional_pd`, `vasicek_fit`, `most_prudent_pd` |
| Follow the loans | `kivi.vintage`, `kivi.lifetime` | `delinquency_panel`, `vintage_table`, `survival_table`, `transition_pd`, `conditional_matrix`, `expected_credit_loss`, `assign_stages` |
| Draw the results | `kivi.plotting` | `woe_chart`, `roc_chart`, `precision_recall_chart`, `gains_chart`, `profit_chart`, `monitoring_chart`, `vintage_chart`, `survival_chart` |

The first steps show the pattern: define the features once and compute them for every sample, fit the bin edges once and cut every sample with them, then measure.

<p align="center">
  <img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/kivi-workflow.svg" width="820" alt="Define features once with FeatureSpec and compute them for every sample, fit edges once with bin_edges, cut every sample with pandas.cut, then measure with woe_table and psi_table">
</p>

## 📦 Installation

```bash
pip install kivi
```

Requires Python 3.11+, NumPy 1.24+ and pandas 2.0+. For the latest development version, use `pip install "git+https://github.com/gchensy/kivi"`.

The charts of `kivi.plotting` also need matplotlib 3.7+: install them with `pip install "kivi[plot]"`.

> **Upgrading from 0.2.x?** The API changed in 0.3. Read the [migration guide](https://gchensy.github.io/kivi/en/release/migration.html) before upgrading existing code.

## 🚀 Quickstart

```python
import pandas as pd
from kivi.binning import bin_edges
from kivi.datasets import load_bank
from kivi.stability import psi_table
from kivi.woe import woe_table

data = load_bank()                              # 4,521 bank marketing customers
reference, current = data.iloc[:3000], data.iloc[3000:]

edges = bin_edges(reference["age"], bins=5)     # 1. fit once on the reference
before = pd.cut(reference["age"], edges)        # 2. cut every sample
after = pd.cut(current["age"], edges)

evidence = woe_table(before, reference["target"])  # 3. measure
stability = psi_table(before, after)

print(evidence[["event", "non_event", "woe", "iv"]].round(3))
print(f"IV = {evidence['iv'].sum():.3f}, PSI = {stability['psi'].sum():.4f}")
```

```text
              event  non_event    woe     iv
bin
(-inf, 32.0]     90        612  0.114  0.003
(32.0, 36.0]     55        475 -0.125  0.003
(36.0, 42.0]     58        529 -0.180  0.006
(42.0, 51.0]     71        569 -0.050  0.001
(51.0, inf]      74        467  0.189  0.007
IV = 0.019, PSI = 0.0024
```

Categorical columns skip the edges; pass their labels as they are, or group them first with `category_groups`, `chimerge_groups` or, for ordered levels, `ordinal_groups`:

```python
jobs = woe_table(reference["job"], reference["target"])
print(f"IV(job) = {jobs['iv'].sum():.3f}")      # IV(job) = 0.137
```

## 🧰 API at a glance

| Function | What it does |
| --- | --- |
| [`kivi.features.window_features`](https://gchensy.github.io/kivi/en/api/features.html#kivi.features.window_features) | Aggregate transactions and other events over windows of months or days that end just before each observation time, point in time: counts, sums, means, extremes, distinct values, days since the last event and ratios |
| [`kivi.features.panel_features`](https://gchensy.github.io/kivi/en/api/features.html#kivi.features.panel_features) | Summarize monthly repayment statuses before an observation time: months covered, bad months, longest bad and good runs, worst status and months since the last bad month |
| [`kivi.features.FeatureSpec`](https://gchensy.github.io/kivi/en/api/features.html#kivi.features.FeatureSpec) | Definitions of window and repayment features, computed again on any sample and saved as versioned JSON |
| [`kivi.univariate.profile_table`](https://gchensy.github.io/kivi/en/api/univariate.html#kivi.univariate.profile_table) | One row per candidate: missing values, distribution and shape, event rates, the IV and chi-squared test of a quick binning, and the Gini and KS of numeric values |
| [`kivi.binning.bin_edges`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.bin_edges) | Fit quantile or uniform edges on a reference sample, with infinite outer edges |
| [`kivi.binning.cut`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.cut) | Assign values to bins, with a separate group for each special value such as `-1` |
| [`kivi.binning.chimerge_edges`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.chimerge_edges) | Merge fine quantile bins with ChiMerge until neighbours differ significantly, with a minimum share per bin |
| [`kivi.binning.tree_edges`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.tree_edges) | Decision-tree splits by entropy or Gini, with a minimum share per bin |
| [`kivi.binning.ks_edges`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.ks_edges) | Best-KS splits where the cumulative shares of events and non-events differ most, with a minimum share per bin |
| [`kivi.binning.monotonic_edges`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.monotonic_edges) | Merge fine quantile bins until the WOE is monotonic, with a minimum share per bin |
| [`kivi.binning.optimal_edges`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.optimal_edges) | The merge of fine quantile bins with the largest IV, found exactly, under a minimum share and a minimum number of events and non-events per bin and an increasing, decreasing, U-shaped or inverted-U WOE |
| [`kivi.binning.variance_edges`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.variance_edges) | The bins of a driver that best separate the means of a continuous response, such as a realized LGD or CCF: the exact minimum of the sum of squares within the bins, under a minimum share per bin and a trend of the means |
| [`kivi.binning.category_groups`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.category_groups), [`kivi.binning.chimerge_groups`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.chimerge_groups), [`kivi.binning.ordinal_groups`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.ordinal_groups), [`kivi.binning.group_categories`](https://gchensy.github.io/kivi/en/api/binning.html#kivi.binning.group_categories) | Group the categories of a categorical variable: pool the rare ones, merge those with similar event rates or join adjacent levels of an ordered categorical, then apply the grouping to every sample |
| [`kivi.woe.woe_table`](https://gchensy.github.io/kivi/en/api/woe.html#kivi.woe.woe_table) | Counts, shares, WOE and IV for every group |
| [`kivi.woe.woe_transform`](https://gchensy.github.io/kivi/en/api/woe.html#kivi.woe.woe_transform) | Replace each group with its development WOE, with an explicit policy for unseen groups |
| [`kivi.woe.woe_trend`](https://gchensy.github.io/kivi/en/api/woe.html#kivi.woe.woe_trend) | Name the shape of the WOE over the bins of a numeric variable: increasing, decreasing, U-shaped, inverted U, irregular or flat |
| [`kivi.woe.woe`](https://gchensy.github.io/kivi/en/api/woe.html#kivi.woe.woe), [`kivi.woe.iv`](https://gchensy.github.io/kivi/en/api/woe.html#kivi.woe.iv), [`kivi.stability.psi`](https://gchensy.github.io/kivi/en/api/stability.html#kivi.stability.psi) | WOE, IV and PSI from counts that are already aggregated |
| [`kivi.selection.correlation_filter`](https://gchensy.github.io/kivi/en/api/selection.html#kivi.selection.correlation_filter), [`kivi.selection.vif`](https://gchensy.github.io/kivi/en/api/selection.html#kivi.selection.vif), [`kivi.selection.vif_filter`](https://gchensy.github.io/kivi/en/api/selection.html#kivi.selection.vif_filter) | Drop correlated variables by IV, with Pearson or Spearman correlation, compute variance inflation factors and drop the largest until none exceeds a threshold |
| [`kivi.selection.logistic_regression`](https://gchensy.github.io/kivi/en/api/selection.html#kivi.selection.logistic_regression), [`kivi.selection.stepwise`](https://gchensy.github.io/kivi/en/api/selection.html#kivi.selection.stepwise) | NumPy logistic regression, and stepwise selection that keeps every coefficient positive and can force variables into every model and cap their number, with frequency weights |
| [`kivi.selection.selection_path`](https://gchensy.github.io/kivi/en/api/selection.html#kivi.selection.selection_path) | The models of the first 1, 2, 3 and more variables of an order, such as by IV, with the AUC, Gini, KS, largest p-value and smallest coefficient of each, also on a validation sample |
| [`kivi.reject_inference.fuzzy_augmentation`](https://gchensy.github.io/kivi/en/api/reject_inference.html#kivi.reject_inference.fuzzy_augmentation), [`kivi.reject_inference.parceling`](https://gchensy.github.io/kivi/en/api/reject_inference.html#kivi.reject_inference.parceling), [`kivi.reject_inference.reweighting`](https://gchensy.github.io/kivi/en/api/reject_inference.html#kivi.reject_inference.reweighting) | Infer the outcomes of declined applicants, as weighted rows or as weights of the approved ones |
| [`kivi.scorecard.score_scaling`](https://gchensy.github.io/kivi/en/api/scorecard.html#kivi.scorecard.score_scaling), [`kivi.scorecard.pd_to_score`](https://gchensy.github.io/kivi/en/api/scorecard.html#kivi.scorecard.pd_to_score), [`kivi.scorecard.score_to_pd`](https://gchensy.github.io/kivi/en/api/scorecard.html#kivi.scorecard.score_to_pd) | PDO scaling factor and offset, and conversion between PD and score |
| [`kivi.scorecard.points_table`](https://gchensy.github.io/kivi/en/api/scorecard.html#kivi.scorecard.points_table), [`kivi.scorecard.woe_to_points`](https://gchensy.github.io/kivi/en/api/scorecard.html#kivi.scorecard.woe_to_points), [`kivi.scorecard.reason_codes`](https://gchensy.github.io/kivi/en/api/scorecard.html#kivi.scorecard.reason_codes) | Points per group with PDO scaling, scores for new data, and reason codes |
| [`kivi.scorecard.ScorecardSpec`](https://gchensy.github.io/kivi/en/api/scorecard.html#kivi.scorecard.ScorecardSpec) | A whole scorecard for production: the binning, the points of every group, the scaling and optionally a calibration and a master scale, which scores, calibrates, grades and explains any sample, adds the points column by column and saves itself as versioned JSON |
| [`kivi.expert.ahp_weights`](https://gchensy.github.io/kivi/en/api/expert.html#kivi.expert.ahp_weights), [`kivi.expert.ahp_consistency`](https://gchensy.github.io/kivi/en/api/expert.html#kivi.expert.ahp_consistency) | Factor weights of an expert scorecard from a pairwise comparison matrix, by the principal eigenvector or the geometric means of the rows, and the consistency ratio of the judgments |
| [`kivi.expert.combine_weights`](https://gchensy.github.io/kivi/en/api/expert.html#kivi.expert.combine_weights) | Global weights of sub-factors: the weight of each factor times the weights of its sub-factors |
| [`kivi.metrics.roc_auc`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.roc_auc), [`kivi.metrics.gini`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.gini), [`kivi.metrics.ks`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.ks), [`kivi.metrics.brier_score`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.brier_score) | AUC, Gini, KS and Brier score of a score or PD against a binary target |
| [`kivi.metrics.gains_table`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.gains_table) | Gains and lift by score band, with cumulative capture and KS |
| [`kivi.metrics.roc_table`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.roc_table), [`kivi.metrics.roc_auc_interval`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.roc_auc_interval), [`kivi.metrics.delong_test`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.delong_test) | The ROC curve with one row per threshold, the DeLong confidence interval of an AUC and a Gini, and the DeLong test of two scores |
| [`kivi.metrics.generalized_auc`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.generalized_auc) | The generalized AUC and Somers' D of estimated against realized segments, such as the grades and realized LGDs of an LGD model, with their standard errors |
| [`kivi.metrics.expected_maximum_profit`](https://gchensy.github.io/kivi/en/api/metrics.html#kivi.metrics.expected_maximum_profit) | Expected maximum profit (EMP) of a credit score: the profit per applicant of its best cut-off, averaged over an uncertain loss of default, and the share of applicants that cut-off rejects |
| [`kivi.calibration.master_scale`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.master_scale), [`kivi.calibration.fit_grade_pd`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.fit_grade_pd), [`kivi.calibration.assign_grades`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.assign_grades) | Build a master scale from the PD of each grade or fit it to default rates, and give each PD its grade |
| [`kivi.calibration.calibration_table`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.calibration_table), [`kivi.calibration.binomial_test`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.binomial_test), [`kivi.calibration.jeffreys_test`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.jeffreys_test), [`kivi.calibration.hosmer_lemeshow`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.hosmer_lemeshow) | Event rate against predicted PD per grade, with binomial, Jeffreys and Hosmer-Lemeshow tests |
| [`kivi.calibration.spiegelhalter_test`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.spiegelhalter_test), [`kivi.calibration.brier_decomposition`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.brier_decomposition) | Spiegelhalter's test of the PDs of single observations, and the Brier score split into reliability, resolution and uncertainty |
| [`kivi.calibration.backtest_table`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.backtest_table) | Back-test continuous estimates, such as LGDs, ELBEs and CCFs, against their realized values per grade with the t-tests of the ECB |
| [`kivi.calibration.prior_correction`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.prior_correction), [`kivi.calibration.corrected_intercept`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.corrected_intercept) | Correct PDs and the intercept of a model for an oversampled sample |
| [`kivi.calibration.herfindahl_index`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.herfindahl_index), [`kivi.calibration.concentration_test`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.concentration_test) | Concentration of the grades: the Herfindahl-Hirschman index, and the HI of the ECB with its test against the initial validation |
| [`kivi.calibration.platt_fit`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.platt_fit), [`kivi.calibration.platt_predict`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.platt_predict), [`kivi.calibration.isotonic_fit`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.isotonic_fit), [`kivi.calibration.isotonic_predict`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.isotonic_predict) | Recalibrate a score to probabilities with Platt scaling or isotonic regression |
| [`kivi.calibration.central_tendency_shift`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.central_tendency_shift), [`kivi.calibration.quasi_moment_fit`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.quasi_moment_fit) | Calibrate PDs to a central tendency, such as the long-run average default rate: shift their log odds, or fit a logistic PD curve to the central tendency and an accuracy ratio by quasi moment matching |
| [`kivi.calibration.long_run_interval`](https://gchensy.github.io/kivi/en/api/calibration.html#kivi.calibration.long_run_interval) | The long-run average default rate of each grade with its standard error and confidence interval, whose upper bound sets the margin of conservatism for the general estimation error |
| [`kivi.lgd.workout_lgd`](https://gchensy.github.io/kivi/en/api/lgd.html#kivi.lgd.workout_lgd) | Realized LGD of each defaulted loan from the cash flows of its workout, discounted to default at a rate per loan, with costs before default compounded and nothing clipped |
| [`kivi.lgd.conversion_factor`](https://gchensy.github.io/kivi/en/api/lgd.html#kivi.lgd.conversion_factor) | Realized CCF of each credit line from its limit and drawn amount at the reference date, NaN for fully drawn lines |
| [`kivi.lgd.lgd_table`](https://gchensy.github.io/kivi/en/api/lgd.html#kivi.lgd.lgd_table), [`kivi.lgd.fractional_regression`](https://gchensy.github.io/kivi/en/api/lgd.html#kivi.lgd.fractional_regression) | LGDs by group with negative values floored at 0, as the regulations average them, and the fractional logit of a response between 0 and 1 with robust standard errors |
| [`kivi.strategy.cutoff_table`](https://gchensy.github.io/kivi/en/api/strategy.html#kivi.strategy.cutoff_table), [`kivi.strategy.swap_set`](https://gchensy.github.io/kivi/en/api/strategy.html#kivi.strategy.swap_set), [`kivi.strategy.confusion_table`](https://gchensy.github.io/kivi/en/api/strategy.html#kivi.strategy.confusion_table) | Approval and bad rates of each cut-off, with the revenue, losses and profit of its approved book, its confusion matrix, precision, recall and F1, and the swap set between a current and a new score |
| [`kivi.strategy.expected_loss`](https://gchensy.github.io/kivi/en/api/strategy.html#kivi.strategy.expected_loss), [`kivi.strategy.expected_loss_table`](https://gchensy.github.io/kivi/en/api/strategy.html#kivi.strategy.expected_loss_table) | Expected loss, PD × LGD × EAD, of each exposure and by grade |
| [`kivi.rules.rule_candidates`](https://gchensy.github.io/kivi/en/api/rules.html#kivi.rules.rule_candidates) | Search the numeric variables for single-threshold policy rules, from decision-tree or Best-KS cut points, with the hits, event rate and lift of each |
| [`kivi.rules.apply_rules`](https://gchensy.github.io/kivi/en/api/rules.html#kivi.rules.apply_rules) | Turn threshold rules, such as the chosen candidates, into the rule columns of any sample, with missing values and special codes hitting no rule |
| [`kivi.rules.rule_table`](https://gchensy.github.io/kivi/en/api/rules.html#kivi.rules.rule_table), [`kivi.rules.rule_set_table`](https://gchensy.github.io/kivi/en/api/rules.html#kivi.rules.rule_set_table) | Hits, event rates, lift, recall and unique hits of each policy rule, and the decision waterfall of a rule set with the book it leaves approved |
| [`kivi.spec.fit_spec`](https://gchensy.github.io/kivi/en/api/spec.html#kivi.spec.fit_spec), [`kivi.spec.BinningSpec`](https://gchensy.github.io/kivi/en/api/spec.html#kivi.spec.BinningSpec) | Bin and WOE-encode a whole data frame, with the special codes of categorical columns and a chosen group for missing values, review the bins of every column in one table, fit columns again or group their categories by hand, and save the specification as versioned JSON |
| [`kivi.stability.psi_table`](https://gchensy.github.io/kivi/en/api/stability.html#kivi.stability.psi_table) | Per-group PSI contributions between two samples |
| [`kivi.stability.csi_table`](https://gchensy.github.io/kivi/en/api/stability.html#kivi.stability.csi_table) | Characteristic stability index: how much each variable's shift moves the average score |
| [`kivi.monitoring.monitoring_table`](https://gchensy.github.io/kivi/en/api/monitoring.html#kivi.monitoring.monitoring_table), [`kivi.monitoring.stability_table`](https://gchensy.github.io/kivi/en/api/monitoring.html#kivi.monitoring.stability_table), [`kivi.monitoring.information_table`](https://gchensy.github.io/kivi/en/api/monitoring.html#kivi.monitoring.information_table) | One row per period with the population, the known outcomes, AUC, Gini, KS and the PSI of the score, and the PSI and the IV of every variable by period |
| [`kivi.capital.asset_correlation`](https://gchensy.github.io/kivi/en/api/capital.html#kivi.capital.asset_correlation), [`kivi.capital.capital_requirement`](https://gchensy.github.io/kivi/en/api/capital.html#kivi.capital.capital_requirement) | The IRB capital requirement of the Basel framework and of China's 2023 rules for corporate, HVCRE, mortgage, revolving and other retail exposures, with the SME, financial-institution and maturity adjustments |
| [`kivi.capital.conditional_pd`](https://gchensy.github.io/kivi/en/api/capital.html#kivi.capital.conditional_pd), [`kivi.capital.systematic_factor`](https://gchensy.github.io/kivi/en/api/capital.html#kivi.capital.systematic_factor), [`kivi.capital.vasicek_fit`](https://gchensy.github.io/kivi/en/api/capital.html#kivi.capital.vasicek_fit) | The Vasicek one-factor model: the PD in a scenario of the economy, the factor that a default rate implies, and the long-run PD and asset correlation of a series of default rates |
| [`kivi.capital.most_prudent_pd`](https://gchensy.github.io/kivi/en/api/capital.html#kivi.capital.most_prudent_pd) | Most prudent upper bounds of Pluto and Tasche for the PDs of a portfolio with few or no defaults, with independent or correlated defaults |
| [`kivi.vintage.delinquency_panel`](https://gchensy.github.io/kivi/en/api/vintage.html#kivi.vintage.delinquency_panel) | Monthly delinquency panel from instalment schedules and payments: days past due, status, and the overdue and outstanding amounts |
| [`kivi.vintage.vintage_table`](https://gchensy.github.io/kivi/en/api/vintage.html#kivi.vintage.vintage_table) | Cumulative bad rate of each origination cohort by month on book |
| [`kivi.vintage.default_rate_table`](https://gchensy.github.io/kivi/en/api/vintage.html#kivi.vintage.default_rate_table) | One-year default rate of each grade by the cohort approach, for each start month, with the loans that left during the year and the mean PD of each cohort |
| [`kivi.vintage.transition_matrix`](https://gchensy.github.io/kivi/en/api/vintage.html#kivi.vintage.transition_matrix), [`kivi.vintage.roll_rates`](https://gchensy.github.io/kivi/en/api/vintage.html#kivi.vintage.roll_rates) | Movements between delinquency buckets and the forward roll rate of each bucket |
| [`kivi.vintage.migration_bandwidth`](https://gchensy.github.io/kivi/en/api/vintage.html#kivi.vintage.migration_bandwidth), [`kivi.vintage.migration_test`](https://gchensy.github.io/kivi/en/api/vintage.html#kivi.vintage.migration_test) | Migrations between rating grades: the upper and lower matrix weighted bandwidth and a z test of every off-diagonal cell, as the ECB asks |
| [`kivi.lifetime.convert_pd`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.convert_pd), [`kivi.lifetime.transition_pd`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.transition_pd) | Convert PD term structures between cumulative, marginal and conditional PDs, and project them from a transition matrix |
| [`kivi.lifetime.conditional_matrix`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.conditional_matrix), [`kivi.lifetime.matrix_factor`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.matrix_factor), [`kivi.lifetime.matrix_correlation`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.matrix_correlation) | The one-factor model of transition matrices of Belkin, Suchower and Forest: shift a whole matrix to the economy of a scenario, and estimate the factor of each period and the asset correlation from the observed movements |
| [`kivi.lifetime.survival_table`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.survival_table) | Kaplan–Meier and Aalen–Johansen term structures from loans that are censored, repaid early or observed from some age on, with the loans at risk and the hazard of each period |
| [`kivi.lifetime.expected_credit_loss`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.expected_credit_loss), [`kivi.lifetime.significant_increase`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.significant_increase), [`kivi.lifetime.assign_stages`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.assign_stages), [`kivi.lifetime.stage_table`](https://gchensy.github.io/kivi/en/api/lifetime.html#kivi.lifetime.stage_table) | IFRS 9: 12-month and lifetime expected credit loss, significant increase in credit risk, stages 1 to 3 and the loss allowance by stage |
| [`kivi.plotting.woe_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.woe_chart), [`kivi.plotting.psi_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.psi_chart), [`kivi.plotting.correlation_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.correlation_chart) | Charts of the variables: WOE and event rate per bin, reference and current shares, and a correlation heatmap |
| [`kivi.plotting.roc_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.roc_chart), [`kivi.plotting.precision_recall_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.precision_recall_chart), [`kivi.plotting.gains_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.gains_chart), [`kivi.plotting.distribution_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.distribution_chart), [`kivi.plotting.calibration_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.calibration_chart), [`kivi.plotting.cutoff_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.cutoff_chart), [`kivi.plotting.monitoring_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.monitoring_chart), [`kivi.plotting.vintage_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.vintage_chart) | Charts of a score and a portfolio: ROC, precision-recall and gains curves with the KS, the shares of events and non-events per band, calibration, cut-offs, monitoring by period and vintage curves |
| [`kivi.plotting.survival_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.survival_chart), [`kivi.plotting.transition_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.transition_chart), [`kivi.plotting.rule_set_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.rule_set_chart), [`kivi.plotting.profit_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.profit_chart), [`kivi.plotting.lgd_chart`](https://gchensy.github.io/kivi/en/api/plotting.html#kivi.plotting.lgd_chart) | Charts of the loans and the decisions: survival curves with competing risks, transition matrices as heatmaps, the decision waterfall of a rule set, the profit of each cut-off and the mean, zero and full losses of LGDs by group |
| [`kivi.datasets.load_bank`](https://gchensy.github.io/kivi/en/api/datasets.html#kivi.datasets.load_bank), [`kivi.datasets.make_loan_panel`](https://gchensy.github.io/kivi/en/api/datasets.html#kivi.datasets.make_loan_panel), [`kivi.datasets.make_applications`](https://gchensy.github.io/kivi/en/api/datasets.html#kivi.datasets.make_applications), [`kivi.datasets.make_transactions`](https://gchensy.github.io/kivi/en/api/datasets.html#kivi.datasets.make_transactions), [`kivi.datasets.make_defaults`](https://gchensy.github.io/kivi/en/api/datasets.html#kivi.datasets.make_defaults), [`kivi.datasets.make_recoveries`](https://gchensy.github.io/kivi/en/api/datasets.html#kivi.datasets.make_recoveries) | The bundled bank marketing data, and seeded synthetic loan panels, loan applications, the account transactions before each application, and defaulted loans with the cash flows of their workouts |

## 📚 Documentation

| | English | 中文 |
| --- | --- | --- |
| Quickstart | [Read](https://gchensy.github.io/kivi/en/getting_started/quickstart.html) | [阅读](https://gchensy.github.io/kivi/zh/getting_started/quickstart.html) |
| Tutorial: a credit scorecard project in eleven chapters | [Read](https://gchensy.github.io/kivi/en/tutorial/index.html) | [阅读](https://gchensy.github.io/kivi/zh/tutorial/index.html) |
| Risk modeling workflow | [Read](https://gchensy.github.io/kivi/en/user_guide/risk_workflow.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/risk_workflow.html) |
| Time-window features | [Read](https://gchensy.github.io/kivi/en/user_guide/features.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/features.html) |
| Univariate profile | [Read](https://gchensy.github.io/kivi/en/user_guide/univariate.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/univariate.html) |
| Binning | [Read](https://gchensy.github.io/kivi/en/user_guide/binning.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/binning.html) |
| WOE and IV | [Read](https://gchensy.github.io/kivi/en/user_guide/woe_iv.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/woe_iv.html) |
| Variable selection | [Read](https://gchensy.github.io/kivi/en/user_guide/selection.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/selection.html) |
| Reject inference | [Read](https://gchensy.github.io/kivi/en/user_guide/reject_inference.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/reject_inference.html) |
| Scorecard | [Read](https://gchensy.github.io/kivi/en/user_guide/scorecard.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/scorecard.html) |
| Expert scorecards | [Read](https://gchensy.github.io/kivi/en/user_guide/expert.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/expert.html) |
| Model performance | [Read](https://gchensy.github.io/kivi/en/user_guide/metrics.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/metrics.html) |
| Calibration | [Read](https://gchensy.github.io/kivi/en/user_guide/calibration.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/calibration.html) |
| LGD and EAD | [Read](https://gchensy.github.io/kivi/en/user_guide/lgd.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/lgd.html) |
| Credit strategy | [Read](https://gchensy.github.io/kivi/en/user_guide/strategy.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/strategy.html) |
| Policy rules | [Read](https://gchensy.github.io/kivi/en/user_guide/rules.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/rules.html) |
| Binning specifications | [Read](https://gchensy.github.io/kivi/en/user_guide/spec.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/spec.html) |
| PSI | [Read](https://gchensy.github.io/kivi/en/user_guide/psi.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/psi.html) |
| Model monitoring | [Read](https://gchensy.github.io/kivi/en/user_guide/monitoring.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/monitoring.html) |
| Model validation | [Read](https://gchensy.github.io/kivi/en/user_guide/validation.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/validation.html) |
| Regulatory capital | [Read](https://gchensy.github.io/kivi/en/user_guide/capital.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/capital.html) |
| Vintage and roll-rate analysis | [Read](https://gchensy.github.io/kivi/en/user_guide/vintage.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/vintage.html) |
| Lifetime PD and expected credit loss | [Read](https://gchensy.github.io/kivi/en/user_guide/lifetime.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/lifetime.html) |
| Charts | [Read](https://gchensy.github.io/kivi/en/user_guide/plotting.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/plotting.html) |
| Example data | [Read](https://gchensy.github.io/kivi/en/user_guide/datasets.html) | [阅读](https://gchensy.github.io/kivi/zh/user_guide/datasets.html) |
| Conventions | [Read](https://gchensy.github.io/kivi/en/api/conventions.html) | [阅读](https://gchensy.github.io/kivi/zh/api/conventions.html) |
| Compatibility | [Read](https://gchensy.github.io/kivi/en/api/compatibility.html) | [阅读](https://gchensy.github.io/kivi/zh/api/compatibility.html) |
| Glossary | [Read](https://gchensy.github.io/kivi/en/api/glossary.html) | [阅读](https://gchensy.github.io/kivi/zh/api/glossary.html) |
| Migration guide | [Read](https://gchensy.github.io/kivi/en/release/migration.html) | [阅读](https://gchensy.github.io/kivi/zh/release/migration.html) |

## 🗺️ Roadmap

- ✅ Quantile and uniform binning, WOE, IV and PSI on a pandas core
- ✅ English and Simplified Chinese documentation with tested examples
- ✅ Special values such as `-1` or `-999` in their own bins
- ✅ Charted risk examples: special values, coarse classing, IV screening, PSI monitoring
- ✅ Supervised binning: ChiMerge, decision tree and monotonic WOE
- ✅ WOE encoding of new data, with an explicit policy for unseen groups
- ✅ Sample weights in binning, WOE and PSI
- ✅ Scorecard workflow: variable selection, logistic regression, PDO scaling, reason codes, evaluation and calibration
- ✅ CSI, vintage and roll-rate analysis, batch binning with saved specifications
- ✅ Platt and isotonic calibration, and sample weights in the metrics
- ✅ Credit strategy: cut-off tables, swap sets and expected loss
- ✅ Reject inference with weighted model fits
- ✅ Master scales and univariate variable profiles
- ✅ Topic guides on one outline, a conventions page and a glossary
- ✅ Categorical grouping, ROC tables and DeLong tests of the AUC
- ✅ Model monitoring by period
- ✅ Lifetime PD term structures, IFRS 9 expected credit loss and stage allocation
- ✅ Type hints checked in CI, test coverage, and an API review: the 0.9 deprecations and the compatibility promise for 1.0
- ✅ 1.0: a stable API under semantic versioning, with the 0.9 deprecations removed
- ✅ Diagrams of how kivi computes its results, and a tutorial that follows one credit risk project
- ✅ 1.1: charts of every result table (`kivi[plot]`), the confusion matrix and F1 of a cut-off, shape statistics, KS and a chi-squared test in the variable profile, Spearman correlation filtering, and cross-checks against scikit-learn, SciPy and statsmodels in CI
- ✅ 1.2: Best-KS binning, delinquency panels from instalment schedules and payments, and expert scorecard weights by the analytic hierarchy process, with their consistency check
- ✅ 1.3: point-in-time window features of transactions and other events, repayment-behaviour features from monthly status panels, feature specifications saved as versioned JSON, and simulated transactions before each application
- ✅ 1.4: the validation tests of the ECB for PD, LGD and CCF models (migration bandwidths and tests, the concentration test, back-tests of continuous estimates and the generalized AUC), Spiegelhalter's test and the Brier decomposition, VIF elimination and selection paths, precision-recall and distribution charts, and WOE trend labels
- ✅ 1.5: regulatory capital with the IRB risk-weight functions of the Basel framework and China's 2023 rules, the Vasicek one-factor model and Pluto-Tasche estimates for low-default portfolios, survival curves with competing risks and left truncation for lifetime PDs, loan panels with early repayments, and the expected credit loss over economic scenarios
- ✅ 1.6: LGD and EAD: workout LGDs with per-loan discount rates, realized credit conversion factors, LGD tables by group, the fractional logit with robust standard errors, simulated defaults and recoveries, and the rules of Basel, the EBA and China side by side
- ✅ 1.7: policy rules and profit: hit rates, unique hits and decision waterfalls of policy rules, measured also on the approved applicants alone, revenue and profit by cut-off, and the expected maximum profit of a credit score
- ✅ 1.8: binning with the largest IV under limits on the share and the events of every bin and the shape of its WOE, U shapes included, the same exact binning of a continuous response such as an LGD, minimum bin shares for ChiMerge and monotonic binning, a search for single-threshold policy rules, one-year default rates by the cohort approach, calibration to a long-run average default rate by a shift of the log odds or by quasi moment matching, and charts of survival curves, transition matrices, decision waterfalls, profit by cut-off and LGDs by group
- ✅ 1.9: Python 3.11 or newer, with NumPy 1.24 and pandas 2.0 still supported
- ✅ 1.10: whole scorecards saved as versioned JSON, with the binning, the points, a calibration and a master scale, and scored column by column so that identical applicants get identical scores; transition matrices that move with the economy in the one-factor model of Belkin, Suchower and Forest, with the factor of each period and the asset correlation estimated from the observed movements, and an economic cycle in the simulated loan panel; and a faster `vif_filter`
- ✅ 1.11: threshold rules applied to any sample, with missing values and special codes hitting no rule; a review of the bins of every column of a binning specification in one table; category groupings set by hand and columns fitted again in place of the old ones; and stepwise selection with variables that every model keeps and a cap on the number of variables
- ✅ 1.12: binning specifications that record the special codes of categorical columns and put the missing values of a column into a group you choose; the grouping of the adjacent levels of an ordered categorical with the largest IV; the IV of every variable by period; and the confidence interval of a long-run average default rate for the margin of conservatism

## 🤝 Contributing

```bash
git clone https://github.com/gchensy/kivi.git
cd kivi
python -m pip install -e '.[test,docs,lint]'              # kivi with the test, docs and lint tools
pre-commit install                                        # ruff and mypy before every commit
python -m pytest --cov                                    # unit tests with branch coverage
python -m sphinx -W -b doctest docs docs/_build/doctest   # documentation examples
python docs/build.py                                      # English and Chinese HTML
```

After editing English pages or docstrings, run `python docs/build.py --update-po` and translate the new entries in `docs/locale/zh_CN/LC_MESSAGES/kivi.po`. See [Writing documentation](https://gchensy.github.io/kivi/en/development/documentation.html) for the translation steps and the conventions of the pages, and the [development guide](https://gchensy.github.io/kivi/en/development/index.html) for the checks that every pull request runs.

## 📄 License

The code is released under the [MIT License](https://github.com/gchensy/kivi/blob/master/LICENSE). The bundled Bank Marketing data by S. Moro, P. Rita and P. Cortez (2014) is licensed under CC BY 4.0; see [DATA-LICENSE.txt](https://github.com/gchensy/kivi/blob/master/DATA-LICENSE.txt).

<div align="center">

<sub>If kivi helps your models, a ⭐ helps others find it.</sub>

</div>
