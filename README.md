<div align="center">

<img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/kivi-mark.svg" width="88" alt="kivi logo">

# kivi

**Open-source credit risk analytics**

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

- 🏦 **The whole credit risk model.** Point-in-time features, binning and WOE, variable selection, reject inference, logistic and expert scorecards and their calibration with a margin of conservatism, LGD and EAD, cut-offs and policy rules, monitoring, the ECB's validation tests, IRB capital, vintages and the IFRS 9 expected credit loss.
- 📐 **Fit once, apply everywhere.** Edges, groupings, WOE tables, master scales and cut-offs are fitted on the development sample and applied unchanged to every later sample. `FeatureSpec` saves the feature definitions, `BinningSpec` the edges, groupings and WOE tables, and `ScorecardSpec` the whole scorecard with its points, calibration and master scale, all as versioned JSON for production.
- 🧩 **Nothing silently dropped.** Missing values, special codes such as `-1` and unseen categories get a group of their own or raise an error, and count tables keep the raw counts next to the smoothed shares.
- ⚖️ **Sample weights throughout.** Integer weights count like repeated rows, in binning, the metrics, the model fits and the reports; only quantile edges differ, because weighted quantiles do not interpolate.
- 🔁 **Reproducible results.** Scores are summed column by column, so identical applicants get identical scores on every computer, and every random step takes its own seed through `rng`, never a global random state.
- 🧪 **Checked and documented.** CI compares the re-implemented algorithms with scikit-learn, SciPy and statsmodels, reproduces published tables such as the risk weights of Annex 5 of Basel II, and runs every example of the English and Chinese documentation as a test.

## 📊 Gallery

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/woe_iv.html#charting-woe"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-woe.svg" alt="WOE chart for age"></a>
      <br><b>WOE chart</b>: share of customers, event rate and WOE per bin.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/metrics.html#gains-table"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-gains.svg" alt="Event rate per score band and the gains curve"></a>
      <br><b>Gains</b>: event rate and lift per score band, and the share of events captured.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/monitoring.html#a-monitoring-report"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-monitoring.svg" alt="Population, known outcomes, Gini and PSI of a score by month"></a>
      <br><b>Model monitoring</b>: population, known outcomes, Gini and PSI of the score in every month.
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/en/user_guide/vintage.html#vintage-curves"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-vintage.svg" alt="Cumulative bad rate by month on book for several cohorts"></a>
      <br><b>Vintage curves</b>: cumulative 90+ bad rate of each origination cohort.
    </td>
  </tr>
</table>

`kivi.plotting` draws charts like these, and a dozen more, straight from kivi's tables; see the [charts guide](https://gchensy.github.io/kivi/en/user_guide/plotting.html).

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
| Deploy and monitor | `kivi.spec`, `kivi.scorecard`, `kivi.monitoring`, `kivi.stability` | `fit_spec`, `ScorecardSpec`, `monitoring_table`, `stability_table`, `information_table`, `csi_table`, `comparison_table` |
| Validate | `kivi.calibration`, `kivi.metrics`, `kivi.vintage` | `default_rate_table`, `backtest_table`, `generalized_auc`, `migration_test`, `concentration_test` |
| Hold capital | `kivi.capital` | `capital_requirement`, `conditional_pd`, `vasicek_fit`, `most_prudent_pd` |
| Follow the loans | `kivi.vintage`, `kivi.lifetime` | `delinquency_panel`, `vintage_table`, `survival_table`, `transition_pd`, `conditional_matrix`, `expected_credit_loss`, `assign_stages` |
| Draw the results | `kivi.plotting` | `woe_chart`, `roc_chart`, `precision_recall_chart`, `gains_chart`, `profit_chart`, `monitoring_chart`, `comparison_chart`, `vintage_chart`, `survival_chart` |
| Export reports | `kivi.excel` | `write_table`, `write_workbook`, `ExcelReport`, `scorecard_report`, `monitoring_report` |

The first steps show the pattern: define the features once and compute them for every sample, fit the bin edges once and cut every sample with them, then measure.

<p align="center">
  <img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/kivi-workflow.svg" width="820" alt="Define features once with FeatureSpec and compute them for every sample, fit edges once with bin_edges, cut every sample with pandas.cut, then measure with woe_table and psi_table">
</p>

## 📦 Installation

```bash
pip install kivi
```

Requires Python 3.11+, NumPy 1.24+ and pandas 2.0+. For the latest development version, use `pip install "git+https://github.com/gchensy/kivi"`.

The charts of `kivi.plotting` also need matplotlib 3.7+ (`pip install "kivi[plot]"`), and styled `.xlsx` export in `kivi.excel` needs xlsxwriter 3.1+ (`pip install "kivi[excel]"`, or `pip install "kivi[excel,plot]"` to embed charts).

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

## 📚 Documentation

The [documentation](https://gchensy.github.io/kivi/en/) ([中文](https://gchensy.github.io/kivi/zh/)) has a [quickstart](https://gchensy.github.io/kivi/en/getting_started/quickstart.html), a [tutorial](https://gchensy.github.io/kivi/en/tutorial/index.html) that follows a credit scorecard project in eleven chapters, a [user guide](https://gchensy.github.io/kivi/en/user_guide/index.html) with a page for every step of a risk model, the [API reference](https://gchensy.github.io/kivi/en/api.html) with the conventions that every function follows, and the [release notes](https://gchensy.github.io/kivi/en/release/index.html) of every version.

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
