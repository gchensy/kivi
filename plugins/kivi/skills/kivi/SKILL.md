---
name: kivi
description: Credit risk modeling in Python with the kivi package (pandas/NumPy). Covers binning, WOE/IV, application scorecards (variable selection, logistic regression, score scaling, saved specs), model validation (AUC/Gini/KS, DeLong intervals, calibration tests, master scales, ECB/IRB validation tests), PSI/CSI, Train-vs-OOT comparison and monitoring reports, cut-offs, profit and policy rules, reject inference, point-in-time window features, vintage and roll-rate analysis, IFRS 9 lifetime PD, staging and ECL, IRB capital, LGD/CCF, and styled Excel reporting. Use when the user asks to build, validate, monitor, report or apply a credit scorecard or PD model, or for any of these analyses, whenever kivi is installed or named.
---

# kivi: credit risk modeling with pandas

kivi is a library of functions rather than a framework. Each function takes array_like inputs or DataFrames and returns a Series, a float or a DataFrame with documented columns. This skill gives you the map, the rules that hold everywhere and tested recipes. Read the docstring of a function before using one of its options.

## Before writing code

1. Check the installed version: `python -c "import kivi; print(kivi.__version__)"`. This skill describes kivi 1.13. kivi follows semantic versioning, so everything here works in later 1.x releases. With an older release, a function named here may not exist yet: check `help()`.
2. Import from the submodules; `import kivi` alone gives you nothing: `from kivi.woe import woe_table`.
3. Read docstrings with `help()` or `pydoc`, not `inspect.signature`. Array arguments print as a very long Union type in signatures, and the Parameters section of a docstring is clearer and authoritative. For example: `python -c "from kivi.spec import fit_spec; help(fit_spec)" | sed -n '/Parameters/,/Returns/p'`.
4. Documentation: https://gchensy.github.io/kivi/en/. It has one user-guide page per topic, an API page per module and an eleven-chapter tutorial.

## Rules that hold in every module

- **Argument order.** The data come first and the target second: `woe_table(groups, target)`, `roc_auc(score, target)`, `stepwise(X, target)`. scikit-learn's metrics take the target first. A predicted PD argument is always named `probability`.
- **Score direction.** `kivi.metrics`, `kivi.strategy`, `monitoring_table` and the reject-inference functions expect a score that rises with risk.
  - Pass a PD, or `-points` for scorecard points, which rise with quality. A reversed score gives an AUC below 0.5, and no error is raised.
  - A cut-off approves scores at or below it.
- **Fit on the reference, apply everywhere.** Fit edges, groupings, WOE, scales and calibrations on the development sample only, then apply them to every other sample. Each fitting function has an applying partner:

  | Fit | Apply |
  |---|---|
  | `bin_edges` and the supervised `*_edges` | `cut` |
  | `fit_spec` | `BinningSpec.cut` / `BinningSpec.woe_transform` |
  | `woe_table` | `woe_transform` |
  | `platt_fit` | `platt_predict` |
  | `isotonic_fit` | `isotonic_predict` |
  | `master_scale` | `assign_grades` |
  | `rule_candidates` | `apply_rules` |
  | `ScorecardSpec.from_model` | `.score` / `.probability` / `.grade` |
  | `FeatureSpec` | `.compute` |

  PSI bands also come from the reference sample.
- **Special codes.** Codes such as `-1` for "never contacted" or `999` for "no data" go in `special=`, so that each one becomes a group of its own instead of being binned as a number. Pass a list to one-variable functions, and a dict by column to `fit_spec`, `profile_table`, `rule_candidates` and `apply_rules`. Missing values form their own group automatically. Special codes must not be booleans.
- **Unseen values raise.** By default, encoding a category or group that development never saw raises (`unseen="raise"`). Decide explicitly, with `unseen=0.0` or, in `fit_spec`, `{"col": {"group": label}}`.
- **Totals are yours to sum.** Table functions return one row per group: the IV is `woe_table(...)["iv"].sum()` and the PSI is `psi_table(...)["psi"].sum()`.
- **Weights.** `weights` are frequency weights: integer weights give the same result as repeated rows. Weights that undo a sampling rate make the standard errors too small.
- **Indices.** Results keep the index of a Series input. When two inputs are Series, as with data and target, they must have identical indices, so take them from the same DataFrame.
- **Randomness.** Pass `rng=` (an int seed or a Generator) to the simulators and to `parceling`. Nothing uses NumPy's global state.
- **Warnings.** A tied-quantile warning from a binning function means that the variable has fewer distinct values than bins. Use fewer bins, explicit edges or `special` codes; do not just silence it.

## Which function for which task

| Task | Functions |
|---|---|
| First look at candidate variables | `univariate.profile_table` (IV, missing and special shares, Gini, KS) |
| Bin numeric variables | `binning.bin_edges` (quantile/uniform), `optimal_edges` (largest IV, monotonic or U-shaped), `monotonic_edges`, `chimerge_edges`, `tree_edges`, `ks_edges`; then `cut` |
| Group categories | `binning.category_groups` (rare categories), `chimerge_groups`, `ordinal_groups` (ordered levels); then `group_categories` |
| Bin and encode a whole frame, saved as JSON | `spec.fit_spec` → `BinningSpec` (`.summary()`, `.woe_transform()`, `.to_json()`, `BinningSpec.from_json()`) |
| WOE and IV of one variable | `woe.woe_table`, `woe_transform`, `woe_trend` |
| Variable selection | `selection.correlation_filter`, `vif_filter`, `stepwise` (positive coefficients for WOE inputs), `selection_path`, `logistic_regression` |
| Points, scaling, reason codes | `scorecard.ScorecardSpec.from_model` (whole card, saved as JSON), `score_scaling`, `pd_to_score`, `score_to_pd`, `points_table`, `woe_to_points`, `reason_codes` |
| Discrimination | `metrics.roc_auc`, `gini`, `ks`, `roc_table`, `gains_table`, `roc_auc_interval` (DeLong CI), `delong_test` (two scores), `generalized_auc` (ordered grades) |
| Calibration and grades | `calibration.calibration_table`, `binomial_test`, `jeffreys_test`, `hosmer_lemeshow`, `spiegelhalter_test`, `brier_decomposition`, `master_scale`, `assign_grades`, `fit_grade_pd`, `platt_*`, `isotonic_*`, `prior_correction`, `central_tendency_shift`, `long_run_interval` |
| ECB/IRB validation report | `concentration_test`, `herfindahl_index`, `backtest_table` (LGD/CCF), `vintage.migration_test`, `migration_bandwidth`, `capital.most_prudent_pd` (low-default grades) |
| Stability, OOT comparison and monitoring | `stability.psi_table`, `csi_table`, `comparison_table` (Train vs OOT), `monitoring.monitoring_table` (count, event rate, AUC, Gini, KS, PSI per period), `stability_table`, `information_table` |
| Cut-offs, profit, decisions | `strategy.cutoff_table` (with `loss`/`revenue`), `confusion_table`, `swap_set`, `expected_loss`, `metrics.expected_maximum_profit` |
| Policy rules | `rules.rule_candidates` → `apply_rules` → `rule_table`, `rule_set_table` (waterfall) |
| Reject inference | `reject_inference.fuzzy_augmentation`, `parceling`, `reweighting` |
| Point-in-time features | `features.window_features` (events, including `"all"` window and `"days_since_first"`), `panel_features` (monthly status), `FeatureSpec` |
| Delinquency and vintages | `vintage.delinquency_panel`, `vintage_table`, `transition_matrix`, `roll_rates`, `default_rate_table` |
| IFRS 9 | `lifetime.transition_pd`, `convert_pd`, `survival_table`, `expected_credit_loss`, `significant_increase`, `assign_stages`, `stage_table`, `conditional_matrix` (scenarios) |
| Capital and the one-factor model | `capital.capital_requirement`, `asset_correlation`, `conditional_pd`, `vasicek_fit`, `systematic_factor` |
| LGD and CCF | `lgd.workout_lgd`, `conversion_factor`, `lgd_table`, `fractional_regression` |
| Expert weights | `expert.ahp_weights`, `ahp_consistency`, `combine_weights` |
| Charts (`pip install "kivi[plot]"`) | `plotting.*_chart(table, ax=...)` (`woe_chart` and `comparison_chart` return `(bars_ax, line_ax)`) |
| Excel reports (`pip install "kivi[excel]"`) | `excel.write_table`, `write_workbook`, `ExcelReport`, `scorecard_report`, `monitoring_report` |
| Example data | `datasets.load_bank`, `make_applications`, `make_transactions`, `make_loan_panel`, `make_defaults`, `make_recoveries` |

## Recipes

Read the reference file for the task before coding. Each one holds a tested end-to-end recipe and the judgment calls of its area:

- [references/scorecard.md](references/scorecard.md): screening, binning, WOE, selection, scaling, saving and scoring a scorecard, reject inference.
- [references/validation.md](references/validation.md): discrimination with intervals, master scale, calibration tests, PSI/CSI, Train-vs-OOT comparison, monitoring by period.
- [references/strategy.md](references/strategy.md): cut-offs with loss and revenue, EMP, swap sets, policy rules.
- [references/portfolio.md](references/portfolio.md): transition matrices, vintages, lifetime PD, IFRS 9 staging and ECL, IRB capital, LGD.
- [references/features.md](references/features.md): point-in-time window and panel features, `FeatureSpec`.
- [references/reporting.md](references/reporting.md): styled Excel workbooks, multi-block sheets, scorecard and monitoring reports, chart embedding.

## Judgment calls that kivi cannot make for you

- **Leakage.** Drop variables that are known only after the decision, such as `duration` in the bank data or collection status. For event features, use only events before the observation time (`window_features` does that by default).
- **Samples.** Validate on a holdout or out-of-time sample, never on the development sample alone. When you split, keep the development index, and fit everything on it.
- **Shape of the WOE.** Check each variable with `woe_trend` or `BinningSpec.summary()["trend"]`: an irregular WOE usually needs fewer bins or `method="optimal"`.
- **Tests on a validation sample.** `hosmer_lemeshow(..., ddof=0)` applies there; `ddof=2` applies on the sample the model was fitted on. `binomial_test` and `jeffreys_test` are one-sided: a small p-value means more events than predicted.
- **Policy thresholds.** The SICR thresholds, PSI alert levels and cut-offs are the lender's policy. Make them explicit parameters and say which values you assumed.
