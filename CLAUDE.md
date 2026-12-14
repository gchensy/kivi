# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. It holds the rules and a map of the code, nothing more. What a function computes, its tie and tolerance rules and its references are in its docstring, its tests and, where its release has one, the design document of that release (`docs/design/`). Read those before changing a function. Change this file only when a rule or the map changes; the details of a new function go in its docstring, tests and design document, not here.

## Commands

```bash
python -m pip install -e '.[test,docs,lint]'   # required first: docs/conf.py reads installed package metadata
pre-commit install                          # once per clone: run ruff and mypy on every commit
ruff check . && ruff format --check .       # what CI's build job runs before the tests
mypy                                        # type-checks src/kivi with the [tool.mypy] settings in pyproject.toml; CI's Lint step runs it after ruff
python -m pytest                            # unit tests
python -m pytest --cov                      # unit tests with branch coverage, as CI runs them; fails below fail_under in pyproject.toml
python -m pytest tests/test_core.py::test_woe_matches_hand_calculation   # single test
python -m sphinx -W -b doctest docs docs/_build/doctest   # runs every >>> example in docs/**/*.rst and in docstrings (pytest does not collect them)
python docs/build.py                        # checks the zh_CN catalog and the API pages, lists entry-point gaps, then builds en + zh HTML into docs/_build/html with -W
python docs/build.py --update-po            # after editing English text: merge new/changed strings into kivi.po
python docs/build.py --merge-po             # after a merge/rebase stops on kivi.po: merge both sides' translations against the merge base, then update; act on the clashes and orphans it lists
python docs/build.py --release 0.4.0        # at release time: move docs/release/unreleased/* into a section dated today; refuses while entry-point gaps remain
```

## Tooling

- **ruff** lints and formats every Python file (`[tool.ruff]`: line length 100, target py311, rules E/F/W/I/B/UP/NPY/D with the numpy docstring convention; tests and docs scripts are exempt from D). Markdown is excluded because the README code blocks align their comments by hand. The ruff version is pinned in the `lint` extra and as `rev` in `.pre-commit-config.yaml`; bump both together.
- **mypy** and pandas-stubs are pinned only in the `lint` extra; the pre-commit hook is `local` (`language: system`), and NumPy's stubs come from the installed NumPy. Bump pandas-stubs with the pandas major or minor version CI installs. `[tool.mypy]` checks `src/kivi` only, with `python_version = "3.12"` (the Python of CI's `build` job and of `release.yml`; move them together) and `warn_unreachable`.
- **Coverage:** branch coverage of `kivi` with `fail_under = 99`; lower it only on purpose.
- **Warnings are errors.** pytest runs with `filterwarnings = error`, so assert expected warnings with `pytest.warns`. `conf.py` turns warnings from doctest code and from `docs/_plotting.py`, `_diagrams.py` and `_tutorial.py` into errors, so an example that shows a warning catches it with `warnings.catch_warnings(record=True)`. `numpydoc_validation_checks = {"all"}` makes any missing docstring section, See Also included, fail the `-W` build.
- **Worktrees:** an editable install resolves to the checkout it was installed from; in a git worktree, prefix commands with `PYTHONPATH=src` (or reinstall).
- **Cached doctrees:** `docs/build.py` reuses the doctrees in `docs/_build`, so after changing a docs extension delete `docs/_build/doctrees` before `--update-po` or a build.
- **Extras:** the runtime dependencies are NumPy and pandas. `test` adds scikit-learn, SciPy and statsmodels, the references of `tests/test_reference.py`; `plot` (matplotlib >= 3.7) is the extra of `kivi.plotting`; `excel` (xlsxwriter >= 3.1) is the extra of `kivi.excel`.

## Architecture

`src/kivi` (src layout, hatchling) is the 0.3 rebuild of the legacy 0.2.x library as a NumPy/pandas core. There are no top-level re-exports: the public API is imported from submodules, and each public module has its own page `docs/api/<module>.rst`.

### Layers

- **Private helpers** serve several public modules; reuse them instead of writing new checks:
  - `_validation`: input checks and conversions (`as_series`, `like_input`, `shared_index`, `as_weights`, `scores_and_labels`, `check_smoothing`, `as_generator`, `shown`, `shown_argument`, `is_real`, `is_integral`, the column helpers and the JSON checks of the specs);
  - `_counts`: counting and smoothing (below);
  - `_special` (special codes), `_edges` (edge fitting, `weighted_quantile`), `_stats` (distribution functions; their accuracy is in the module docstring), `_logit` (the IRLS logistic fit and design-matrix checks) and `_deprecation` (`warn`).
- **A public module imports no private helper of another public module.** Public modules may import each other, without cycles.
- **Every module imports modules rather than names** (`_validation.as_series`, `typing.Literal`, `numbers.Real`, `abc.Mapping` from `from collections import abc`), so a public module binds only its `__all__`, private names and modules; `tests/test_namespaces.py` checks this.

### Fit once, apply everywhere

Fitting and applying are separate steps: a function fits on the reference (development) sample and returns plain values or a table, and another applies them to every sample. Bin edges are fitted on the reference sample only, with endpoints `-inf` and `+inf` so that later out-of-range values still land in a bin; `kivi.binning.cut` applies them to every sample, with `special` codes in categories of their own. `woe_table` and `psi_table` take grouped series and return one row per group, whose `iv` or `psi` the caller sums. `woe_transform` raises for a label absent from the table unless `unseen` is a number, so a new category never turns into a silent NaN. The same pairs run through the rest: `fit_spec` → `BinningSpec`, `platt_fit` → `platt_predict`, `master_scale` → `assign_grades`, `rule_candidates` → `apply_rules`, `ScorecardSpec.from_model` → `score`. Only `BinningSpec`, `FeatureSpec` and `ScorecardSpec` are saved, as versioned JSON.

### Modules

The scope of each module and the rules that reach beyond it. The API page and the guide of a module list its functions.

- **`binning`:** bin edges (unsupervised, supervised by a target, `variance_edges` by a continuous response), category groupings and `cut`. `optimal_edges`, `variance_edges` and `ordinal_groups` share one dynamic program; `tests/test_supervised_binning.py` and `tests/test_ordinal_groups.py` check it against exhaustive searches, the first also against hard-coded optbinning values.
- **`woe`:** WOE and IV tables, encoding, the count functions and `woe_trend`.
- **`stability`:** PSI, CSI and Train-vs-OOT comparison tables.
- **`features`** (1.3): point-in-time window and panel features and `FeatureSpec`.
- **`selection`:** correlation and VIF filters, logistic regression, stepwise selection and `SeparationError`. Separation is reported only with a certificate. Weights follow statsmodels `GLM(freq_weights=)`.
- **`scorecard`:** score scaling, points, reason codes and the frozen `ScorecardSpec`.
- **`expert`:** AHP weights and their consistency.
- **`metrics`:** AUC, Gini, KS, gains, Brier, the DeLong interval and test, the generalized AUC and EMP. They expect a score that rises with the event probability, so pass a PD or `-points`.
- **`calibration`:** prior correction, the calibration and ECB validation tests, Platt and isotonic recalibration, the central tendency, the master scale and the interval of the long-run average default rate.
- **`strategy`:** cut-offs and expected loss. Scores rise with risk, and a cut-off approves scores at or below it.
- **`rules`:** rule tables, the decision waterfall, `rule_candidates` and `apply_rules`. Weighted counts are summed rule by rule in all three tables, so that on the sample `rule_candidates` searched, with the same `special` and weights, `rule_table(apply_rules(frame, candidates))` reproduces the candidates' counts to the last digit.
- **`reject_inference`:** fuzzy augmentation, parceling and reweighting.
- **`spec`:** `fit_spec` and the frozen `BinningSpec`.
- **`univariate`:** `profile_table`.
- **`vintage`:** delinquency panels, vintage tables, transition matrices and roll rates, migration measures and tests, and `default_rate_table`.
- **`monitoring`:** monitoring, stability and information tables by period.
- **`lgd`** (1.6), **`capital`** (1.5) and **`lifetime`:** LGD and conversion factors; the IRB risk weights and the one-factor model; PD term structures, ECL and staging. Their design documents are in `docs/design/`.
- **`plotting`:** charts of kivi's tables. Each takes its table or matrix first and a keyword-only `ax` and returns the Axes (`woe_chart` and `comparison_chart` return the pair, as the user decided). It checks the columns before creating a figure, never calls `show`, changes `rcParams` or mutates its input, and writes only column names, argument names and values. matplotlib is imported inside the functions; `tests/test_plotting.py` checks that `import kivi.plotting` loads none.
- **`excel`:** styled `.xlsx` report export (`write_table`, `write_workbook`, `ExcelReport`, `SheetWriter`, `scorecard_report`, `monitoring_report` and immutable rule/theme dataclasses). Unidirectional dependency on `kivi.*`; `xlsxwriter` (`excel` extra) and optional `matplotlib` (`plot` extra for `charts=True` / `add_figure`) are imported lazily inside `src/kivi/excel/_writer.py`. Deterministic in-memory packaging; `tests/test_excel.py` verifies OOXML via stdlib `zipfile`/`xml.etree.ElementTree` and checks zero import-time dependency.
- **`datasets`:** `load_bank()` (UCI Bank Marketing, CC BY 4.0, see `DATA-LICENSE.txt`) and simulators that use a local generator. New options must keep the default output of every generator: SHA-256 digests in `tests/test_datasets.py` pin that of `make_loan_panel`, while only the values that doctests and the tutorial print guard the others.

### Saved specifications

- `BinningSpec` writes each spec in the lowest JSON format version that holds it; `BinningSpec.FORMAT_VERSION` is the newest version it reads, and a newer one is rejected. `FeatureSpec` is at format versions 1–2 (version 2 adds the `"all"` window and `"days_since_first"`), and `ScorecardSpec` is at format version 1.
- The golden files in `tests/data/` must not change: they back the promise that later releases read old files, so a change that breaks loading them or encoding with them needs a new format version. The docstrings of `tests/test_spec_compat.py`, `tests/test_features.py` and `tests/test_scorecard.py` say how each was written. A fresh fit is compared with them only to a relative 1e-12, because CPUs round logarithms differently; a deliberate fix of fitted results may update that comparison without a new format version.

## Conventions

- **Argument order and names:** the data argument comes first and the target second, as in `woe_table(groups, target)`, `roc_auc(score, target)` and `stepwise(X, target)`. A predicted probability argument is always called `probability`.
- **Inputs and outputs:** public functions accept one-dimensional array_like input through `_validation.as_series` and return results shaped like the input through `_validation.like_input`. Inputs that describe the same observations (data, target, probability, weights) must have identical indices when two of them are Series (`_validation.shared_index`, `as_weights(..., others=)`); arrays and lists match by position.
- **No mutation, local randomness:** functions never mutate caller inputs, and anything random takes a local seed through `_validation.as_generator`.
- **Smoothing:** every public `smoothing` argument goes through `_validation.check_smoothing` (a real, finite, positive scalar, not a boolean); `tests/test_validation.py` checks that the list is complete.
- **Errors:** messages name the argument and show the value through `_validation.shown` or `shown_argument`, and tests check them with `pytest.raises(..., match=)`. The exception and warning types are public, the wording is not.
- **Weights** are frequency weights: integer weights equal repeated rows, which the tests check. Weighted quantiles use the inverted CDF (`_edges.weighted_quantile`) and unweighted ones interpolate, so quantile edges agree with repeated rows only where no interpolation is involved. `docs/api/conventions.rst` lists the functions that take no weights.
- **Scores summed column by column:** a score that a metric ranks, or a result that must be the same on every CPU, is summed column by column, not computed with a matrix product, because `X @ coef` can give identical rows different last digits and split ties. Internal fits such as `_logit.fit` may use matrix products.
- **Tables:** the index name, the column names and their order of every returned table are public, and `docs/api/compatibility.rst` lists them all. A minor release only appends columns, and a PR that adds a table or a column updates that list.

### Counting semantics

All metric functions share `_counts.py`; change counting and smoothing there, not per metric.

- `group_counts` factorizes with `use_na_sentinel=False`: missing values form their own group and unused categorical levels are dropped. Categorical groups follow category order with missing last, other groups first-observed order; the index is named `bin`. With `weights` the counts are sums of weights, groups whose weights sum to zero are dropped, and `smoothing` is in units of weight.
- `shares` replaces zero cells with `smoothing` (default 0.5) and normalizes each column on its own. Only the shares that `divergence` uses (the two class shares, the PSI shares) are smoothed; counts, `total_share` and `event_rate` use the raw counts.
- `divergence` returns the shares, `ln(b / a)` and `(b - a) ln(b / a)` of an `(n, 2)` count array: WOE and IV with (non-event, event) columns, the PSI terms with (reference, current). `woe_table`, `psi_table`, the count functions and supervised binning all go through it.

### Typing

- Every function is annotated, and `src/kivi/py.typed` ships the hints. Use `npt.ArrayLike` for array_like inputs and `float | pd.Series | npt.NDArray[np.float64]` for results shaped by `like_input`; `_validation.DTypeObj` is the type of a NumPy or pandas dtype.
- A public function whose result type follows an input's type declares `@typing.overload` stubs (`...` bodies and defaults, no docstrings): `pd.Series` → `pd.Series` (one overload per argument that can make the result a Series), `float` → `float` where a scalar gives a float, `_validation.ListLike` → an array or `pd.Categorical`, and last a catch-all with the implementation's annotations. An overload declares only a type the function returns for every argument of its types; `tests/test_typing.py` checks each case with mypy and at run time.
- Use `_validation.is_real` / `is_integral` instead of `isinstance(x, Real)` / `isinstance(x, Integral)` on a value annotated `float` or `int`, or mypy treats the rest of the function as unreachable.
- Every `# type: ignore` takes an error code and a reason. Do not subscript pandas classes (that raises on pandas 2.0) or use `from __future__ import annotations`.

## Versions and deprecations

- From 1.0 kivi follows semantic versioning as `docs/api/compatibility.rst` promises: a deprecation warns with `FutureWarning` for the rest of the major version and takes effect in the next major release, and a fix of a wrong result may land in any release.
- **Minimums:** Python 3.11, NumPy 1.24 and pandas 2.0. A minimum rises only in a minor release that a `changed` fragment of the release before announces, together with `pyproject.toml`, the `minimum-versions` job and the versions on `install.rst` and `compatibility.rst` (`docs/development/releasing.rst`).
- **Deprecations** (none at present) warn through `_deprecation.warn`, which points the warning at the caller's line. Each adds its test to `tests/test_deprecations.py` until the major release that removes it. Code and docs must never trigger a deprecation warning themselves.

## Bilingual documentation

- **The standard:** `docs/development/documentation.rst` defines the kinds of pages, the guide outline, examples, charts and their colors, links, API pages, translations and entry points. Read it before writing documentation.
- **Page lists:** the toctrees of `api.rst` and `user_guide/index.rst` end with a glob, which must always match a page, so `api/datasets` and `datasets` stay out of the explicit lists. The `api-summary` directive (`docs/_api_summary.py`) builds the API index from the module pages. `docs/build.py` fails when an API page lacks an `auto*` entry or an `autosummary` row for a name in the module's `__all__`, and lists the guides without a card on `user_guide/index.rst`.
- **Examples and charts:** examples are doctests with real output. Charts are `.. plot::` recipes from `docs/_plotting.py`, `_diagrams.py` and `_tutorial.py` (`kp`, `kd`, `kt`) that recompute the doctest above them, so change both together; renaming a `_plotting` function means updating `_tutorial.py`. Text inside a chart is only kivi names and values, so one image serves both languages. When a change alters a printed result, regenerate it by running the code, never by editing numbers; the tutorial's prose quotes its tables.
- **Translation:** the Chinese edition comes from one catalog, `docs/locale/zh_CN/LC_MESSAGES/kivi.po`, whose msgids are the exact English strings, public docstrings included. After any English edit run `--update-po`, fill the empty and fuzzy msgstrs and drop the `#, fuzzy` flags; apply a markup-only change to the msgid and the msgstr first, so they do not go fuzzy. Resolve catalog conflicts with `--merge-po`, never by hand. Keep a space or CJK punctuation around inline markup in a translation. Both editions keep identical page names, because the language switch links the same page. sphinx-design button labels are not extracted for translation, so the home-page buttons have no text of their own and show the target page's translated title.
- **Walkthrough and navbar:** `user_guide/risk_workflow.rst` stays the short end-to-end walkthrough on the bank data, and `docs/tutorial/` is the long project in numbered chapters. The hidden toctree of `index.rst` defines the navbar, and `header_links_before_dropdown` in `conf.py` equals its six entries: a seventh section needs that number raised, or it lands in a dropdown.
- **Search workaround:** `conf.py` replaces Sphinx's Chinese search language because Sphinx 9.0 breaks search on the zh pages; keep it until Sphinx fixes that.
- **CI** (`.github/workflows/docs.yml`): `build` runs ruff, mypy, `pytest --cov`, the doctests and `docs/build.py`. It is the required check, so keep its name and do not make it a matrix; on master it force-pushes the HTML to `gh-pages` (https://gchensy.github.io/kivi/). `minimum-versions` runs pytest on Python 3.11 with NumPy 1.24.4 and pandas 2.0.3, and `newest-python` on the newest Python (3.15); move it to each new release.
- **READMEs:** `README.md` (also the PyPI description) and `README.zh-CN.md` mirror each other and stay short, as the user decided on 2026-11-30: highlights, four gallery charts, the table of steps, installation, the quickstart and a few links, with no function tables, guide lists or roadmap. Every image and link is an absolute `raw.githubusercontent.com/.../master/` or `github.com/.../blob/master/` URL, because PyPI cannot resolve relative paths. The quickstart output is pasted from a real run; rerun it, and `python docs/_plotting.py` for the four gallery images, when the example, a gallery recipe or the data changes. Never delete or change the other twelve `docs/_static/readme-*.svg` files: the READMEs of 1.11.0 and earlier on PyPI link to them on master.

## Releasing

- **Workflow:** `.github/workflows/release.yml` runs when a `v*` tag is pushed. Its build job fails unless the tag is `v` plus the `version` in `pyproject.toml` and the commit is on master, and runs pytest and `twine check --strict`. The publish job uploads to PyPI by trusted publishing through the `pypi` environment, with no approval step; only then does a third job create the GitHub release (`a`/`b`/`rc`/`dev` versions become pre-releases). Do not create the GitHub release by hand first.
- **Protection lives in repository settings:** the `pypi` environment accepts only `v*` tags; the "Release tags" ruleset lets only admins create, move or delete `v*` tags; PyPI's trusted publisher is bound to `gchensy/kivi`, `release.yml` and the environment `pypi`, so renaming the workflow or the environment breaks publishing.
- **Steps:** choose the version by `docs/development/releasing.rst`, bump `version`, run `python docs/build.py --release <version>` and translate the new heading, merge to master, then `git tag v<version>` on the merged commit and `git push origin v<version>`. The push publishes to PyPI at once and cannot be undone.

## Development workflow

Several Claude sessions often work on this repository at once. These rules keep their pull requests mergeable:

- **Scope first.** The session that splits up the work gives every parallel session a brief naming the files it owns. Two in-flight pull requests must not edit the same file; a session that finds it needs a file another open PR changes says so instead of editing it. Usual hotspots: `src/kivi/binning.py`, `src/kivi/_counts.py`, `docs/conf.py`, `docs/user_guide/binning.rst`, `CLAUDE.md`.
- **A feature session only adds its own files**: `src/kivi/<module>.py`, `tests/test_<module>.py`, `docs/user_guide/<topic>.rst`, `docs/api/<module>.rst` and a release-note fragment. `kivi.po` is the one shared file every PR may change. Feature PRs put their cross-checks behind `importorskip` in their own test file and do not add dependencies.
- **Shared entry points change only in an integration PR**, opened after a wave of feature PRs has merged: the highlights and the table of steps of both READMEs, the title, steps, cards and design principles of `docs/index.rst`, the order and cards of `docs/user_guide/index.rst` and the order of `api.rst`, `docs/user_guide/risk_workflow.rst`, `docs/release/migration.rst`, the charts the feature PRs describe, `tests/test_reference.py` and this file. It rewrites them for the library as it now is instead of appending; the feature PRs list in their descriptions the terms, rules, table columns and charts it needs.
- **Branch from the latest `origin/master`** (fetch first), one topic per pull request. Stack a pull request on an unmerged branch only when the work depends on it, and say so in its description.
- **Design documents** go in `docs/design/` as Markdown, with the user's decisions and the source checks of a release; `legacy-checks.md` records the checks of the re-implemented legacy tools. Sphinx does not read them, so they need no translation.
- **Release notes go in fragments:** `docs/release/unreleased/<topic>.<category>.rst` (category `new`, `changed`, `fixed` or `removed`), one bullet per user-facing change, translated like any text. Never edit the Unreleased section of `docs/release/index.rst`.
- **master is protected** by the ruleset "master": no direct or force pushes, and a change lands through a pull request whose `build` check passed on a branch up to date with master. GitHub auto-merge is not allowed.
- **Merging is done on request**, in dependency order: merge `origin/master` into the branch (not rebase; PRs with Auto-fix must not be force-pushed), resolve a `kivi.po` conflict with `--merge-po`, wait for `build`, merge with `gh pr merge --merge`, then tell the sessions whose open PRs touch the same files to merge master.
- **Decisions that stay with the user:** priorities and scope, changes to the public API, new dependencies or extras, merges that were not delegated, and releases (pushing a `v*` tag publishes to PyPI at once and cannot be undone).

## Scope and design constraints

- **Dependencies:** at runtime the core depends only on NumPy and pandas; `kivi.plotting` needs matplotlib through the `plot` extra, and scikit-learn, SciPy and statsmodels are references of the tests only (the user's decision of 2026-11-22). Infrastructure-specific code (Spark, SQL, etc.) belongs in optional integrations and must not be imported at module load.
- **Out of scope:** Spark, SQL and model wrappers exist only in git history before commit 740ea6c, and the user decided not to build the Spark and SQL integrations. `kivi.features` re-implements the legacy Spark feature tools in pandas without their Hive writers, cross features or industry percentile ranks.
- **Re-implemented, not ported:** every legacy tool was checked against the legacy outputs or a reference implementation before it landed; `docs/release/migration.rst` lists how each differs, and `docs/design/legacy-checks.md` records the checks. Before porting anything else, validate it against fixed reference samples.
- **`tests/test_reference.py`** repeats the cross-checks against scikit-learn, SciPy and statsmodels in CI. Every test does `pytest.importorskip` for its library. Selections chosen from the data are compared exactly, computed floats with a `rel` tolerance and `abs=0`. A failing cross-check is a possible wrong result: do not loosen it, and mark a documented difference of definition `xfail(strict=True)`. Values of libraries that are no test dependency (empulse, optbinning) are hard-coded in the module's own test file.
- **Tests** assert raw counts, normalized shares and hand-calculated values. Values from published tables (Basel II Annex 5, Pluto and Tasche, Tasche 2013) are hard-coded in the module's test file, with the tolerance and any cells that differ stated there.
