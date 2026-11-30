Binning specifications
======================

A scorecard must group and encode every variable in the same way in development, validation and production. :func:`~kivi.spec.fit_spec` bins all the columns of a development sample in one call and measures the WOE of every group. The resulting :class:`~kivi.spec.BinningSpec` groups and encodes any other sample with the same edges and WOE values. It can be saved as JSON and loaded again in production without changing the groups or the encoding.

Each column is fitted with the functions of :doc:`binning` and :doc:`woe_iv`, so a column of the specification has exactly the edges and table that those steps give it alone. A specification takes a model to production once the :doc:`credit strategy <strategy>` and its :doc:`policy rules <rules>` are set, and the samples that it groups are monitored with the :doc:`population stability index <psi>`.

Screening the candidates
------------------------

With the defaults, every numeric column gets five quantile bins and every other column keeps its labels. The information value of each column, which :meth:`~kivi.spec.BinningSpec.summary` reads from the tables, gives a first ranking. A warning names each column whose tied quantiles leave fewer bins than requested:

>>> import dataclasses
>>> import warnings
>>> import numpy as np
>>> import pandas as pd
>>> from kivi.datasets import load_bank
>>> from kivi.spec import BinningSpec, fit_spec
>>> data = load_bank()
>>> development, monitoring = data.iloc[:3000], data.iloc[3000:]
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     quick = fit_spec(development.drop(columns="target"), development["target"])
>>> [str(warning.message).split(":")[0] for warning in caught]
["column 'campaign'", "column 'pdays'", "column 'previous'"]
>>> summary = quick.summary()
>>> summary.sort_values("iv", ascending=False)[["kind", "bins", "iv", "trend"]].round(3).head(5)
                 kind  bins     iv       trend
variable
duration      numeric     5  1.594  increasing
poutcome  categorical     4  0.423        None
month     categorical    12  0.334        None
contact   categorical     3  0.215        None
job       categorical    12  0.137        None

``quick.tables`` maps each column to its :func:`~kivi.woe.woe_table` result, and the ``iv`` of the summary is the sum of its ``iv`` column; :ref:`spec-adjusting` describes the other columns. The columns of ``frame`` are fitted unless ``columns`` names some of them. Leave the target out: :func:`~kivi.spec.fit_spec` raises an error if a column has the name of the ``target`` series.

Which columns are binned depends on their dtype. Numeric columns, apart from booleans, are binned; columns of any other dtype, such as strings, categories or booleans, keep their labels as groups. To keep integer codes as labels, convert the column to the ``category`` dtype before fitting. A column of dtype ``object`` that holds only numbers raises a warning, because each distinct number would become a group; convert it with ``pandas.to_numeric`` to bin it.

Choosing the binning of each column
-----------------------------------

``method``, ``bins``, ``special`` and ``options`` can each be a dict by column. Here ``balance`` is merged until its WOE is monotonic, ``pdays`` is split by a decision tree with the ``-1`` code ("not contacted before") in its own group, and ``age`` gets policy bands. A list of edges in ``bins`` is used as given; it must run from ``-inf`` to ``inf``, so that every future value falls into a bin:

>>> shortlist = ["balance", "pdays", "age", "poutcome", "contact", "housing", "job"]
>>> spec = fit_spec(
...     development,
...     development["target"],
...     columns=shortlist,
...     method={"balance": "monotonic", "pdays": "tree"},
...     bins={"balance": 4, "age": [-np.inf, 25, 35, 45, 55, 65, np.inf]},
...     special={"pdays": [-1]},
...     options={"pdays": {"min_bin_share": 0.1}},
... )
>>> spec
BinningSpec(columns=['balance', 'pdays', 'age', 'poutcome', 'contact', 'housing', 'job'])
>>> spec.edges["pdays"]
array([-inf, 100., 176., 192., 356.,  inf])
>>> spec.tables["pdays"][["total", "event_rate", "woe", "iv"]].round(3)
                total  event_rate    woe     iv
bin
-1               2475       0.092 -0.257  0.049
(-inf, 100.0]      95       0.495  2.010  0.235
(100.0, 176.0]    121       0.149  0.287  0.004
(176.0, 192.0]     53       0.509  2.069  0.140
(192.0, 356.0]    188       0.080 -0.414  0.009
(356.0, inf]       68       0.191  0.588  0.010

The special codes of a numeric column must be numbers, and infinite values must be special codes, as in :func:`~kivi.binning.bin_edges`. The methods are ``"quantile"`` and ``"uniform"`` for ``bin_edges`` and ``"chimerge"``, ``"tree"``, ``"ks"``, ``"monotonic"`` and ``"optimal"`` for the supervised functions. ``bins`` is passed as ``bins`` to ``bin_edges`` and as ``max_bins`` to the others, and ``options`` holds their remaining arguments, such as ``alpha``, ``min_bin_share`` or the ``trend`` of :func:`~kivi.binning.optimal_edges`. ``"monotonic"`` uses the ``smoothing`` of the specification, so its trend holds in the tables; ``"optimal"`` needs none, because each of its bins holds both classes. ``weights`` passes sample weights to every binning function and to :func:`~kivi.woe.woe_table`.

.. note::

   :func:`~kivi.spec.fit_spec` never re-bins a column on its own. The legacy ``WOEBatch`` lowered the number of bins until the WOE was monotonic; here the method and its options decide, and a column that should be monotonic is fitted with ``"monotonic"``.

.. _spec-category-groups:

Grouping categorical columns
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A categorical column keeps its labels unless ``method`` names it with ``"rare"``, which pools rare categories with :func:`~kivi.binning.category_groups`, or ``"chimerge"``, which merges categories with similar event rates with :func:`~kivi.binning.chimerge_groups`; see :ref:`category-groups`. ``bins`` is then the ``max_groups`` of ``"chimerge"``, ``special`` holds labels such as ``"unknown"``, which stay out of the grouping as groups of their own, and ``options`` the other arguments of the grouping function, such as ``min_share`` or ``min_group_share``. A string ``method`` applies to the numeric columns only, so a categorical column is grouped only when a dict names it:

>>> grouped = fit_spec(
...     development,
...     development["target"],
...     columns=["job", "education", "poutcome"],
...     method={"job": "chimerge", "education": "rare", "poutcome": "chimerge"},
...     special={"job": ["unknown"]},
...     options={"education": {"min_share": 0.1}, "poutcome": {"min_group_share": 0}},
... )
>>> grouped.groups["education"]
{'primary': 'primary', 'secondary': 'secondary', 'tertiary': 'tertiary', 'unknown': 'other'}
>>> grouped.tables["poutcome"][["total", "event_rate", "woe"]].round(3)
                total  event_rate    woe
bin
unknown          2475       0.092 -0.257
failure, other    442       0.154  0.326
success            83       0.627  2.548

``grouped.groups`` maps each grouped column to its dict from category to group, the result of the grouping function, and :meth:`~kivi.spec.BinningSpec.cut` and :meth:`~kivi.spec.BinningSpec.woe_transform` apply it. A category that the grouping does not map keeps its own label in ``cut``, so that :func:`~kivi.stability.psi_table` shows it as a new group, and gets the column's ``unseen`` policy in ``woe_transform``, which raises an error by default:

>>> new_job = monitoring.head(2).assign(job="astronaut")
>>> grouped.cut(new_job)["job"].tolist()
['astronaut', 'astronaut']
>>> grouped.woe_transform(new_job)
Traceback (most recent call last):
...
ValueError: column 'job': 2 value(s) have categories that its grouping does not map, ...

To change a grouping by hand, edit the dict and fit the column again with ``groups``, as :ref:`spec-adjusting` shows.

The specification records the special codes of a categorical column, so that :meth:`~kivi.spec.BinningSpec.summary` can tell their groups from the others; see :ref:`spec-adjusting`. ``special`` also takes the codes of a categorical column without a grouping. Its labels are its groups already, so the codes change no group, but the specification records them all the same:

>>> grouped.special["job"]
('unknown',)
>>> fit_spec(development, development["target"], columns=["contact"], special={"contact": ["unknown"]}).special
{'contact': ('unknown',)}

To give new categories the WOE of one of the groups, for example the group of rare categories, name it in ``unseen`` as ``{"group": label}``. :meth:`~kivi.spec.BinningSpec.cut` then assigns them to that group, and :meth:`~kivi.spec.BinningSpec.woe_transform` gives them its WOE, which follows the group when the column is fitted again. Missing values get it as well when the development sample had none:

>>> to_other = fit_spec(
...     development,
...     development["target"],
...     columns=["education"],
...     method={"education": "rare"},
...     options={"education": {"min_share": 0.1}},
...     unseen={"education": {"group": "other"}},
... )
>>> new_education = monitoring.head(2).assign(education=["doctorate", "primary"])
>>> to_other.cut(new_education)["education"].tolist()
['other', 'primary']
>>> to_other.woe_transform(new_education)["education"].round(3).tolist()
[-0.411, -0.348]

.. _spec-missing:

Putting missing values in a group
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Missing values form a group of their own in every column, whose WOE rests on its own counts, and no binning constraint such as ``min_bin_share`` applies to it. When few values are missing, that WOE is mostly noise. Here 30 balances of the development sample are missing, and their single event gives the missing group a WOE beyond that of every interval:

>>> gaps = development.assign(balance=development["balance"].mask(development.index % 100 == 0))
>>> separate = fit_spec(
...     gaps,
...     gaps["target"],
...     columns=["balance"],
...     method={"balance": "monotonic"},
...     bins={"balance": 4},
... )
>>> separate.tables["balance"][["total", "event_rate", "woe"]].round(3)
                 total  event_rate    woe
bin
(-inf, 68.25]      743       0.069 -0.577
(68.25, 195.15]    297       0.098 -0.193
(195.15, 889.0]    891       0.113 -0.026
(889.0, inf]      1039       0.160  0.371
NaN                 30       0.033 -1.336

``missing`` puts the missing values of a column in the group of a value instead. Here a missing balance counts as a zero balance:

>>> merged = fit_spec(
...     gaps,
...     gaps["target"],
...     columns=["balance"],
...     method={"balance": "monotonic"},
...     bins={"balance": 4},
...     missing={"balance": 0},
... )
>>> merged.tables["balance"][["total", "event_rate", "woe"]].round(3)
                 total  event_rate    woe
bin
(-inf, 68.25]      773       0.067 -0.599
(68.25, 195.15]    297       0.098 -0.193
(195.15, 889.0]    891       0.113 -0.026
(889.0, inf]      1039       0.160  0.371
>>> np.array_equal(merged.edges["balance"], separate.edges["balance"])
True

The edges and groupings are fitted without the missing values, as without ``missing``; only the table changes, and it is the table of ``gaps["balance"].fillna(0)``. :meth:`~kivi.spec.BinningSpec.cut` and :meth:`~kivi.spec.BinningSpec.woe_transform` put the missing values of every later sample in the same group, also when the development sample had none, so they never depend on the ``unseen`` policy:

>>> merged.cut(monitoring.head(2).assign(balance=[np.nan, 0.0]))["balance"].tolist()
[Interval(-inf, 68.25, closed='right'), Interval(-inf, 68.25, closed='right')]

The value of a numeric column is a number or one of its special codes, and that of a categorical column a category of its grouping or, without a grouping, one of its labels. Its group must have development observations. Which group takes the missing values is a modelling decision, such as treating a missing income as the lowest income, so kivi never chooses it from the event rates, which for a small missing group are mostly noise. ``missing_share`` in the summary points to the columns where the decision is worth making.

.. _spec-adjusting:

Reviewing and adjusting the bins
--------------------------------

Review the bins of every column before the specification goes into a model. :meth:`~kivi.spec.BinningSpec.summary` gives one row per column, computed from its table: the number of bins, including the groups of special codes and missing values, the information value and, for a numeric column, the :func:`~kivi.woe.woe_trend` of its intervals:

>>> summary = spec.summary()
>>> summary[["kind", "bins", "iv", "trend"]].round(3)
                 kind  bins     iv       trend
variable
balance       numeric     4  0.124  increasing
pdays         numeric     6  0.447   irregular
age           numeric     6  0.061    u_shaped
poutcome  categorical     4  0.423        None
contact   categorical     3  0.215        None
housing   categorical     2  0.108        None
job       categorical    12  0.137        None

The other columns describe the size of the bins. ``min_bin_share`` is the smallest share of the sample in an interval or a category, and ``min_bin_events`` the smallest number of events or non-events in one, as in the ``min_bin_events`` of :func:`~kivi.binning.optimal_edges`; a 0 means that the WOE of a bin rests on the smoothing. Both leave out the groups of missing values and special codes, whose shares are ``missing_share`` and ``special_share``. A column of ``missing`` has no missing group, so its ``missing_share`` is 0, and its missing values count in the ``min_*`` of the group that takes them:

>>> summary[["min_bin_share", "min_bin_events", "missing_share", "special_share"]].round(3)
          min_bin_share  min_bin_events  missing_share  special_share
variable
balance           0.050            14.0            0.0          0.000
pdays             0.018            13.0            0.0          0.825
age               0.016            14.0            0.0          0.000
poutcome          0.028            23.0            0.0            NaN
contact           0.060            25.0            0.0            NaN
housing           0.433           147.0            0.0            NaN
job               0.008             4.0            0.0            NaN

The special code -1 holds 82.5% of ``pdays``, and the oldest of the six ``age`` bands only 1.6% of the sample. ``spec`` records no special codes for its categorical columns, so their ``special_share`` is NaN and all their groups count in ``min_bin_share`` and ``min_bin_events``. A categorical column with codes in ``special``, such as ``job`` in :ref:`spec-category-groups`, is summarized like a numeric one: its group ``"unknown"`` holds 0.8% of the sample and is left out of the ``min_*`` columns:

>>> grouped.summary()[["min_bin_share", "min_bin_events", "missing_share", "special_share"]].round(3)
           min_bin_share  min_bin_events  missing_share  special_share
variable
job                0.070            44.0            0.0          0.008
education          0.042            10.0            0.0            NaN
poutcome           0.028            31.0            0.0            NaN

A ``special_share`` of NaN means that the specification records no special codes for the column, not that it has none. Specifications saved by kivi 1.11 or earlier never record the codes of categorical columns, so for them the column is NaN even when ``special`` named such codes in the fit; look up the size of such a group in the table of its column.

To change the bins of a column, fit it again on the development sample with new settings and put it in place of the old one with :meth:`~kivi.spec.BinningSpec.replace_columns`. Any method and option of :func:`~kivi.spec.fit_spec` can refit a column. Here ``age`` gets three bands, which keep its U shape with larger bins:

>>> bands = fit_spec(
...     development,
...     development["target"],
...     columns=["age"],
...     bins={"age": [-np.inf, 25, 60, np.inf]},
... )
>>> adjusted = spec.replace_columns(bands)
>>> adjusted.tables["age"][["total", "event_rate", "woe"]].round(3)
              total  event_rate    woe
bin
(-inf, 25.0]     80       0.225  0.794
(25.0, 60.0]   2843       0.108 -0.084
(60.0, inf]      77       0.312  1.239

The other columns keep their bins and their place. Because :func:`~kivi.spec.fit_spec` fits each column on its own, ``adjusted`` is the specification that a single call with these bins for ``age`` would have given. The specification does not record the sample weights, so a refit must pass the same ``weights``, ``special`` codes and ``missing`` values as the first fit.

The ``groups`` argument of :func:`~kivi.spec.fit_spec` gives a categorical column a grouping by hand: a dict from category to group, like the result of :func:`~kivi.binning.category_groups`. The specification keeps it, and :meth:`~kivi.spec.BinningSpec.cut` applies it to every sample. To change an automatic grouping, edit its dict and fit the column again with it. Here the customers with an unknown education join those with a primary education:

>>> moved = {**grouped.groups["education"], "unknown": "primary"}
>>> education = fit_spec(
...     development,
...     development["target"],
...     columns=["education"],
...     groups={"education": moved},
... )
>>> edited = grouped.replace_columns(education)
>>> edited.groups["education"]
{'primary': 'primary', 'unknown': 'primary', 'secondary': 'secondary', 'tertiary': 'tertiary'}
>>> edited.tables["education"]["total"]
bin
primary       573
secondary    1512
tertiary      915
Name: total, dtype: int64

The grouping must map every category of the development sample apart from missing values, special codes and categories whose rows all have zero weight, or :func:`~kivi.spec.fit_spec` raises an error. A special code that the grouping lacks becomes a group of its own, as in the automatic groupings. ``method``, ``bins`` and ``options`` must not name a column of ``groups``, and the ``unseen`` policy works as for the automatic groupings.

Grouping and encoding a sample
------------------------------

:meth:`~kivi.spec.BinningSpec.cut` groups every column of a sample, and :meth:`~kivi.spec.BinningSpec.woe_transform` replaces each group with its WOE. Both return the columns of the specification in its order, with the index of the sample:

>>> spec.cut(monitoring)[["balance", "pdays", "age", "job"]].head(3)
             balance pdays           age         job
3000  (125.7, 895.7]    -1  (35.0, 45.0]      admin.
3001   (-inf, 68.75]    -1  (35.0, 45.0]  management
3002    (895.7, inf]    -1  (25.0, 35.0]    services
>>> X_mon = spec.woe_transform(monitoring)
>>> X_mon.head(3).round(3)
      balance  pdays    age  poutcome  contact  housing    job
3000   -0.045 -0.257 -0.166    -0.257    0.206    0.333  0.052
3001   -0.587 -0.257 -0.166    -0.257   -0.917   -0.327  0.271
3002    0.358 -0.257 -0.032    -0.257    0.241   -0.327 -0.339

A column fitted as numeric must have a numeric dtype in every sample. Read as strings, the code ``"-1"`` would miss its special group, so ``cut`` and ``woe_transform`` raise an error instead; convert such a column with ``pandas.to_numeric``:

>>> spec.woe_transform(monitoring.assign(pdays=monitoring["pdays"].astype(str)))
Traceback (most recent call last):
...
ValueError: column 'pdays' was fitted as numeric but has dtype ...

A value whose group is not in its column's table, such as a new category, raises an error by default, so it never turns into a silent NaN:

>>> new = monitoring.head(2).assign(job="astronaut")
>>> spec.woe_transform(new)
Traceback (most recent call last):
...
ValueError: column 'job': 1 group(s) are not in table, such as 'astronaut'; ...

The ``unseen`` argument of :func:`~kivi.spec.fit_spec` sets a WOE for such values, for all columns or by column. The same holds for a special code or an interval that has no development observations, and for missing values when the development sample had none. A specification is immutable, so change the policy of a fitted one with ``dataclasses.replace``:

>>> lenient = dataclasses.replace(spec, unseen={**spec.unseen, "job": 0.0})
>>> lenient.woe_transform(new)["job"].tolist()
[0.0, 0.0]

Keeping the model variables
---------------------------

After variable selection, keep only the variables of the model before saving the specification for production:

>>> from kivi.selection import stepwise
>>> selected = stepwise(spec.woe_transform(development), development["target"])
>>> production = spec.select(selected)
>>> production
BinningSpec(columns=['balance', 'pdays', 'poutcome', 'contact', 'housing', 'job'])

``production.tables`` can be passed to :func:`~kivi.scorecard.points_table` as it is; see :doc:`scorecard`.

.. _spec-saving:

Saving and loading a specification
----------------------------------

:meth:`~kivi.spec.BinningSpec.to_json` writes the specification as JSON text, and :meth:`~kivi.spec.BinningSpec.from_json` reads it back into an equal specification that groups and encodes every sample identically. Two specifications are equal when their JSON text is the same, which includes the version of kivi that fitted them:

>>> text = production.to_json(indent=2)
>>> loaded = BinningSpec.from_json(text)
>>> loaded == production
True
>>> loaded.woe_transform(monitoring).equals(production.woe_transform(monitoring))
True

A specification saved by an earlier release of kivi loads and encodes as it did, but it differs from the same fit made today, because equality includes ``kivi_version``. To compare the content only, give the saved specification the version of the new one with ``dataclasses.replace``. Here ``saved`` stands for a file written by kivi 0.7.0:

>>> saved = dataclasses.replace(loaded, kivi_version="0.7.0")
>>> saved == production
False
>>> dataclasses.replace(saved, kivi_version=production.kivi_version) == production
True

Equality compares every digit, and NumPy picks its vectorized routines by the processor, so the same fit repeated on another computer can differ in the last digit of a WOE and then compare unequal.

:doc:`/api/compatibility` lists what later releases promise for saved files.

The same specification always gives the same text, so it can be kept under version control and compared. Labels are written as they are, including non-ASCII ones, so save the text as UTF-8:

.. code-block:: python

   from pathlib import Path

   Path("scorecard_spec.json").write_text(production.to_json(indent=2), encoding="utf-8")
   production = BinningSpec.from_json(Path("scorecard_spec.json").read_text(encoding="utf-8"))

:meth:`~kivi.spec.BinningSpec.to_dict` gives the same content as a dict. Each column is one entry of ``variables``:

>>> entry = production.to_dict()["variables"][1]
>>> entry["name"], entry["kind"], entry["unseen"], entry["special"]
('pdays', 'numeric', 'raise', [-1])
>>> entry["edges"]
[{'float': '-inf'}, 100.0, 176.0, 192.0, 356.0, {'float': 'inf'}]
>>> entry["table"][1]["bin"]
{'interval': [{'float': '-inf'}, 100.0], 'closed': 'right'}
>>> entry["table"][1]["woe"]
2.0098134623334465

.. plot::
   :alt: The pdays column from the development sample to the fitted specification, its JSON text, and a monitoring sample encoded with the loaded specification
   :caption: A specification from the fit to production, followed for ``pdays``. ``fit_spec`` fits the edges and the WOE table on the development sample, ``to_json`` writes them with the exact edges, and the specification loaded with ``from_json`` groups and encodes a monitoring sample in the same way.

   kd.figure_spec_roundtrip()

The format
----------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Content
   * - ``format``
     - Always ``"kivi.BinningSpec"``.
   * - ``format_version``
     - Version of the format, the lowest that holds the specification, so that earlier versions of kivi read it as well: 3 when a categorical column has special codes or a column has ``missing``, otherwise 2 when a column is grouped, and 1 otherwise. ``BinningSpec.FORMAT_VERSION`` is the newest version. A file with a newer version raises an error that asks for a newer kivi, instead of being read in part.
   * - ``kivi_version``
     - Version of kivi that fitted the specification.
   * - ``smoothing``
     - Smoothing of the WOE tables. It records the fit: changing it, for example with ``dataclasses.replace``, recomputes nothing.
   * - ``variables``
     - One entry per column, in order, with ``name``, ``kind`` (``"numeric"`` or ``"categorical"``), ``unseen`` (``"raise"``, a number or, for a grouped column, ``{"group": label}``) and ``table``, plus ``edges`` for numeric columns, ``special`` for numeric columns and for categorical columns with special codes, ``groups`` for grouped categorical columns and ``missing`` for the columns of ``missing``.
   * - ``special``
     - The list of the special codes of the column. Every numeric column has the key, possibly with an empty list, and a categorical column only when it has codes (format version 3).
   * - ``missing``
     - The value whose group takes the missing values of the column (format version 3). The table of such a column has no ``null`` group.
   * - ``groups``
     - One entry per group, in order, with its label ``group`` and the list of its ``categories``.
   * - ``table``
     - One entry per group with its label ``bin`` and the columns of :func:`~kivi.woe.woe_table`. An interval of a numeric column is written with the two exact edges that bound it. Encoding reads only ``bin`` and ``woe``; the other columns describe the fit and are loaded as written, with the same keys in every entry.

JSON has no infinite numbers and does not keep the types of labels apart in every language, so labels and edges are written as follows:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - JSON
   * - Strings, integers and booleans
     - As they are: ``"yes"``, ``1``, ``true``.
   * - Floats
     - With a decimal point or an exponent, such as ``1.0``, so that they stay apart from integers.
   * - Infinite numbers
     - ``{"float": "inf"}`` and ``{"float": "-inf"}``.
   * - Intervals
     - ``{"interval": [left, right], "closed": "right"}``.
   * - The missing group
     - ``null``.

Labels of categorical columns must be strings, integers, floats, booleans or intervals; :func:`~kivi.spec.fit_spec` rejects other labels, such as dates. :meth:`~kivi.spec.BinningSpec.from_json` checks every value and rejects ``NaN`` or ``Infinity`` in the text, so a damaged file fails with a message instead of encoding wrong values.

The interval labels of a table are those of ``pandas.cut``, which rounds their bounds for display. The file writes each interval of a numeric column with its two exact edges instead, and ``from_json`` turns them back into the labels of ``pandas.cut``:

>>> float(production.edges["balance"][2])
125.70000000000016
>>> production.tables["balance"].index[1]
Interval(68.75, 125.7, closed='right')
>>> production.to_dict()["variables"][0]["table"][1]["bin"]
{'interval': [68.75, 125.70000000000016], 'closed': 'right'}

.. note::

   Software outside kivi that reads the file should bin with ``edges``, match ``special`` codes before intervals as :func:`kivi.binning.cut` does, and find the row of each interval by its two edges. An interval without development observations has no row. Intervals are closed on the right. An infinite value that is not a special code falls into no group, and :meth:`~kivi.spec.BinningSpec.woe_transform` treats it as unseen. For a grouped column, look up the category of each value in ``groups`` and then the row of its group; a category that ``groups`` does not list is unseen. A missing value belongs to the row ``null``, or, when the column has ``missing``, to the group of that value.
