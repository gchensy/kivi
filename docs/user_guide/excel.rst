Excel export
============

Credit risk reviews and monthly monitoring committees often expect formatted ``.xlsx`` workbooks alongside code and JSON specifications. :mod:`kivi.excel` exports the tables and specifications returned by the other modules — after :doc:`scorecard`, :doc:`monitoring` and :doc:`plotting` — without recalculating statistics or mutating inputs.

:func:`~kivi.excel.write_table` and :func:`~kivi.excel.write_workbook` export one or several tables in a single call. :class:`~kivi.excel.ExcelReport` and :class:`~kivi.excel.SheetWriter` build custom multi-block sheets with headings, key-value blocks, grouped tables, hyperlinks and embedded figures, returning a :class:`~kivi.excel.CellRange` for each block. :class:`~kivi.excel.Theme`, :class:`~kivi.excel.ColumnRule`, :class:`~kivi.excel.DataBar`, :class:`~kivi.excel.ColorScale` and :class:`~kivi.excel.ThresholdRule` control typography, colors and conditional formatting. :func:`~kivi.excel.scorecard_report` and :func:`~kivi.excel.monitoring_report` assemble multi-sheet deliverables directly from kivi artifacts.

``xlsxwriter`` (3.1 or newer) is an optional dependency imported lazily when a workbook is created; install it with ``pip install "kivi[excel]"``. Embedding figures also uses matplotlib, which ``pip install "kivi[excel,plot]"`` installs.

One-step export
---------------

Every export function accepts a file path (``str`` or ``pathlib.Path``) or a writable binary stream such as ``io.BytesIO``. The examples below write to ``io.BytesIO`` and inspect the workbook archive directly.

>>> import io
>>> import zipfile
>>> from kivi.datasets import load_bank
>>> from kivi.excel import write_table, write_workbook
>>> from kivi.metrics import gains_table
>>> from kivi.spec import fit_spec
>>> from kivi.stability import comparison_table
>>> data = load_bank()
>>> dev, oot = data.iloc[:3000], data.iloc[3000:]
>>> spec = fit_spec(dev[["age", "balance", "housing", "poutcome"]], dev["target"], bins=4)
>>> buf = io.BytesIO()
>>> write_table(spec.tables["age"], buf, sheet_name="WOE_Age", totals=True)
>>> buf.getvalue()[:2]
b'PK'

:func:`~kivi.excel.write_workbook` writes a mapping of named tables to separate worksheets and can prepend a clickable ``Contents`` index sheet with ``include_toc=True``:

>>> dev_age = spec.cut(dev[["age", "balance", "housing", "poutcome"]])["age"]
>>> oot_age = spec.cut(oot[["age", "balance", "housing", "poutcome"]])["age"]
>>> comp = comparison_table(dev_age, oot_age, dev["target"], oot["target"])
>>> wb_buf = io.BytesIO()
>>> write_workbook(
...     {"Binning_Summary": spec.summary(), "Age_Comparison": comp},
...     wb_buf,
...     include_toc=True,
... )
>>> with zipfile.ZipFile(io.BytesIO(wb_buf.getvalue())) as zf:
...     "xl/workbook.xml" in zf.namelist()
True

Semantic formatting and overrides
---------------------------------

By default (``semantic="auto"``), :mod:`kivi.excel` inspects a table's index name, column names and values to choose Excel number formats and conditional formatting that match :doc:`/api/compatibility`:

* Counts (``total``, ``event``, ``non_event``, ``reference_count``, ``current_count``) use ``#,##0`` when all values are integers and ``#,##0.00`` for fractional frequency weights.
* Shares, rates and probabilities (``*_share``, ``*_rate``, ``share_diff``, ``event_rate_diff``, ``probability``, ``lgd``) use ``0.00%`` (and ``0.000%`` on a master scale whose smallest positive PD is below 0.1%).
* Discrimination and divergence metrics (``ks``, ``auc``, ``gini``, ``woe``, ``iv``, ``psi``, ``csi``) use four decimal places (``0.0000``), keeping the decimal scale of kivi and :doc:`plotting`.
* ``woe`` and ``*_woe`` columns receive solid diverging data bars (blue positive, amber negative, midpoint axis); ``total_share``, ``iv`` and ``ks`` receive accent data bars; ``psi`` and ``csi`` highlight ``>= 0.25`` in red (evaluated first with ``stop_if_true=True``) and ``0.10`` to ``0.25`` in amber.
* Matrix tables (correlation matrices, vintage tables, transition matrices and lifetime transition PDs) receive whole-matrix color scales; transition matrices also detect proportions versus counts and bold diagonal cells.

Because :func:`~kivi.monitoring.stability_table` and :func:`~kivi.monitoring.information_table` share the ``period`` index and ``variable`` column axis, ``semantic="auto"`` formats them neutrally as ``0.0000`` without thresholds. Pass ``semantic="stability"`` for PSI alerts or ``semantic="information"`` for an IV color scale (which :func:`~kivi.excel.monitoring_report` applies automatically).

Override any column with :class:`~kivi.excel.ColumnRule`, or pass ``semantic=None`` to disable automatic rules. Setting ``thresholds=()`` or ``data_bar=False`` suppresses an automatic conditional format:

>>> from kivi.excel import ColumnRule, DataBar, Theme
>>> ov_buf = io.BytesIO()
>>> write_table(
...     comp,
...     ov_buf,
...     column_rules={
...         "psi": ColumnRule(num_format="0.000", thresholds=()),
...         "reference_iv": ColumnRule(data_bar=DataBar(color="#2f5bd3")),
...     },
...     theme=Theme(zebra=False),
... )
>>> len(ov_buf.getvalue()) > 0
True

Building custom reports
-----------------------

Use :class:`~kivi.excel.ExcelReport` as a context manager to combine headings, key-value summaries, tables, grouped tables, internal links and charts on one or more sheets. Each writing method of :class:`~kivi.excel.SheetWriter` advances ``next_row`` and returns a :class:`~kivi.excel.CellRange` so a chart can sit cleanly beside a table.

:meth:`SheetWriter.add_figure <kivi.excel.SheetWriter.add_figure>` accepts a matplotlib ``Figure``, an ``Axes``, or the ``(Axes, Axes)`` pair returned by :func:`~kivi.plotting.woe_chart` and :func:`~kivi.plotting.comparison_chart`. It never closes or mutates the caller's figure:

>>> import matplotlib.pyplot as plt
>>> from kivi.excel import ExcelReport
>>> from kivi.plotting import woe_chart
>>> report_buf = io.BytesIO()
>>> bars, line = woe_chart(spec.tables["age"])
>>> with ExcelReport(report_buf) as report:
...     ws = report.sheet("Age_Review", freeze_panes=(5, 1))
...     _ = ws.add_heading("Age Binning Review", subtitle="Development sample")
...     _ = ws.add_kv_block(
...         {"Sample": "Dev", "Rows": len(dev), "Event Rate": float(dev["target"].mean())},
...         formats={"Rows": "#,##0", "Event Rate": "0.00%"},
...     )
...     rng = ws.add_table(spec.tables["age"], totals=True)
...     _ = ws.add_figure((bars, line), row=rng.first_row, col=rng.last_col + 2, scale=0.8)
>>> plt.close(bars.figure)
>>> rng.data_first_row, rng.data_last_row
(7, 10)

:meth:`SheetWriter.add_image <kivi.excel.SheetWriter.add_image>` embeds existing PNG or JPEG bytes or files without requiring matplotlib or Pillow. Column widths are estimated automatically using East Asian character widths so CJK headings and labels are not truncated.

Scorecard and monitoring reports
--------------------------------

:func:`~kivi.excel.scorecard_report` and :func:`~kivi.excel.monitoring_report` assemble complete multi-sheet workbooks with an ``Overview`` directory of clickable internal links and one sheet per supplied artifact. Both default to ``charts=False`` so they run with ``kivi[excel]`` alone; pass ``charts=True`` (with ``kivi[excel,plot]`` installed) to embed matching :mod:`kivi.plotting` figures and close every temporary figure automatically.

>>> from kivi.calibration import assign_grades, calibration_table, master_scale
>>> from kivi.excel import monitoring_report, scorecard_report
>>> from kivi.metrics import roc_table
>>> from kivi.monitoring import monitoring_table
>>> from kivi.scorecard import ScorecardSpec
>>> from kivi.selection import logistic_regression, vif
>>> cols = ["age", "balance", "housing", "poutcome"]
>>> binning = fit_spec(dev[cols], dev["target"], bins=4, unseen={c: 0.0 for c in cols})
>>> X_dev = binning.woe_transform(dev[cols])
>>> model = logistic_regression(X_dev, dev["target"])
>>> scale = master_scale([0.05, 0.15, 0.35], labels=["A", "B", "C"])
>>> card = ScorecardSpec.from_model(
...     binning,
...     model.loc[cols, "coef"],
...     float(model.loc["intercept", "coef"]),
...     pdo=20,
...     base_score=600,
...     base_odds=50,
...     scale=scale,
... )
>>> dev_pd = card.probability(dev[cols])
>>> oot_pd = card.probability(oot[cols])
>>> sc_buf = io.BytesIO()
>>> scorecard_report(
...     sc_buf,
...     scorecard=card,
...     correlation=X_dev.corr(),
...     model=model,
...     vif=vif(X_dev),
...     gains={"Dev": gains_table(dev_pd, dev["target"]), "OOT": gains_table(oot_pd, oot["target"])},
...     roc={"Dev": roc_table(dev_pd, dev["target"]), "OOT": roc_table(oot_pd, oot["target"])},
...     calibration=calibration_table(assign_grades(oot_pd, scale), oot["target"], oot_pd),
...     comparison={"age": comp},
...     metadata={"Model": "Bank Scorecard"},
...     charts=False,
... )
>>> sc_buf.getvalue()[:2]
b'PK'

Pass ``sheet_names`` to rename any default sheet (for example into Chinese) while keeping every internal overview link valid.

Missing values
--------------

* Missing values (``NaN``, ``None``, ``pd.NA``, ``pd.NaT``) in data cells are written as blank styled cells rather than ``#NUM!``, keeping zebra fills and borders intact.
* Missing labels in an index column (such as the missing-value bin of :func:`~kivi.woe.woe_table`) are written as ``"NaN"``, matching :mod:`kivi.plotting`.
* Infinite values (such as the leading ``inf`` threshold of :func:`~kivi.metrics.roc_table`) are written as ``"inf"`` and ``"-inf"`` text, and ``pandas.Interval``, ``pandas.Period`` and timezone-aware timestamps are written as strings.
* MultiIndex rows are expanded into leftmost columns with repeated outer labels and no merged cells, so Excel filters and pivot tables work directly.
* Formula and number coercion on strings is disabled (``strings_to_formulas=False``, ``strings_to_numbers=False``, ``strings_to_urls=False``), preventing formula injection and preserving string codes such as ``"-1"`` or ``"00123"``.

Limits
------

* :mod:`kivi.excel` writes new ``.xlsx`` workbooks only; it does not read or edit existing templates in place.
* Charts are embedded as PNG images from :mod:`kivi.plotting` rather than native Excel XML chart objects, keeping visuals identical across Excel, WPS and LibreOffice.
* Export functions never compile :class:`~kivi.spec.BinningSpec` or :class:`~kivi.scorecard.ScorecardSpec` into Excel formulas and never recalculate risk metrics from raw data; keep production scoring in the versioned JSON specifications.

Errors and warnings
-------------------

* Creating a workbook without ``xlsxwriter`` raises ``ImportError`` suggesting ``pip install "kivi[excel]"``. Calling :meth:`~kivi.excel.SheetWriter.add_figure` or setting ``charts=True`` without matplotlib raises ``ImportError`` suggesting ``pip install "kivi[excel,plot]"``.
* Sheet names longer than 31 characters, containing forbidden characters (``\ / ? * [ ] :``), starting or ending with an apostrophe, or duplicating an existing sheet name (ignoring case) raise ``ValueError``.
* Inputs are validated before writing and workbooks are buffered in memory until normal close, so an error inside a ``with ExcelReport(path):`` block leaves no partial or corrupt file on disk.

.. testcleanup::

   import matplotlib.pyplot as plt

   plt.close("all")
