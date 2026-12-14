# Excel report export

Guide page: https://gchensy.github.io/kivi/en/user_guide/excel.html

`kivi.excel` writes formatted `.xlsx` workbooks from kivi's tables, specifications and charts without recalculating metrics or mutating inputs.

- **Optional dependencies.** Install `pip install "kivi[excel]"` (`xlsxwriter>=3.1`). Embedding figures (`charts=True` or `SheetWriter.add_figure`) also needs `matplotlib`: `pip install "kivi[excel,plot]"`.
- **Destinations.** Every export function accepts a path (`str` or `pathlib.Path`) or a writable binary stream such as `io.BytesIO`. Workbooks are buffered in memory, so an error leaves no partial file on disk.
- **Automatic semantic formatting (`semantic="auto"`).** Counts get `#,##0` (`#,##0.00` for fractional weights), rates/shares get `0.00%`, AUC/Gini/KS/WOE/IV/PSI/CSI get `0.0000`, `woe` gets diverging data bars, and `psi`/`csi` highlight `>= 0.25` in red and `0.10`–`0.25` in amber.
  - Because `monitoring.stability_table` and `monitoring.information_table` share the `period × variable` shape, pass `semantic="stability"` or `semantic="information"` explicitly when calling `write_table` directly (`monitoring_report` applies them automatically).
  - Override any column with `ColumnRule`, or pass `semantic=None` to disable automatic rules.

## One-step export and custom sheets

```python
import io
import matplotlib.pyplot as plt
from kivi.datasets import load_bank
from kivi.excel import ColumnRule, DataBar, ExcelReport, Theme, write_table, write_workbook
from kivi.plotting import woe_chart
from kivi.spec import fit_spec
from kivi.stability import comparison_table

data = load_bank()
dev, oot = data.iloc[:3000], data.iloc[3000:]
cols = ["age", "balance", "housing", "poutcome"]
spec = fit_spec(dev[cols], dev["target"], bins=4, unseen={c: 0.0 for c in cols})
comp = comparison_table(
    spec.cut(dev[cols])["age"], spec.cut(oot[cols])["age"], dev["target"], oot["target"]
)

# Single table and multi-sheet workbook with a clickable Contents sheet.
write_table(spec.tables["age"], io.BytesIO(), sheet_name="WOE_Age", totals=True)
write_workbook(
    {"Binning_Summary": spec.summary(), "Age_Comparison": comp},
    io.BytesIO(),
    include_toc=True,
)

# Custom multi-block sheet with a chart placed beside the table.
bars, line = woe_chart(spec.tables["age"])
with ExcelReport(io.BytesIO(), theme=Theme(zebra=True)) as report:
    ws = report.sheet("Age_Review", freeze_panes=(5, 1))
    ws.add_heading("Age Binning Review", subtitle="Development sample")
    ws.add_kv_block(
        {"Rows": len(dev), "Event Rate": float(dev["target"].mean())},
        formats={"Rows": "#,##0", "Event Rate": "0.00%"},
    )
    rng = ws.add_table(
        spec.tables["age"],
        totals=True,
        column_rules={"iv": ColumnRule(data_bar=DataBar(color="#2f5bd3"))},
    )
    ws.add_figure((bars, line), row=rng.first_row, col=rng.last_col + 2, scale=0.8)
plt.close(bars.figure)
```

## Scorecard and monitoring deliverables

```python
import pandas as pd
from kivi.calibration import assign_grades, calibration_table, master_scale
from kivi.excel import monitoring_report, scorecard_report
from kivi.metrics import gains_table, roc_table
from kivi.monitoring import information_table, monitoring_table, stability_table
from kivi.scorecard import ScorecardSpec
from kivi.selection import logistic_regression, vif

X_dev = spec.woe_transform(dev[cols])
model = logistic_regression(X_dev, dev["target"])
scale = master_scale([0.05, 0.15, 0.35], labels=["A", "B", "C"])
card = ScorecardSpec.from_model(
    spec, model.loc[cols, "coef"], float(model.loc["intercept", "coef"]),
    pdo=20, base_score=600, base_odds=50, scale=scale,
)
dev_pd, oot_pd = card.probability(dev[cols]), card.probability(oot[cols])

# Multi-sheet scorecard deliverable with clickable Overview sheet.
scorecard_report(
    io.BytesIO(),
    scorecard=card,
    model=model,
    vif=vif(X_dev),
    gains={"Dev": gains_table(dev_pd, dev["target"]), "OOT": gains_table(oot_pd, oot["target"])},
    roc={"Dev": roc_table(dev_pd, dev["target"]), "OOT": roc_table(oot_pd, oot["target"])},
    calibration=calibration_table(assign_grades(oot_pd, scale), oot["target"], oot_pd),
    comparison={"age": comp},
    metadata={"Model": "Bank Scorecard"},
    charts=True,
)

# Multi-sheet monitoring deliverable by period.
period = pd.Series(pd.period_range("2025-01", periods=3, freq="M")[oot.index % 3], index=oot.index)
oot_groups = spec.cut(oot[cols])
monitoring_report(
    io.BytesIO(),
    monitoring=monitoring_table(oot_pd, period, oot["target"], reference_score=dev_pd, bins=5),
    stability=stability_table(oot_groups, period, reference_groups=spec.cut(dev[cols])),
    information=information_table(oot_groups, oot["target"], period),
    charts=True,
)
```

- **Safe output.** Missing data cells write as blank styled cells (not `#NUM!`), formula/number coercion on strings is disabled (codes like `"-1"` or `"00123"` stay text), and column widths account for CJK characters.
- **Localization.** Pass `sheet_names={...}` to `scorecard_report` or `monitoring_report` to rename default tabs while keeping Overview hyperlinks valid.
- **Not a scoring engine.** `kivi.excel` never compiles specs into Excel formulas; keep production scoring in `BinningSpec`/`ScorecardSpec` JSON.
