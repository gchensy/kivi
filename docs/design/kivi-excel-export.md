# `kivi[excel]` Export Module Design Record

> **Status**: Approved & implemented (all 5 Option A recommendations approved)  
> **Baseline**: `kivi` 1.12.0+ (Python >= 3.11, NumPy >= 1.24, pandas >= 2.0)

## Approved Decisions

1. **Engine**: `xlsxwriter>=3.1` as the sole write engine (`excel = ["xlsxwriter>=3.1"]` in `pyproject.toml`, also added to `docs` extra). Pure Python, zero transitive dependencies, zero `Pillow` requirement for embedding PNG/JPEG figures, native Excel 2010+ `x14` solid and diverging data bars, and byte-for-byte deterministic ZIP output. Imported lazily inside `src/kivi/excel/_writer.py` behind internal `typing.Protocol` definitions with a single `# type: ignore[import-untyped]`.
2. **Dependency direction**: Pure unidirectional (`kivi.excel` imports from `kivi.*`; no `.to_excel()` methods added on `BinningSpec` or `ScorecardSpec`).
3. **Metric number format**: `ks`, `validation_ks`, `auc`, `validation_auc`, `gini`, `validation_gini` default to decimal `0.0000` (matching `kivi` and `kivi.plotting`); `*_rate`, `*_share`, `share`, `share_diff`, `event_rate_diff` and probability columns default to `0.00%` (`0.000%` on `master_scale` when any positive PD is `< 0.001`).
4. **Worksheet table structure**: Styled cell range with optional `autofilter` and `freeze_header` (no Excel ListObject), natively supporting single- and multi-level indices (unmerged repeated outer labels), grouped stacking, summary total rows, and non-unique or multi-level column headers.
5. **Report templates & `charts` default**: Ship both `scorecard_report` and `monitoring_report` with `charts: bool = False` by default. Setting `charts=True` embeds matching `kivi.plotting` figures and raises a clear `ImportError` naming `kivi[excel,plot]` if `matplotlib` is absent.

## Architecture (`src/kivi/excel/`)

```text
src/kivi/excel/
├── __init__.py   # Exports the 12 public symbols in __all__; zero external imports
├── _rules.py     # Frozen dataclasses (CellRange, DataBar, ColorScale, ThresholdRule,
│                 # ColumnRule, Theme) and semantic detection/mapping registry
├── _layout.py    # Pure-Python sheet name checks, internal URL escaping, CJK width
│                 # estimation, safe cell normalization and PNG/JPEG header sizing
├── _writer.py    # Single lazy-import boundary for xlsxwriter/matplotlib;
│                 # ExcelReport, SheetWriter, write_table, write_workbook
└── _reports.py   # Ready-to-use scorecard_report and monitoring_report templates
```

### Public `__all__` (12 symbols)

- Configuration & geometry: `CellRange`, `ColorScale`, `ColumnRule`, `DataBar`, `Theme`, `ThresholdRule`
- Core builder & one-step writers: `ExcelReport`, `SheetWriter`, `write_table`, `write_workbook`
- Multi-sheet templates: `scorecard_report`, `monitoring_report`

## Key Engineering Guarantees

- **Zero import-time optional dependencies**: `import kivi.excel` imports neither `xlsxwriter` nor `matplotlib`. Exporting tables with `charts=False` never imports `matplotlib`.
- **Fail-fast & atomic output**: Arguments are validated before touching disk; `ExcelReport` buffers the workbook in memory (`in_memory=True`) and writes to the target path or stream only on clean `close()` / normal `__exit__`, leaving zero partial or corrupt `.xlsx` files on error.
- **Deterministic output**: Fixed default `created=datetime(2025, 1, 1, 0, 0, 0)`, explicit number formats, and disabled string coercion (`strings_to_formulas=False`, `strings_to_numbers=False`, `strings_to_urls=False`), blocking formula injection and preserving codes such as `"-1"` or `"00123"`.
- **Safe kivi type handling**: `pd.Interval`, `pd.Period` and timezone-aware timestamps render as explicit strings; tz-naive datetimes/dates write as Excel dates; `NaN`/`NaT`/`pd.NA` render as blank data cells (never `#NUM!`) and `"NaN"` in index columns; `±inf` render as `"inf"` / `"-inf"`.
- **Semantic rules & disambiguation**:
  - Covers all `docs/api/compatibility.rst` tables including `kivi.stability.comparison_table` (`semantic="comparison"`).
  - `stability_table` and `information_table` share `index.name == "period"` and `columns.name == "variable"`, so `semantic="auto"` formats them neutrally as `0.0000` while explicit `semantic="stability"` (or `monitoring_report(stability=...)`) adds PSI alerts and `semantic="information"` (or `monitoring_report(information=...)`) adds an IV color scale.
  - PSI/CSI threshold rules place `>= 0.25` (alert red, `stop_if_true=True`) BEFORE `between (0.10, 0.25)` (warning amber) so that `0.25` resolves to the alert tier despite Excel's closed `between` bounds.
  - `add_figure` natively accepts `Figure`, `Axes`, and the `(Axes, Axes)` pairs returned by `kivi.plotting.woe_chart` and `kivi.plotting.comparison_chart` without mutating or closing caller figures. Internally generated report figures are closed immediately after embedding.
- **Pure-stdlib OOXML verification**: `tests/test_excel.py` inspects the ZIP archive and OOXML XML directly with `zipfile` and `xml.etree.ElementTree`, requiring no `openpyxl` dependency in `kivi[test]`.

## Non-Goals

- Reading or in-place editing of existing `.xlsx` templates.
- Native Excel XML Chart objects (superseded by `kivi.plotting` PNG embedding).
- Compiling `BinningSpec` or `ScorecardSpec` into Excel formulas (production scoring uses versioned JSON).
- Recomputing risk statistics inside export functions.
- Exporting PDF, HTML, PPTX or Word documents, or adding `seaborn` / `Pillow` dependencies.
