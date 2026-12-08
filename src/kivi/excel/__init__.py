"""Styled Excel report export for kivi's result tables and charts.

``write_table`` and ``write_workbook`` export one or several tables in a
single call with automatic kivi semantic number formats, conditional
formatting and CJK-aware column widths. ``ExcelReport`` and ``SheetWriter``
compose multi-block worksheets with headings, key-value summaries, grouped
tables, internal links and embedded ``kivi.plotting`` figures.
``scorecard_report`` and ``monitoring_report`` assemble multi-sheet
deliverable workbooks directly from kivi tables and specifications.

``xlsxwriter`` is an optional dependency imported lazily when a workbook is
created. Install it with ``pip install "kivi[excel]"``; add ``plot`` to embed
charts with ``pip install "kivi[excel,plot]"``.
"""

from ._reports import monitoring_report, scorecard_report
from ._rules import CellRange, ColorScale, ColumnRule, DataBar, Theme, ThresholdRule
from ._writer import ExcelReport, SheetWriter, write_table, write_workbook

__all__ = [
    "CellRange",
    "ColorScale",
    "ColumnRule",
    "DataBar",
    "Theme",
    "ThresholdRule",
    "ExcelReport",
    "SheetWriter",
    "write_table",
    "write_workbook",
    "scorecard_report",
    "monitoring_report",
]
