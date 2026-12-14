Excel export
============

.. module:: kivi.excel

Export kivi's result tables, specifications and charts to formatted ``.xlsx`` workbooks. :func:`~kivi.excel.write_table` and :func:`~kivi.excel.write_workbook` write one or several tables in a single call, :class:`~kivi.excel.ExcelReport` and :class:`~kivi.excel.SheetWriter` compose custom multi-block sheets with headings, summaries, links and figures, and :func:`~kivi.excel.scorecard_report` and :func:`~kivi.excel.monitoring_report` assemble multi-sheet scorecard and monitoring deliverables. ``xlsxwriter`` is an optional dependency: install it with ``pip install "kivi[excel]"``, or ``pip install "kivi[excel,plot]"`` to embed charts.

See :doc:`/user_guide/excel` for examples and semantic formatting rules.

.. autosummary::

   CellRange
   ColorScale
   ColumnRule
   DataBar
   Theme
   ThresholdRule
   ExcelReport
   SheetWriter
   write_table
   write_workbook
   scorecard_report
   monitoring_report

.. autoclass:: CellRange
   :members: data_first_row, data_last_row
   :member-order: bysource

.. autoclass:: ColorScale

.. autoclass:: ColumnRule

.. autoclass:: DataBar

.. autoclass:: Theme

.. autoclass:: ThresholdRule

.. autoclass:: ExcelReport
   :members: sheet, close
   :member-order: bysource

.. autoclass:: SheetWriter
   :members: name, next_row, advance, add_heading, add_note, add_kv_block, add_table, add_grouped_tables, add_figure, add_image, add_link
   :member-order: bysource

.. autofunction:: write_table

.. autofunction:: write_workbook

.. autofunction:: scorecard_report

.. autofunction:: monitoring_report

.. testcleanup::

   import matplotlib.pyplot as plt

   plt.close("all")
