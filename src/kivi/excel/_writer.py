"""Lazy xlsxwriter / matplotlib adapter, ExcelReport, SheetWriter and one-step writers."""

import datetime
import io
import math
import os
import pathlib
import typing
from collections import abc

import pandas as pd

from .. import _validation
from . import _layout, _rules

if typing.TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

_FigureLike: typing.TypeAlias = (
    "matplotlib.figure.Figure | matplotlib.axes.Axes "
    "| tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]"
)

_INSTALL_EXCEL = 'kivi.excel needs xlsxwriter; install it with pip install "kivi[excel]"'
_INSTALL_PLOT = (
    'kivi.excel needs matplotlib to embed charts; install it with pip install "kivi[excel,plot]"'
)
_DEFAULT_CREATED = datetime.datetime(2025, 1, 1, 0, 0, 0)
_HEADING_SIZES: dict[int, int] = {1: 4, 2: 2, 3: 1}
_HEADING_HEIGHTS: dict[int, float] = {1: 24.0, 2: 20.0, 3: 18.0}


class _FormatProto(typing.Protocol):
    """Minimal protocol for an xlsxwriter Format handle."""


class _WorksheetProto(typing.Protocol):
    """Minimal protocol for an xlsxwriter Worksheet."""

    def write_string(
        self, row: int, col: int, string: str, cell_format: _FormatProto | None = None
    ) -> int: ...

    def write_number(
        self, row: int, col: int, number: float, cell_format: _FormatProto | None = None
    ) -> int: ...

    def write_boolean(
        self, row: int, col: int, boolean: bool, cell_format: _FormatProto | None = None
    ) -> int: ...

    def write_datetime(
        self,
        row: int,
        col: int,
        date: datetime.date | datetime.datetime,
        cell_format: _FormatProto | None = None,
    ) -> int: ...

    def write_blank(
        self, row: int, col: int, blank: None, cell_format: _FormatProto | None = None
    ) -> int: ...

    def write_url(
        self,
        row: int,
        col: int,
        url: str,
        cell_format: _FormatProto | None = None,
        string: str | None = None,
    ) -> int: ...

    def set_row(self, row: int, height: float | None = None) -> int: ...

    def set_column(self, first_col: int, last_col: int, width: float | None = None) -> int: ...

    def freeze_panes(self, row: int, col: int) -> None: ...

    def autofilter(self, first_row: int, first_col: int, last_row: int, last_col: int) -> None: ...

    def hide_gridlines(self, option: int = 1) -> None: ...

    def conditional_format(
        self,
        first_row: int,
        first_col: int,
        last_row: int,
        last_col: int,
        options: dict[str, typing.Any],
    ) -> int: ...

    def insert_image(
        self,
        row: int,
        col: int,
        filename: str,
        options: dict[str, typing.Any] | None = None,
    ) -> int: ...


class _WorkbookProto(typing.Protocol):
    """Minimal protocol for an xlsxwriter Workbook."""

    def add_worksheet(self, name: str | None = None) -> _WorksheetProto: ...

    def add_format(self, properties: dict[str, typing.Any] | None = None) -> _FormatProto: ...

    def set_properties(self, properties: dict[str, typing.Any]) -> None: ...

    def close(self) -> None: ...


def _open_workbook(stream: io.BytesIO) -> _WorkbookProto:
    """Import xlsxwriter lazily and create a deterministic in-memory workbook."""
    try:
        import xlsxwriter  # type: ignore[import-untyped]  # xlsxwriter ships no type stubs
    except ImportError as error:
        raise ImportError(_INSTALL_EXCEL) from error
    options: dict[str, object] = {
        "in_memory": True,
        "strings_to_formulas": False,
        "strings_to_numbers": False,
        "strings_to_urls": False,
    }
    return typing.cast(_WorkbookProto, xlsxwriter.Workbook(stream, options))


def require_matplotlib() -> typing.Any:
    """Import matplotlib.pyplot lazily, or raise an ImportError naming ``kivi[excel,plot]``."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(_INSTALL_PLOT) from error
    return plt


def _resolve_figure(figure: object) -> "matplotlib.figure.Figure":
    """Extract a matplotlib Figure from a Figure, Axes or same-figure ``(Axes, Axes)`` pair."""
    try:
        import matplotlib.axes
        import matplotlib.figure
    except ImportError as error:
        raise ImportError(_INSTALL_PLOT) from error
    if isinstance(figure, matplotlib.figure.Figure):
        return figure
    if isinstance(figure, matplotlib.axes.Axes):
        if figure.figure is None:
            raise ValueError("figure Axes is not attached to a matplotlib Figure")
        return typing.cast("matplotlib.figure.Figure", figure.figure)
    if (
        isinstance(figure, tuple)
        and len(figure) == 2
        and isinstance(figure[0], matplotlib.axes.Axes)
        and isinstance(figure[1], matplotlib.axes.Axes)
    ):
        first, second = figure
        if first.figure is None or first.figure is not second.figure:
            raise ValueError("Axes in a pair must belong to the same matplotlib Figure")
        return typing.cast("matplotlib.figure.Figure", first.figure)
    raise ValueError(
        "figure must be a matplotlib Figure, an Axes or a pair of Axes from one Figure, "
        f"got {type(figure).__name__}"
    )


def _check_target(
    target: str | os.PathLike[str] | typing.BinaryIO,
) -> tuple[pathlib.Path | None, typing.BinaryIO | None]:
    """Validate `target` as a file path or writable binary stream."""
    if isinstance(target, (str, os.PathLike)):
        raw = os.fspath(target)
        if not raw:
            raise ValueError("target path must not be empty")
        path = pathlib.Path(raw)
        if path.exists() and path.is_dir():
            raise ValueError(
                f"target path must be a file, not a directory: {_validation.shown(str(path))}"
            )
        return path, None
    if callable(getattr(target, "write", None)):
        return None, target
    raise ValueError(
        f"target must be a file path or a writable binary stream, got {type(target).__name__}"
    )


def _check_theme(theme: _rules.Theme | None) -> _rules.Theme:
    """Return `theme` or `DEFAULT_THEME`, rejecting other types."""
    if theme is None:
        return _rules.DEFAULT_THEME
    if not isinstance(theme, _rules.Theme):
        raise ValueError(f"theme must be a Theme or None, got {type(theme).__name__}")
    return theme


def _check_column_rules(
    column_rules: abc.Mapping[str, _rules.ColumnRule] | None,
) -> dict[str, _rules.ColumnRule]:
    """Validate an optional mapping of column name to `ColumnRule`."""
    if column_rules is None:
        return {}
    if not isinstance(column_rules, abc.Mapping):
        raise ValueError(
            f"column_rules must be a mapping of column name to ColumnRule, got "
            f"{type(column_rules).__name__}"
        )
    validated: dict[str, _rules.ColumnRule] = {}
    for key, value in column_rules.items():
        if not isinstance(key, str):
            raise ValueError(
                f"column_rules keys must be strings, got {_validation.shown_argument(key)}"
            )
        if not isinstance(value, _rules.ColumnRule):
            raise ValueError(
                f"column_rules[{_validation.shown(key)}] must be a ColumnRule, got "
                f"{type(value).__name__}"
            )
        validated[key] = value
    return validated


def _check_row_col(row: int | None, col: int, default_row: int) -> tuple[int, int]:
    """Validate optional 0-based `row` and `col` anchors."""
    resolved_row = default_row if row is None else _rules._check_non_negative_int(row, "row")
    resolved_col = _rules._check_non_negative_int(col, "col")
    return resolved_row, resolved_col


def _read_image_bytes(
    source: str | os.PathLike[str] | bytes | typing.BinaryIO,
) -> tuple[bytes, str]:
    """Read raw image bytes and a synthetic filename for xlsxwriter."""
    if isinstance(source, bytes):
        data = source
        name = "image.png"
    elif isinstance(source, (str, os.PathLike)):
        path = pathlib.Path(os.fspath(source))
        data = path.read_bytes()
        name = path.name or "image.png"
    elif callable(getattr(source, "read", None)):
        raw = source.read()
        if not isinstance(raw, bytes):
            raise ValueError(f"image stream must yield bytes, got {type(raw).__name__}")
        data = raw
        name = "image.png"
    else:
        raise ValueError(
            f"source must be a file path, bytes or a binary stream, got {type(source).__name__}"
        )
    if not data:
        raise ValueError("image source must not be empty")
    return data, name


class ExcelReport:
    """Multi-sheet Excel report builder with automatic kivi formatting.

    Manages an in-memory ``xlsxwriter`` workbook, shared cell format pool,
    theme and worksheets. Use as a context manager so that column widths are
    applied and the workbook is flushed cleanly on exit; if an exception is
    raised inside the ``with`` block, the target file or stream is left
    untouched.

    Parameters
    ----------
    target : str, os.PathLike or binary file-like
        Output ``.xlsx`` path or writable binary stream such as `io.BytesIO`.
    theme : Theme, optional
        Visual theme for fonts, colors and width bounds. Uses the default
        `Theme` aligned with `kivi.plotting` when omitted.
    auto_format : bool, default True
        Whether `SheetWriter.add_table` applies kivi semantic number formats
        and conditional formatting automatically.
    created : datetime.datetime, optional
        Fixed workbook creation timestamp for byte-for-byte deterministic
        output. Defaults to ``2025-01-01 00:00:00``. Pass ``None`` to let
        ``xlsxwriter`` use the current UTC time.

    Raises
    ------
    ImportError
        If ``xlsxwriter`` is not installed.
    ValueError
        If `target`, `theme`, `auto_format` or `created` is invalid.

    See Also
    --------
    SheetWriter : Writes headings, tables, figures and links onto a sheet.
    write_table : Write one DataFrame or Series to a workbook in one call.
    write_workbook : Write a mapping of named tables in one call.
    scorecard_report : Multi-sheet scorecard development and validation report.
    monitoring_report : Multi-sheet periodic monitoring and vintage report.

    Notes
    -----
    Strings are written with ``strings_to_formulas=False``,
    ``strings_to_numbers=False`` and ``strings_to_urls=False`` so category
    labels such as ``"-1"`` or ``"=A1"`` are never coerced to numbers or
    evaluated as Excel formulas.

    Examples
    --------
    >>> import io
    >>> import pandas as pd
    >>> from kivi.excel import ExcelReport
    >>> buf = io.BytesIO()
    >>> with ExcelReport(buf) as report:
    ...     ws = report.sheet("Summary")
    ...     _ = ws.add_heading("Risk Review")
    ...     tbl = pd.DataFrame({"total": [100, 200]}, index=pd.Index(["a", "b"], name="bin"))
    ...     _ = ws.add_table(tbl)
    >>> buf.getvalue()[:2]
    b'PK'
    """

    def __init__(
        self,
        target: str | os.PathLike[str] | typing.BinaryIO,
        *,
        theme: _rules.Theme | None = None,
        auto_format: bool = True,
        created: datetime.datetime | None = _DEFAULT_CREATED,
    ) -> None:
        """Validate arguments and initialize the in-memory workbook."""
        path, stream = _check_target(target)
        resolved_theme = _check_theme(theme)
        resolved_auto = _rules._check_bool(auto_format, "auto_format")
        if created is not None and not isinstance(created, datetime.datetime):
            raise ValueError(
                f"created must be a datetime.datetime or None, got {type(created).__name__}"
            )
        self._path = path
        self._stream = stream
        self._theme = resolved_theme
        self._auto_format = resolved_auto
        self._buffer = io.BytesIO()
        self._workbook = _open_workbook(self._buffer)
        if created is not None:
            stamp = (
                created.astimezone(datetime.UTC).replace(tzinfo=None)
                if created.tzinfo is not None
                else created
            )
            self._workbook.set_properties({"created": stamp})
        self._sheets: dict[str, SheetWriter] = {}
        self._formats: dict[tuple[tuple[str, object], ...], _FormatProto] = {}
        self._closed = False
        self._image_seq = 0

    def __enter__(self) -> "ExcelReport":
        """Enter the report context manager."""
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Finalize and write the workbook on normal exit, or abort on error."""
        if exc_type is not None:
            if not self._closed:
                self._closed = True
                self._workbook.close()
            return
        self.close()

    def _ensure_open(self) -> None:
        """Raise ValueError when an operation is attempted after closing."""
        if self._closed:
            raise ValueError("ExcelReport is already closed")

    def _get_format(self, props: dict[str, object]) -> _FormatProto:
        """Return a pooled xlsxwriter Format handle matching `props`."""
        cleaned = {k: v for k, v in props.items() if v is not None}
        key = tuple(sorted(cleaned.items()))
        cached = self._formats.get(key)
        if cached is None:
            cached = self._workbook.add_format(cleaned)
            self._formats[key] = cached
        return cached

    def _next_image_name(self, suffix: str = ".png") -> str:
        """Return a deterministic unique image filename inside the workbook."""
        self._image_seq += 1
        return f"kivi_image_{self._image_seq}{suffix}"

    def sheet(
        self,
        name: str,
        *,
        freeze_panes: tuple[int, int] | None = None,
        gridlines: bool = True,
    ) -> "SheetWriter":
        """Create and return a new `SheetWriter` for worksheet `name`.

        Validates the worksheet name against Excel's 31-character, forbidden
        character and case-insensitive uniqueness rules before creating it.

        Parameters
        ----------
        name : str
            Worksheet name, at most 31 characters and distinct (ignoring case)
            from existing sheets in the workbook.
        freeze_panes : tuple of two int, optional
            Zero-based ``(row, col)`` cell at which to freeze panes.
        gridlines : bool, default True
            Whether worksheet gridlines are visible.

        Returns
        -------
        SheetWriter
            Flow- and anchor-capable writer bound to the new worksheet.

        Raises
        ------
        ValueError
            If the report is already closed, `name` is invalid or duplicates an
            existing sheet, `freeze_panes` is not a pair of non-negative
            integers, or `gridlines` is not a boolean.

        See Also
        --------
        SheetWriter : Methods available on the returned sheet writer.
        close : Flush the workbook to disk or stream.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("Overview", freeze_panes=(2, 0))
        ...     ws.name
        'Overview'
        """
        self._ensure_open()
        valid_name = _layout.validate_sheet_name(name, self._sheets.keys())
        _rules._check_bool(gridlines, "gridlines")
        panes: tuple[int, int] | None = None
        if freeze_panes is not None:
            raw_panes: object = freeze_panes
            if not isinstance(raw_panes, tuple) or len(raw_panes) != 2:
                raise ValueError(
                    "freeze_panes must be a (row, col) tuple of non-negative integers, got "
                    f"{_validation.shown_argument(freeze_panes)}"
                )
            panes = (
                _rules._check_non_negative_int(raw_panes[0], "freeze_panes[0]"),
                _rules._check_non_negative_int(raw_panes[1], "freeze_panes[1]"),
            )
        ws = self._workbook.add_worksheet(valid_name)
        if not gridlines:
            ws.hide_gridlines(2)
        if panes is not None:
            ws.freeze_panes(panes[0], panes[1])
        writer = SheetWriter(self, valid_name, ws)
        self._sheets[valid_name] = writer
        return writer

    def close(self) -> None:
        """Apply column widths, finalize the OOXML archive and write to `target`.

        Calling `close` more than once is a no-op. Prefer using `ExcelReport`
        as a context manager so closing happens automatically on normal exit.

        See Also
        --------
        sheet : Create worksheets before closing.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> report = ExcelReport(buf)
        >>> _ = report.sheet("Data")
        >>> report.close()
        >>> len(buf.getvalue()) > 0
        True
        """
        if self._closed:
            return
        self._closed = True
        for sheet_writer in self._sheets.values():
            sheet_writer._apply_column_widths()
        self._workbook.close()
        payload = self._buffer.getvalue()
        if self._path is not None:
            self._path.write_bytes(payload)
        else:
            assert self._stream is not None
            self._stream.write(payload)


class SheetWriter:
    """Flow- and anchor-based writer for one Excel worksheet.

    Maintains a vertical row cursor (`next_row`) so headings, key-value blocks,
    tables, links and figures stack cleanly without overlapping, while also
    accepting explicit ``row`` and ``col`` coordinates relative to any
    returned `CellRange`. Created by `ExcelReport.sheet`.

    Parameters
    ----------
    report : ExcelReport
        Owning report instance.
    name : str
        Validated worksheet name.
    worksheet : object
        Underlying ``xlsxwriter`` worksheet handle.

    See Also
    --------
    ExcelReport.sheet : Creates a `SheetWriter`.
    CellRange : Coordinate block returned by every ``add_*`` method.

    Examples
    --------
    >>> import io
    >>> import pandas as pd
    >>> from kivi.excel import ExcelReport
    >>> buf = io.BytesIO()
    >>> with ExcelReport(buf) as report:
    ...     ws = report.sheet("Metrics")
    ...     tbl = pd.DataFrame({"auc": [0.78]}, index=pd.Index(["Dev"], name="sample"))
    ...     rng = ws.add_table(tbl)
    ...     (rng.first_row, rng.last_row)
    (0, 1)
    """

    def __init__(self, report: ExcelReport, name: str, worksheet: _WorksheetProto) -> None:
        """Bind the writer to its owning report and worksheet."""
        self._report = report
        self._name = name
        self._ws = worksheet
        self._next_row = 0
        self._col_widths: dict[int, float] = {}
        self._explicit_widths: dict[int, float] = {}

    @property
    def name(self) -> str:
        """Worksheet name.

        Matches the validated name passed to `ExcelReport.sheet` and appears
        in every `CellRange` returned by this writer.

        Returns
        -------
        str
            Name of the worksheet.

        See Also
        --------
        next_row : Next free row cursor on this sheet.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     report.sheet("WOE").name
        'WOE'
        """
        return self._name

    @property
    def next_row(self) -> int:
        """Zero-based index of the next free row for automatic flow layout.

        Each writing method advances this cursor past its written block (and
        any side-by-side chart) so subsequent blocks never overlap.

        Returns
        -------
        int
            Row cursor advanced by every writing method and `advance`.

        See Also
        --------
        advance : Move the row cursor downward manually.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("WOE")
        ...     ws.next_row
        0
        """
        return self._next_row

    def advance(self, rows: int = 1) -> None:
        """Move the automatic flow cursor down by `rows` empty rows.

        Useful for adding extra visual breathing room between sections.

        Parameters
        ----------
        rows : int, default 1
            Non-negative number of rows to advance.

        Raises
        ------
        ValueError
            If the owning report is closed or `rows` is not a non-negative
            integer.

        See Also
        --------
        next_row : Current row cursor position.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("Notes")
        ...     ws.advance(3)
        ...     ws.next_row
        3
        """
        self._report._ensure_open()
        delta = _rules._check_non_negative_int(rows, "rows")
        self._next_row += delta

    def _track_width(self, col: int, width: float) -> None:
        """Record the largest automatically estimated width for `col`."""
        current = self._col_widths.get(col, 0.0)
        if width > current:
            self._col_widths[col] = width

    def _apply_column_widths(self) -> None:
        """Apply tracked auto-widths and explicit overrides to the worksheet."""
        cols = set(self._col_widths) | set(self._explicit_widths)
        for col in sorted(cols):
            width = (
                self._explicit_widths[col]
                if col in self._explicit_widths
                else self._col_widths[col]
            )
            self._ws.set_column(col, col, round(width, 2))

    def _write_scalar(
        self,
        row: int,
        col: int,
        kind: str,
        value: object,
        cell_format: _FormatProto,
    ) -> None:
        """Dispatch a normalized cell value to the safe xlsxwriter typed writer."""
        if kind == "blank":
            self._ws.write_blank(row, col, None, cell_format)
        elif kind == "bool":
            self._ws.write_boolean(row, col, bool(value), cell_format)
        elif kind == "number":
            self._ws.write_number(row, col, float(typing.cast(int | float, value)), cell_format)
        elif kind in ("datetime", "date"):
            self._ws.write_datetime(
                row, col, typing.cast(datetime.date | datetime.datetime, value), cell_format
            )
        else:
            self._ws.write_string(row, col, str(value), cell_format)

    def add_heading(
        self,
        text: str,
        *,
        level: typing.Literal[1, 2, 3] = 1,
        subtitle: str | None = None,
        row: int | None = None,
        col: int = 0,
    ) -> _rules.CellRange:
        """Write a styled section heading and optional subtitle.

        Level 1 uses the theme's primary color and larger typography for sheet
        titles; levels 2 and 3 provide section and subsection headings.

        Parameters
        ----------
        text : str
            Heading text.
        level : {1, 2, 3}, default 1
            Heading hierarchy level.
        subtitle : str, optional
            Secondary muted line placed directly below the heading.
        row : int, optional
            Zero-based target row. Uses `next_row` when omitted.
        col : int, default 0
            Zero-based target column.

        Returns
        -------
        CellRange
            Block spanned by the heading (and subtitle when given).

        Raises
        ------
        ValueError
            If the report is closed, `text` or `subtitle` is not a string,
            `level` is not 1, 2 or 3, or `row`/`col` is invalid.

        See Also
        --------
        add_note : Write muted explanatory text.
        add_kv_block : Write a key-value metadata summary block.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("Overview")
        ...     rng = ws.add_heading("Scorecard Report", subtitle="Development sample")
        ...     (rng.first_row, rng.last_row)
        (0, 1)
        """
        self._report._ensure_open()
        if not isinstance(text, str):
            raise ValueError(f"text must be a string, got {type(text).__name__}")
        if isinstance(level, bool) or level not in _HEADING_SIZES:
            raise ValueError(f"level must be 1, 2 or 3, got {_validation.shown_argument(level)}")
        if subtitle is not None and not isinstance(subtitle, str):
            raise ValueError(f"subtitle must be a string or None, got {type(subtitle).__name__}")
        start_row, start_col = _check_row_col(row, col, self._next_row)
        theme = self._report._theme
        fmt = self._report._get_format(
            {
                "font_name": theme.font_name,
                "font_size": theme.font_size + _HEADING_SIZES[level],
                "bold": True,
                "font_color": theme.primary_color if level == 1 else theme.text_color,
                "valign": "vcenter",
                "bottom": 2 if level == 1 else 0,
                "bottom_color": theme.primary_color if level == 1 else None,
            }
        )
        self._ws.write_string(start_row, start_col, text, fmt)
        self._ws.set_row(start_row, _HEADING_HEIGHTS[level])
        last_row = start_row
        if subtitle is not None:
            last_row = start_row + 1
            sub_fmt = self._report._get_format(
                {
                    "font_name": theme.font_name,
                    "font_size": theme.font_size,
                    "italic": True,
                    "font_color": theme.muted_color,
                    "valign": "vcenter",
                }
            )
            self._ws.write_string(last_row, start_col, subtitle, sub_fmt)
        gap = 2 if level == 1 else 1
        self._next_row = max(self._next_row, last_row + gap)
        return _rules.CellRange(self._name, start_row, start_col, last_row, start_col)

    def add_note(
        self,
        text: str,
        *,
        row: int | None = None,
        col: int = 0,
    ) -> _rules.CellRange:
        """Write a muted italic note line onto the worksheet.

        Intended for model fit metadata (such as log-likelihood and convergence)
        or methodology footnotes below a table.

        Parameters
        ----------
        text : str
            Note text.
        row : int, optional
            Zero-based target row. Uses `next_row` when omitted.
        col : int, default 0
            Zero-based target column.

        Returns
        -------
        CellRange
            Single-cell range where the note was written.

        Raises
        ------
        ValueError
            If the report is closed, `text` is not a string, or `row`/`col`
            is invalid.

        See Also
        --------
        add_heading : Write a section title.
        add_kv_block : Write structured key-value metrics.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("Model")
        ...     rng = ws.add_note("Converged in 6 iterations.")
        ...     rng.first_row
        0
        """
        self._report._ensure_open()
        if not isinstance(text, str):
            raise ValueError(f"text must be a string, got {type(text).__name__}")
        start_row, start_col = _check_row_col(row, col, self._next_row)
        theme = self._report._theme
        fmt = self._report._get_format(
            {
                "font_name": theme.font_name,
                "font_size": max(8, theme.font_size - 1),
                "italic": True,
                "font_color": theme.muted_color,
            }
        )
        self._ws.write_string(start_row, start_col, text, fmt)
        self._next_row = max(self._next_row, start_row + 2)
        return _rules.CellRange(self._name, start_row, start_col, start_row, start_col)

    def add_kv_block(
        self,
        items: abc.Mapping[str, object] | abc.Sequence[tuple[str, object]],
        *,
        title: str | None = None,
        columns: int = 2,
        formats: abc.Mapping[str, str] | None = None,
        row: int | None = None,
        col: int = 0,
    ) -> _rules.CellRange:
        """Write a compact key-value summary grid for KPIs or metadata.

        Lays out ``(label, value)`` pairs across `columns` pair columns, each
        occupying two adjacent worksheet columns (shaded bold label and
        formatted value).

        Parameters
        ----------
        items : mapping or sequence of (str, object)
            Key-value entries to display, in order. Must not be empty.
        title : str, optional
            Optional heading placed directly above the block.
        columns : int, default 2
            Number of key-value pairs per row. Must be a positive integer.
        formats : mapping of str to str, optional
            Excel number format string per key, such as
            ``{"Event Rate": "0.00%"}``.
        row : int, optional
            Zero-based starting row. Uses `next_row` when omitted.
        col : int, default 0
            Zero-based starting column.

        Returns
        -------
        CellRange
            Closed coordinate range covered by the key-value grid.

        Raises
        ------
        ValueError
            If the report is closed, `items` is empty or malformed, `columns`
            is not a positive integer, `formats` is invalid, or `row`/`col` is
            invalid.

        See Also
        --------
        add_heading : Write a sheet or section title.
        add_table : Write a DataFrame or Series with semantic formatting.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("Overview")
        ...     rng = ws.add_kv_block(
        ...         {"Rows": 3000, "Event Rate": 0.115},
        ...         formats={"Rows": "#,##0", "Event Rate": "0.00%"},
        ...     )
        ...     (rng.first_col, rng.last_col)
        (0, 3)
        """
        self._report._ensure_open()
        pairs = _extract_kv_pairs(items)
        pair_cols = _validation.check_count(columns, "columns")
        if title is not None and not isinstance(title, str):
            raise ValueError(f"title must be a string or None, got {type(title).__name__}")
        fmt_map: dict[str, str] = {}
        if formats is not None:
            raw_formats: object = formats
            if not isinstance(raw_formats, abc.Mapping):
                raise ValueError(
                    f"formats must be a mapping of key to format string, got "
                    f"{type(formats).__name__}"
                )
            for k, v in raw_formats.items():
                if not isinstance(k, str) or not isinstance(v, str) or not v:
                    raise ValueError(
                        "formats must map strings to non-empty format strings, got "
                        f"({_validation.shown(k)}, {_validation.shown(v)})"
                    )
                fmt_map[k] = v
        start_row, start_col = _check_row_col(row, col, self._next_row)
        theme = self._report._theme
        block_first_row = start_row
        if title is not None:
            title_fmt = self._report._get_format(
                {
                    "font_name": theme.font_name,
                    "font_size": theme.font_size + 1,
                    "bold": True,
                    "font_color": theme.text_color,
                }
            )
            self._ws.write_string(start_row, start_col, title, title_fmt)
            block_first_row = start_row + 1

        label_fmt = self._report._get_format(
            {
                "font_name": theme.font_name,
                "font_size": theme.font_size,
                "bold": True,
                "font_color": theme.text_color,
                "bg_color": theme.stripe_bg,
                "border": 1,
                "border_color": theme.border_color,
                "align": "left",
                "valign": "vcenter",
            }
        )
        n_rows = math.ceil(len(pairs) / pair_cols)
        used_pair_cols = min(pair_cols, len(pairs))
        for idx, (label, raw_val) in enumerate(pairs):
            r = block_first_row + idx // pair_cols
            c_label = start_col + 2 * (idx % pair_cols)
            c_val = c_label + 1
            self._ws.write_string(r, c_label, label, label_fmt)
            label_w = _layout.display_width(label) + 2.0
            self._track_width(c_label, min(max(label_w, theme.min_col_width), theme.max_col_width))
            kind, norm_val = _layout.normalize_cell(raw_val)
            num_format = fmt_map.get(label)
            if num_format is None and kind in ("datetime", "date"):
                num_format = "yyyy-mm-dd"
            align = "right" if kind == "number" else ("center" if kind == "bool" else "left")
            val_fmt = self._report._get_format(
                {
                    "font_name": theme.font_name,
                    "font_size": theme.font_size,
                    "font_color": theme.text_color,
                    "border": 1,
                    "border_color": theme.border_color,
                    "align": align,
                    "valign": "vcenter",
                    "num_format": num_format,
                }
            )
            self._write_scalar(r, c_val, kind, norm_val, val_fmt)
            preview = _layout.format_preview(kind, norm_val, num_format)
            val_w = _layout.display_width(preview) + 2.0
            self._track_width(c_val, min(max(val_w, theme.min_col_width), theme.max_col_width))

        last_row = block_first_row + n_rows - 1
        last_col = start_col + 2 * used_pair_cols - 1
        self._next_row = max(self._next_row, last_row + 2)
        return _rules.CellRange(self._name, block_first_row, start_col, last_row, last_col)

    def add_table(
        self,
        table: pd.DataFrame | pd.Series,
        *,
        title: str | None = None,
        include_index: bool = True,
        semantic: str | None = "auto",
        column_rules: abc.Mapping[str, _rules.ColumnRule] | None = None,
        matrix_scale: _rules.ColorScale | bool | None = None,
        autofilter: bool = False,
        freeze_header: bool = False,
        totals: abc.Mapping[str, float | str] | bool = False,
        row: int | None = None,
        col: int = 0,
    ) -> _rules.CellRange:
        """Write a pandas DataFrame or Series with kivi semantic formatting.

        Preserves single-level and multi-level indices (without merging outer
        labels so Excel filters stay usable), writes missing data cells as
        blanks, formats infinities and intervals safely, applies semantic
        number formats and conditional formatting strictly to data rows, and
        tracks CJK-aware column widths.

        Parameters
        ----------
        table : pandas.DataFrame or pandas.Series
            Table to export. Never mutated.
        title : str, optional
            Heading written one row above the table header.
        include_index : bool, default True
            Whether to write the index as leftmost columns.
        semantic : str or None, default 'auto'
            Table semantic rule set: ``'auto'`` infers from index and columns,
            ``None`` disables semantic formatting, or pass an explicit semantic
            such as ``'woe'``, ``'psi'``, ``'comparison'``, ``'stability'``,
            ``'information'``, ``'vintage'``, ``'transition'``,
            ``'transition_pd'``, ``'correlation'``, ``'scorecard'`` or
            ``'master_scale'``.
        column_rules : mapping of str to ColumnRule, optional
            Per-column format and conditional-formatting overrides.
        matrix_scale : ColorScale or bool, optional
            Whole-matrix heatmap color scale. ``None`` uses the semantic
            default, ``False`` suppresses it, ``True`` applies a default white
            to primary ramp, or pass a custom `ColorScale`.
        autofilter : bool, default False
            Whether to attach an Excel AutoFilter over the header and data rows
            (excluding any total row).
        freeze_header : bool, default False
            Whether to freeze rows below the header and columns to the right of
            the index.
        totals : bool or mapping, default False
            ``True`` appends an automatic summary total row for additive
            columns; a mapping supplies explicit values by column name.
        row : int, optional
            Zero-based starting row. Uses `next_row` when omitted.
        col : int, default 0
            Zero-based starting column.

        Returns
        -------
        CellRange
            Closed coordinate block of the written table (header, data and any
            total row).

        Raises
        ------
        ValueError
            If the report is closed or any argument has an invalid type or
            value, or if `table` has no columns when ``include_index=False``.

        See Also
        --------
        ColumnRule : Override formatting for individual columns.
        add_grouped_tables : Write a collection of tables with group titles.
        write_table : One-step export of a single table.

        Examples
        --------
        >>> import io
        >>> import pandas as pd
        >>> from kivi.excel import ExcelReport
        >>> from kivi.woe import woe_table
        >>> tbl = woe_table(["a", "a", "b", "b"], [1, 0, 0, 0])
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("WOE")
        ...     rng = ws.add_table(tbl, totals=True)
        ...     (rng.header_rows, rng.total_rows, rng.data_first_row, rng.data_last_row)
        (1, 1, 1, 2)
        """
        self._report._ensure_open()
        frame = _layout.as_frame(table, "table")
        if title is not None and not isinstance(title, str):
            raise ValueError(f"title must be a string or None, got {type(title).__name__}")
        _rules._check_bool(include_index, "include_index")
        checked_semantic = _rules.check_semantic(semantic)
        overrides = _check_column_rules(column_rules)
        if matrix_scale is not None and not isinstance(matrix_scale, (_rules.ColorScale, bool)):
            raise ValueError(
                "matrix_scale must be a ColorScale, bool or None, got "
                f"{type(matrix_scale).__name__}"
            )
        _rules._check_bool(autofilter, "autofilter")
        _rules._check_bool(freeze_header, "freeze_header")
        if not isinstance(totals, (bool, abc.Mapping)):
            raise ValueError(f"totals must be a bool or mapping, got {type(totals).__name__}")
        start_row, start_col = _check_row_col(row, col, self._next_row)

        idx_headers, idx_cols = _layout.index_columns(frame.index) if include_index else ([], [])
        n_idx = len(idx_headers)
        n_data_cols = len(frame.columns)
        total_cols = n_idx + n_data_cols
        if total_cols == 0:
            raise ValueError("table must have at least one column or index to write")

        use_auto = self._report._auto_format and checked_semantic is not None
        if not use_auto:
            effective_semantic: str | None = None
        elif checked_semantic == "auto":
            effective_semantic = _rules.detect_semantic(frame)
        else:
            effective_semantic = checked_semantic

        theme = self._report._theme
        col_keys = [_layout.column_key(c) for c in frame.columns]
        rules = [
            _rules.resolve_column_rule(
                col_keys[i],
                frame.iloc[:, i],
                semantic=effective_semantic,
                frame=frame,
                theme=theme,
                override=overrides.get(col_keys[i]),
                auto_format=use_auto,
            )
            for i in range(n_data_cols)
        ]

        resolved_matrix_scale: _rules.ColorScale | None
        if matrix_scale is False:
            resolved_matrix_scale = None
        elif isinstance(matrix_scale, _rules.ColorScale):
            resolved_matrix_scale = matrix_scale
        elif matrix_scale is True:
            resolved_matrix_scale = _rules.default_matrix_scale(effective_semantic, theme) or (
                _rules.ColorScale(low_color="#ffffff", high_color=theme.primary_color)
            )
        else:
            resolved_matrix_scale = (
                _rules.default_matrix_scale(effective_semantic, theme) if use_auto else None
            )

        # Resolve totals mapping upfront before writing any cell.
        totals_map: dict[str, object] | None = None
        if isinstance(totals, abc.Mapping):
            totals_map = {}
            for k, v in totals.items():
                if not isinstance(k, str):
                    raise ValueError(
                        f"totals keys must be strings, got {_validation.shown_argument(k)}"
                    )
                totals_map[k] = v
        elif totals is True:
            totals_map = _rules.compute_auto_totals(frame, effective_semantic)

        table_first_row = start_row
        if title is not None:
            title_fmt = self._report._get_format(
                {
                    "font_name": theme.font_name,
                    "font_size": theme.font_size + 2,
                    "bold": True,
                    "font_color": theme.text_color,
                    "valign": "vcenter",
                }
            )
            self._ws.write_string(start_row, start_col, title, title_fmt)
            self._ws.set_row(start_row, _HEADING_HEIGHTS[2])
            table_first_row = start_row + 1

        col_header_levels = _layout.column_header_rows(frame.columns)
        n_header_rows = len(col_header_levels) if n_data_cols > 0 else 1
        header_last_row = table_first_row + n_header_rows - 1
        data_first_row = table_first_row + n_header_rows
        n_rows = len(frame)
        data_last_row = data_first_row + n_rows - 1

        # Write header rows.
        for level_idx in range(n_header_rows):
            r = table_first_row + level_idx
            self._ws.set_row(r, 20.0)
            for i in range(n_idx):
                label = idx_headers[i] if level_idx == n_header_rows - 1 else ""
                hdr_fmt = self._report._get_format(
                    {
                        "font_name": theme.font_name,
                        "font_size": theme.font_size,
                        "bold": True,
                        "font_color": theme.header_text,
                        "bg_color": theme.header_bg,
                        "align": "left",
                        "valign": "vcenter",
                        "border": 1,
                        "border_color": theme.border_color,
                    }
                )
                self._ws.write_string(r, start_col + i, label, hdr_fmt)
            for j in range(n_data_cols):
                label = col_header_levels[level_idx][j]
                align = rules[j].align or "left"
                hdr_fmt = self._report._get_format(
                    {
                        "font_name": theme.font_name,
                        "font_size": theme.font_size,
                        "bold": True,
                        "font_color": theme.header_text,
                        "bg_color": theme.header_bg,
                        "align": "right" if align == "right" else align,
                        "valign": "vcenter",
                        "border": 1,
                        "border_color": theme.border_color,
                    }
                )
                self._ws.write_string(r, start_col + n_idx + j, label, hdr_fmt)

        # Prepare preview lists for CJK-aware column width estimation.
        idx_previews: list[list[str]] = [[] for _ in range(n_idx)]
        data_previews: list[list[str]] = [[] for _ in range(n_data_cols)]
        # Pre-extract column arrays once for speed and immutability.
        data_columns = [frame.iloc[:, j].tolist() for j in range(n_data_cols)]
        index_labels = frame.index.tolist()
        col_labels = frame.columns.tolist()

        for r_idx in range(n_rows):
            excel_row = data_first_row + r_idx
            bg_color = theme.stripe_bg if (theme.zebra and r_idx % 2 == 1) else None
            group_break = (
                effective_semantic == "scorecard"
                and r_idx > 0
                and index_labels[r_idx] != index_labels[r_idx - 1]
            )
            top_border = 2 if group_break else 1
            top_color = theme.muted_color if group_break else theme.border_color

            for i in range(n_idx):
                kind, norm_val = _layout.normalize_cell(idx_cols[i][r_idx], is_index=True)
                idx_num_fmt = "yyyy-mm-dd" if kind in ("datetime", "date") else None
                cell_fmt = self._report._get_format(
                    {
                        "font_name": theme.font_name,
                        "font_size": theme.font_size,
                        "font_color": theme.text_color,
                        "bg_color": bg_color,
                        "align": "left",
                        "valign": "vcenter",
                        "border": 1,
                        "border_color": theme.border_color,
                        "top": top_border,
                        "top_color": top_color,
                        "num_format": idx_num_fmt,
                    }
                )
                self._write_scalar(excel_row, start_col + i, kind, norm_val, cell_fmt)
                idx_previews[i].append(_layout.format_preview(kind, norm_val, idx_num_fmt))

            for j in range(n_data_cols):
                rule = rules[j]
                kind, norm_val = _layout.normalize_cell(data_columns[j][r_idx], is_index=False)
                num_fmt = rule.num_format
                if num_fmt is None and kind in ("datetime", "date"):
                    num_fmt = "yyyy-mm-dd"
                is_diag = (
                    effective_semantic == "transition" and index_labels[r_idx] == col_labels[j]
                )
                cell_fmt = self._report._get_format(
                    {
                        "font_name": theme.font_name,
                        "font_size": theme.font_size,
                        "bold": True if is_diag else None,
                        "font_color": theme.text_color,
                        "bg_color": bg_color,
                        "align": rule.align or "left",
                        "valign": "vcenter",
                        "border": 1,
                        "border_color": theme.border_color,
                        "top": top_border,
                        "top_color": top_color,
                        "num_format": num_fmt,
                    }
                )
                self._write_scalar(excel_row, start_col + n_idx + j, kind, norm_val, cell_fmt)
                data_previews[j].append(_layout.format_preview(kind, norm_val, num_fmt))

        # Write optional totals row.
        total_rows_written = 0
        table_last_row = max(header_last_row, data_last_row)
        if totals_map is not None:
            total_rows_written = 1
            total_row = data_last_row + 1 if n_rows > 0 else header_last_row + 1
            table_last_row = total_row
            self._ws.set_row(total_row, 20.0)
            for i in range(n_idx):
                label_text = (
                    str(totals_map.get(idx_headers[i], "Total"))
                    if i == 0
                    else str(totals_map.get(idx_headers[i], ""))
                )
                total_idx_fmt = self._report._get_format(
                    {
                        "font_name": theme.font_name,
                        "font_size": theme.font_size,
                        "bold": True,
                        "font_color": theme.text_color,
                        "bg_color": theme.total_bg,
                        "align": "left",
                        "valign": "vcenter",
                        "border": 1,
                        "border_color": theme.border_color,
                        "top": 2,
                        "top_color": theme.primary_color,
                        "bottom": 6,
                        "bottom_color": theme.primary_color,
                    }
                )
                self._ws.write_string(total_row, start_col + i, label_text, total_idx_fmt)
                idx_previews[i].append(label_text)

            for j in range(n_data_cols):
                key = col_keys[j]
                rule = rules[j]
                raw_total = totals_map.get(key)
                if raw_total is None and n_idx == 0 and j == 0:
                    raw_total = "Total"
                kind, norm_val = _layout.normalize_cell(raw_total, is_index=False)
                bg = theme.total_bg
                fg = theme.text_color
                if (
                    effective_semantic in ("psi", "comparison")
                    and key == "psi"
                    and kind == "number"
                    and isinstance(norm_val, (int, float))
                ):
                    if norm_val >= 0.25:
                        bg, fg = theme.alert_bg, theme.alert_text
                    elif norm_val >= 0.10:
                        bg, fg = theme.warning_bg, theme.warning_text
                total_cell_fmt = self._report._get_format(
                    {
                        "font_name": theme.font_name,
                        "font_size": theme.font_size,
                        "bold": True,
                        "font_color": fg,
                        "bg_color": bg,
                        "align": rule.align or "left",
                        "valign": "vcenter",
                        "border": 1,
                        "border_color": theme.border_color,
                        "top": 2,
                        "top_color": theme.primary_color,
                        "bottom": 6,
                        "bottom_color": theme.primary_color,
                        "num_format": rule.num_format,
                    }
                )
                self._write_scalar(total_row, start_col + n_idx + j, kind, norm_val, total_cell_fmt)
                data_previews[j].append(_layout.format_preview(kind, norm_val, rule.num_format))

        # Conditional formatting strictly over data rows (excluding headers and totals).
        if n_rows > 0 and n_data_cols > 0:
            if resolved_matrix_scale is not None:
                self._apply_color_scale(
                    data_first_row,
                    start_col + n_idx,
                    data_last_row,
                    start_col + total_cols - 1,
                    resolved_matrix_scale,
                )
            for j, rule in enumerate(rules):
                sheet_col = start_col + n_idx + j
                if isinstance(rule.data_bar, _rules.DataBar):
                    self._apply_data_bar(data_first_row, sheet_col, data_last_row, rule.data_bar)
                if isinstance(rule.color_scale, _rules.ColorScale):
                    self._apply_color_scale(
                        data_first_row, sheet_col, data_last_row, sheet_col, rule.color_scale
                    )
                if rule.thresholds:
                    for threshold in rule.thresholds:
                        self._apply_threshold(data_first_row, sheet_col, data_last_row, threshold)

        # Autofilter over header + data rows only (strictly excluding totals row).
        last_col = start_col + total_cols - 1
        if autofilter and data_last_row >= header_last_row:
            self._ws.autofilter(header_last_row, start_col, data_last_row, last_col)
        if freeze_header:
            self._ws.freeze_panes(data_first_row, start_col + n_idx)

        # Update tracked column widths.
        for i in range(n_idx):
            w = _layout.estimate_column_width(
                [idx_headers[i]],
                idx_previews[i],
                min_width=theme.min_col_width,
                max_width=theme.max_col_width,
                has_filter=autofilter,
            )
            self._track_width(start_col + i, w)
        for j in range(n_data_cols):
            sheet_col = start_col + n_idx + j
            rule = rules[j]
            if rule.width is not None:
                self._explicit_widths[sheet_col] = rule.width
            else:
                headers = [col_header_levels[lvl][j] for lvl in range(n_header_rows)]
                w = _layout.estimate_column_width(
                    headers,
                    data_previews[j],
                    min_width=theme.min_col_width,
                    max_width=theme.max_col_width,
                    has_filter=autofilter,
                    has_data_bar=isinstance(rule.data_bar, _rules.DataBar),
                )
                self._track_width(sheet_col, w)

        self._next_row = max(self._next_row, table_last_row + 2)
        return _rules.CellRange(
            self._name,
            table_first_row,
            start_col,
            table_last_row,
            last_col,
            header_rows=n_header_rows,
            total_rows=total_rows_written,
        )

    def _apply_data_bar(
        self, first_row: int, col: int, last_row: int, rule: _rules.DataBar
    ) -> None:
        """Emit an xlsxwriter x14 data-bar conditional format."""
        theme = self._report._theme
        options: dict[str, typing.Any] = {
            "type": "data_bar",
            "bar_color": rule.color or theme.accent_color,
            "bar_solid": rule.solid,
            "bar_no_border": True,
        }
        if rule.negative_color is not None:
            options["bar_negative_color"] = rule.negative_color
            options["bar_negative_color_same"] = False
        if rule.axis == "midpoint":
            options["bar_axis_position"] = "middle"
            options["bar_axis_color"] = theme.muted_color
        elif rule.axis == "none":
            options["bar_axis_position"] = "none"
        if rule.min_value is not None:
            options["min_type"] = "num"
            options["min_value"] = rule.min_value
        if rule.max_value is not None:
            options["max_type"] = "num"
            options["max_value"] = rule.max_value
        self._ws.conditional_format(first_row, col, last_row, col, options)

    def _apply_color_scale(
        self,
        first_row: int,
        first_col: int,
        last_row: int,
        last_col: int,
        rule: _rules.ColorScale,
    ) -> None:
        """Emit an xlsxwriter 2- or 3-color scale conditional format."""
        options: dict[str, typing.Any] = {
            "type": "3_color_scale" if rule.mid_color is not None else "2_color_scale",
            "min_color": rule.low_color,
            "max_color": rule.high_color,
        }
        if rule.min_value is not None:
            options["min_type"] = "num"
            options["min_value"] = rule.min_value
        if rule.mid_color is not None:
            options["mid_color"] = rule.mid_color
            if rule.mid_value is not None:
                options["mid_type"] = "num"
                options["mid_value"] = rule.mid_value
        if rule.max_value is not None:
            options["max_type"] = "num"
            options["max_value"] = rule.max_value
        self._ws.conditional_format(first_row, first_col, last_row, last_col, options)

    def _apply_threshold(
        self, first_row: int, col: int, last_row: int, rule: _rules.ThresholdRule
    ) -> None:
        """Emit an xlsxwriter cell-based threshold conditional format."""
        dxf = self._report._get_format(
            {
                "bg_color": rule.bg_color,
                "font_color": rule.font_color,
                "bold": True if rule.bold else None,
            }
        )
        options: dict[str, typing.Any] = {"type": "cell", "format": dxf}
        if rule.stop_if_true:
            options["stop_if_true"] = True
        if rule.operator == "between":
            low, high = typing.cast(tuple[float, float], rule.value)
            options["criteria"] = "between"
            options["minimum"] = low
            options["maximum"] = high
        else:
            options["criteria"] = rule.operator
            if isinstance(rule.value, bool):
                options["value"] = "TRUE" if rule.value else "FALSE"
            elif isinstance(rule.value, str):
                escaped = rule.value.replace('"', '""')
                options["value"] = f'"{escaped}"'
            else:
                options["value"] = rule.value
        self._ws.conditional_format(first_row, col, last_row, col, options)

    def add_grouped_tables(
        self,
        tables: abc.Mapping[str, pd.DataFrame] | pd.DataFrame,
        *,
        by: str | None = None,
        include_index: bool = True,
        semantic: str | None = "auto",
        column_rules: abc.Mapping[str, _rules.ColumnRule] | None = None,
        totals: bool = False,
        charts: abc.Mapping[str, typing.Any] | None = None,
        chart_position: typing.Literal["right", "below"] = "right",
        spacing: int = 2,
        col: int = 0,
    ) -> dict[str, _rules.CellRange]:
        """Stack a mapping of named tables or a grouped DataFrame with headings.

        Designed for variable-by-variable WOE tables (`BinningSpec.tables`) or
        long scorecard tables (`ScorecardSpec.table`), optionally placing each
        group's chart beside or below its table.

        Parameters
        ----------
        tables : mapping of str to DataFrame, or DataFrame
            Named tables to stack, or a long DataFrame split by `by`.
        by : str, optional
            Column or index level name used to split `tables` when it is a
            DataFrame. Must be ``None`` when `tables` is a mapping.
        include_index : bool, default True
            Whether to write each sub-table's index.
        semantic : str or None, default 'auto'
            Semantic format setting passed to `add_table`.
        column_rules : mapping of str to ColumnRule, optional
            Per-column overrides passed to `add_table`.
        totals : bool, default False
            Whether to append an automatic totals row to each sub-table.
        charts : mapping of str to Figure, Axes or (Axes, Axes), optional
            Optional matplotlib charts keyed by group name.
        chart_position : {'right', 'below'}, default 'right'
            Where to place each group's chart relative to its table.
        spacing : int, default 2
            Empty rows inserted between consecutive groups.
        col : int, default 0
            Zero-based starting column.

        Returns
        -------
        dict of str to CellRange
            Coordinate block written for each group table, in order.

        Raises
        ------
        ValueError
            If the report is closed, `tables` is empty or invalid, `by` is
            missing or unknown for a DataFrame or given for a mapping, or any
            layout argument is invalid.

        See Also
        --------
        add_table : Write a single table.
        add_figure : Embed a matplotlib chart.

        Examples
        --------
        >>> import io
        >>> import pandas as pd
        >>> from kivi.excel import ExcelReport
        >>> from kivi.woe import woe_table
        >>> tables = {
        ...     "x": woe_table(["a", "a", "b", "b"], [1, 0, 0, 0]),
        ...     "y": woe_table(["u", "v", "v", "u"], [1, 0, 1, 0]),
        ... }
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("WOE")
        ...     ranges = ws.add_grouped_tables(tables, totals=True)
        ...     list(ranges)
        ['x', 'y']
        """
        self._report._ensure_open()
        grouped = _split_grouped_tables(tables, by)
        _rules._check_bool(include_index, "include_index")
        _rules.check_semantic(semantic)
        _check_column_rules(column_rules)
        _rules._check_bool(totals, "totals")
        if not isinstance(chart_position, str) or chart_position not in ("right", "below"):  # type: ignore[redundant-expr]  # rejects non-str values
            raise ValueError(
                "chart_position must be 'right' or 'below', got "
                f"{_validation.shown_argument(chart_position)}"
            )
        gap = _rules._check_non_negative_int(spacing, "spacing")
        start_col = _rules._check_non_negative_int(col, "col")
        if charts is not None and not isinstance(charts, abc.Mapping):
            raise ValueError(f"charts must be a mapping or None, got {type(charts).__name__}")

        ranges: dict[str, _rules.CellRange] = {}
        items = list(grouped.items())
        for idx, (group_name, sub_frame) in enumerate(items):
            rng = self.add_table(
                sub_frame,
                title=group_name,
                include_index=include_index,
                semantic=semantic,
                column_rules=column_rules,
                totals=totals,
                col=start_col,
            )
            ranges[group_name] = rng
            if charts is not None and group_name in charts and charts[group_name] is not None:
                if chart_position == "right":
                    self.add_figure(charts[group_name], row=rng.first_row, col=rng.last_col + 2)
                else:
                    self.add_figure(charts[group_name], col=start_col)
            if idx < len(items) - 1 and gap > 2:
                self.advance(gap - 2)
        return ranges

    def add_figure(
        self,
        figure: _FigureLike,
        *,
        row: int | None = None,
        col: int = 0,
        scale: float = 1.0,
        dpi: int = 150,
        alt_text: str | None = None,
    ) -> _rules.CellRange:
        """Render a matplotlib Figure or Axes to PNG and embed it on the sheet.

        Accepts a `matplotlib.figure.Figure`, a single `matplotlib.axes.Axes`,
        or the ``(Axes, Axes)`` pair returned by `kivi.plotting.woe_chart` and
        `kivi.plotting.comparison_chart`. Never closes or mutates the caller's
        figure.

        Parameters
        ----------
        figure : Figure, Axes or tuple of two Axes
            Matplotlib object to render.
        row : int, optional
            Zero-based anchor row. Uses `next_row` when omitted.
        col : int, default 0
            Zero-based anchor column.
        scale : float, default 1.0
            Positive display scale factor applied to both width and height.
        dpi : int, default 150
            PNG rendering resolution in dots per inch.
        alt_text : str, optional
            Accessible description attached to the embedded picture.

        Returns
        -------
        CellRange
            Estimated closed coordinate block occupied by the embedded image.

        Raises
        ------
        ImportError
            If ``matplotlib`` is not installed.
        ValueError
            If the report is closed, `figure` is not a supported matplotlib
            object, or `scale`, `dpi`, `alt_text`, `row` or `col` is invalid.

        See Also
        --------
        add_image : Embed an existing PNG or JPEG image without matplotlib.
        kivi.plotting.woe_chart : Returns a ``(bars, line)`` Axes pair.

        Examples
        --------
        >>> import io
        >>> import matplotlib.pyplot as plt
        >>> from kivi.excel import ExcelReport
        >>> fig, ax = plt.subplots(figsize=(4, 2))
        >>> _ = ax.plot([1, 2], [2, 3])
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("Chart")
        ...     rng = ws.add_figure(ax, scale=0.8)
        ...     rng.last_row >= rng.first_row
        True
        >>> plt.close(fig)
        """
        self._report._ensure_open()
        scale_val = _rules._check_positive(scale, "scale")
        dpi_val = _validation.check_count(dpi, "dpi")
        if alt_text is not None and not isinstance(alt_text, str):
            raise ValueError(f"alt_text must be a string or None, got {type(alt_text).__name__}")
        _check_row_col(row, col, self._next_row)
        fig = _resolve_figure(figure)
        png_buf = io.BytesIO()
        fig.savefig(png_buf, format="png", dpi=dpi_val)
        return self.add_image(
            png_buf.getvalue(),
            row=row,
            col=col,
            scale=scale_val,
            alt_text=alt_text,
        )

    def add_image(
        self,
        source: str | os.PathLike[str] | bytes | typing.BinaryIO,
        *,
        row: int | None = None,
        col: int = 0,
        scale: float = 1.0,
        alt_text: str | None = None,
    ) -> _rules.CellRange:
        r"""Embed a PNG or JPEG image from a path, bytes or binary stream.

        Requires neither ``matplotlib`` nor ``Pillow``: pixel dimensions and
        PNG DPI metadata are read directly from the image header to advance
        `next_row` past the embedded image.

        Parameters
        ----------
        source : str, os.PathLike, bytes or binary file-like
            Image file path, raw image bytes or readable binary stream.
        row : int, optional
            Zero-based anchor row. Uses `next_row` when omitted.
        col : int, default 0
            Zero-based anchor column.
        scale : float, default 1.0
            Positive display scale factor applied to both width and height.
        alt_text : str, optional
            Accessible description attached to the embedded picture.

        Returns
        -------
        CellRange
            Estimated closed coordinate block occupied by the image.

        Raises
        ------
        ValueError
            If the report is closed, `source` is empty or unsupported, or
            `scale`, `alt_text`, `row` or `col` is invalid.

        See Also
        --------
        add_figure : Render and embed a matplotlib Figure or Axes.

        Examples
        --------
        >>> import io, struct, zlib
        >>> from kivi.excel import ExcelReport
        >>> def _chunk(tag, data):
        ...     crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        ...     return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
        >>> ihdr = struct.pack(">IIBBBBB", 10, 10, 8, 2, 0, 0, 0)
        >>> idat = zlib.compress(b"".join(b"\x00" + b"\x2f\x5b\xd3" * 10 for _ in range(10)))
        >>> png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat)
        >>> png += _chunk(b"IEND", b"")
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     ws = report.sheet("Img")
        ...     rng = ws.add_image(png)
        ...     rng.first_row
        0
        """
        self._report._ensure_open()
        scale_val = _rules._check_positive(scale, "scale")
        if alt_text is not None and not isinstance(alt_text, str):
            raise ValueError(f"alt_text must be a string or None, got {type(alt_text).__name__}")
        start_row, start_col = _check_row_col(row, col, self._next_row)
        data, raw_name = _read_image_bytes(source)
        width_px, height_px, dpi_x, dpi_y = _layout.image_dimensions(data)
        rows_span, cols_span = _layout.image_span(
            width_px, height_px, dpi_x=dpi_x, dpi_y=dpi_y, scale=scale_val
        )
        suffix = pathlib.Path(raw_name).suffix or ".png"
        options: dict[str, typing.Any] = {
            "image_data": io.BytesIO(data),
            "x_scale": scale_val,
            "y_scale": scale_val,
        }
        if alt_text is not None:
            options["description"] = alt_text
        self._ws.insert_image(start_row, start_col, self._report._next_image_name(suffix), options)
        last_row = start_row + rows_span - 1
        last_col = start_col + cols_span - 1
        self._next_row = max(self._next_row, last_row + 2)
        return _rules.CellRange(self._name, start_row, start_col, last_row, last_col)

    def add_link(
        self,
        target_sheet: str,
        *,
        label: str | None = None,
        cell: str = "A1",
        row: int | None = None,
        col: int = 0,
    ) -> _rules.CellRange:
        """Write an internal hyperlink pointing to another worksheet.

        Properly escapes apostrophes and spaces in `target_sheet` so directory
        and overview links open cleanly in Excel and LibreOffice.

        Parameters
        ----------
        target_sheet : str
            Destination worksheet name.
        label : str, optional
            Visible link text. Uses `target_sheet` when omitted.
        cell : str, default 'A1'
            Destination cell reference in A1 notation.
        row : int, optional
            Zero-based row where the link is written. Uses `next_row` when
            omitted.
        col : int, default 0
            Zero-based column where the link is written.

        Returns
        -------
        CellRange
            Single-cell range where the link was written.

        Raises
        ------
        ValueError
            If the report is closed, `target_sheet` or `cell` is invalid,
            `label` is not a string, or `row`/`col` is invalid.

        See Also
        --------
        add_heading : Write a directory heading above a list of links.

        Examples
        --------
        >>> import io
        >>> from kivi.excel import ExcelReport
        >>> buf = io.BytesIO()
        >>> with ExcelReport(buf) as report:
        ...     toc = report.sheet("Overview")
        ...     _ = report.sheet("WOE Tables")
        ...     rng = toc.add_link("WOE Tables", label="Go to WOE Tables")
        ...     rng.first_row
        0
        """
        self._report._ensure_open()
        url = _layout.internal_sheet_url(target_sheet, cell)
        if label is not None and not isinstance(label, str):
            raise ValueError(f"label must be a string or None, got {type(label).__name__}")
        text = target_sheet if label is None else label
        start_row, start_col = _check_row_col(row, col, self._next_row)
        theme = self._report._theme
        fmt = self._report._get_format(
            {
                "font_name": theme.font_name,
                "font_size": theme.font_size,
                "font_color": theme.primary_color,
                "underline": 1,
                "valign": "vcenter",
            }
        )
        self._ws.write_url(start_row, start_col, url, fmt, string=text)
        self._track_width(
            start_col,
            min(max(_layout.display_width(text) + 2.0, theme.min_col_width), theme.max_col_width),
        )
        self._next_row = max(self._next_row, start_row + 1)
        return _rules.CellRange(self._name, start_row, start_col, start_row, start_col)


def _extract_kv_pairs(items: object) -> list[tuple[str, object]]:
    """Normalize a mapping or sequence of pairs into a non-empty list of ``(str, value)``."""
    pairs: list[tuple[str, object]] = []
    if isinstance(items, abc.Mapping):
        for k, v in items.items():
            if not isinstance(k, str):
                raise ValueError(f"items keys must be strings, got {_validation.shown_argument(k)}")
            pairs.append((k, v))
    elif isinstance(items, abc.Sequence) and not isinstance(items, (str, bytes)):
        for entry in items:
            if not isinstance(entry, tuple) or len(entry) != 2 or not isinstance(entry[0], str):
                raise ValueError(
                    "items sequence entries must be (str, value) pairs, got "
                    f"{_validation.shown_argument(entry)}"
                )
            pairs.append((entry[0], entry[1]))
    else:
        raise ValueError(
            f"items must be a mapping or sequence of (str, value) pairs, got {type(items).__name__}"
        )
    if not pairs:
        raise ValueError("items must contain at least one entry")
    return pairs


def _split_grouped_tables(tables: object, by: str | None) -> dict[str, pd.DataFrame]:
    """Normalize a mapping of tables or a DataFrame split by column/index into an ordered dict."""
    if isinstance(tables, abc.Mapping):
        if by is not None:
            raise ValueError("by is only used when tables is a DataFrame")
        if not tables:
            raise ValueError("tables must contain at least one table")
        result: dict[str, pd.DataFrame] = {}
        for k, v in tables.items():
            if not isinstance(k, str):
                raise ValueError(
                    f"tables keys must be strings, got {_validation.shown_argument(k)}"
                )
            if not isinstance(v, pd.DataFrame):
                raise ValueError(
                    f"tables[{_validation.shown(k)}] must be a DataFrame, got {type(v).__name__}"
                )
            result[k] = v
        return result
    if isinstance(tables, pd.DataFrame):
        if by is None or not isinstance(by, str):
            raise ValueError(
                "by must name a column or the index when tables is a DataFrame, got "
                f"{_validation.shown_argument(by)}"
            )
        if tables.empty:
            raise ValueError("tables must not be empty")
        grouped: dict[str, pd.DataFrame] = {}
        if by in tables.columns:
            for col_key, sub in tables.groupby(by, sort=False, observed=True, dropna=False):
                label = "NaN" if _validation.is_missing(col_key) else str(col_key)
                grouped[label] = sub.drop(columns=[by])
            return grouped
        if tables.index.name == by:
            for idx_key, sub in tables.groupby(level=0, sort=False, observed=True, dropna=False):
                label = "NaN" if _validation.is_missing(idx_key) else str(idx_key)
                grouped[label] = sub
            return grouped
        raise ValueError(
            f"by must name a column or the index of tables, got {_validation.shown(by)}"
        )
    raise ValueError(
        f"tables must be a mapping of DataFrames or a DataFrame, got {type(tables).__name__}"
    )


def write_table(
    table: pd.DataFrame | pd.Series,
    target: str | os.PathLike[str] | typing.BinaryIO,
    *,
    sheet_name: str = "Report",
    title: str | None = None,
    include_index: bool = True,
    semantic: str | None = "auto",
    column_rules: abc.Mapping[str, _rules.ColumnRule] | None = None,
    autofilter: bool = True,
    freeze_header: bool = True,
    totals: abc.Mapping[str, float | str] | bool = False,
    theme: _rules.Theme | None = None,
) -> None:
    """Export a single kivi DataFrame or Series to a formatted Excel workbook.

    Convenience wrapper around `ExcelReport` and `SheetWriter.add_table` with
    ``autofilter=True`` and ``freeze_header=True`` enabled by default. All
    arguments are validated before creating or modifying `target`.

    Parameters
    ----------
    table : pandas.DataFrame or pandas.Series
        Table to export. Never mutated.
    target : str, os.PathLike or binary file-like
        Output ``.xlsx`` path or writable binary stream such as `io.BytesIO`.
    sheet_name : str, default 'Report'
        Name of the single worksheet.
    title : str, optional
        Heading placed above the table.
    include_index : bool, default True
        Whether to write the index as leftmost columns.
    semantic : str or None, default 'auto'
        Semantic rule set: ``'auto'``, ``None``, or an explicit semantic name.
    column_rules : mapping of str to ColumnRule, optional
        Per-column formatting overrides.
    autofilter : bool, default True
        Whether to enable Excel AutoFilter on the table.
    freeze_header : bool, default True
        Whether to freeze the header rows and index columns.
    totals : bool or mapping, default False
        ``True`` adds an automatic summary total row; a mapping gives explicit
        total values by column name.
    theme : Theme, optional
        Visual theme for the workbook.

    Raises
    ------
    ImportError
        If ``xlsxwriter`` is not installed.
    ValueError
        If any argument is invalid.

    See Also
    --------
    write_workbook : Export multiple named tables to separate worksheets.
    ExcelReport : Build custom multi-block worksheets with figures and notes.

    Examples
    --------
    >>> import io
    >>> from kivi.excel import write_table
    >>> from kivi.woe import woe_table
    >>> tbl = woe_table(["a", "a", "b", "b"], [1, 0, 0, 0])
    >>> buf = io.BytesIO()
    >>> write_table(tbl, buf, sheet_name="WOE", totals=True)
    >>> buf.getvalue()[:2]
    b'PK'
    """
    _layout.as_frame(table, "table")
    _check_target(target)
    _layout.validate_sheet_name(sheet_name)
    _rules.check_semantic(semantic)
    _check_column_rules(column_rules)
    _check_theme(theme)
    with ExcelReport(target, theme=theme, auto_format=semantic is not None) as report:
        ws = report.sheet(sheet_name)
        ws.add_table(
            table,
            title=title,
            include_index=include_index,
            semantic=semantic,
            column_rules=column_rules,
            autofilter=autofilter,
            freeze_header=freeze_header,
            totals=totals,
        )


def write_workbook(
    sheets: abc.Mapping[str, pd.DataFrame | pd.Series],
    target: str | os.PathLike[str] | typing.BinaryIO,
    *,
    include_index: bool = True,
    auto_format: bool = True,
    semantics: abc.Mapping[str, str | None] | None = None,
    column_rules: abc.Mapping[str, abc.Mapping[str, _rules.ColumnRule]] | None = None,
    autofilter: bool = True,
    freeze_header: bool = True,
    include_toc: bool = False,
    theme: _rules.Theme | None = None,
) -> None:
    """Export a mapping of named DataFrames or Series into one Excel workbook.

    Each entry in `sheets` becomes its own worksheet, formatted with kivi
    semantics unless overridden per sheet through `semantics` and
    `column_rules`. Optionally prepends a clickable ``Contents`` index sheet.

    Parameters
    ----------
    sheets : mapping of str to DataFrame or Series
        Ordered mapping from worksheet name to table. Must not be empty.
    target : str, os.PathLike or binary file-like
        Output ``.xlsx`` path or writable binary stream such as `io.BytesIO`.
    include_index : bool, default True
        Whether to include the index on every worksheet.
    auto_format : bool, default True
        Whether to enable kivi semantic formatting across the workbook.
    semantics : mapping of str to str or None, optional
        Per-sheet `semantic` override keyed by worksheet name, such as
        ``{"Feature_PSI": "stability", "Feature_IV": "information"}``.
    column_rules : mapping of str to mapping of str to ColumnRule, optional
        Per-sheet, per-column formatting overrides.
    autofilter : bool, default True
        Whether to enable AutoFilter on every table.
    freeze_header : bool, default True
        Whether to freeze the header and index columns on every table.
    include_toc : bool, default False
        Whether to prepend a ``Contents`` worksheet with internal links to
        every sheet.
    theme : Theme, optional
        Visual theme for the workbook.

    Raises
    ------
    ImportError
        If ``xlsxwriter`` is not installed.
    ValueError
        If `sheets` is empty or contains invalid sheet names or tables, if
        `semantics` or `column_rules` names an unknown sheet, or if any other
        argument is invalid.

    See Also
    --------
    write_table : Export a single table to one worksheet.
    ExcelReport : Full multi-block worksheet builder.

    Examples
    --------
    >>> import io
    >>> import pandas as pd
    >>> from kivi.excel import write_workbook
    >>> idx = pd.Index(["a", "b"], name="bin")
    >>> sheets = {
    ...     "Counts": pd.DataFrame({"total": [10, 20]}, index=idx),
    ...     "Rates": pd.DataFrame({"event_rate": [0.1, 0.2]}, index=idx),
    ... }
    >>> buf = io.BytesIO()
    >>> write_workbook(sheets, buf, include_toc=True)
    >>> buf.getvalue()[:2]
    b'PK'
    """
    _check_target(target)
    _rules._check_bool(include_index, "include_index")
    _rules._check_bool(auto_format, "auto_format")
    _rules._check_bool(autofilter, "autofilter")
    _rules._check_bool(freeze_header, "freeze_header")
    _rules._check_bool(include_toc, "include_toc")
    _check_theme(theme)
    raw_sheets: object = sheets
    if not isinstance(raw_sheets, abc.Mapping) or not raw_sheets:
        raise ValueError("sheets must be a non-empty mapping of sheet name to DataFrame or Series")
    seen: list[str] = ["Contents"] if include_toc else []
    validated_sheets: list[tuple[str, pd.DataFrame]] = []
    for name, tbl in raw_sheets.items():
        valid_name = _layout.validate_sheet_name(name, seen)
        seen.append(valid_name)
        validated_sheets.append((valid_name, _layout.as_frame(tbl, f"sheets[{name!r}]")))
    sheet_keys = {name for name, _ in validated_sheets}

    sem_map: dict[str, str | None] = {}
    if semantics is not None:
        if not isinstance(semantics, abc.Mapping):
            raise ValueError(f"semantics must be a mapping or None, got {type(semantics).__name__}")
        for name, sem in semantics.items():
            if name not in sheet_keys:
                raise ValueError(
                    f"semantics names unknown sheet {_validation.shown(name)}; "
                    f"available sheets: {_validation.shown_list(sorted(sheet_keys))}"
                )
            sem_map[name] = _rules.check_semantic(sem)

    rules_map: dict[str, dict[str, _rules.ColumnRule]] = {}
    if column_rules is not None:
        if not isinstance(column_rules, abc.Mapping):
            raise ValueError(
                f"column_rules must be a mapping or None, got {type(column_rules).__name__}"
            )
        for name, col_map in column_rules.items():
            if name not in sheet_keys:
                raise ValueError(
                    f"column_rules names unknown sheet {_validation.shown(name)}; "
                    f"available sheets: {_validation.shown_list(sorted(sheet_keys))}"
                )
            rules_map[name] = _check_column_rules(col_map)

    with ExcelReport(target, theme=theme, auto_format=auto_format) as report:
        if include_toc:
            toc = report.sheet("Contents")
            toc.add_heading("Workbook Contents")
            for name, _ in validated_sheets:
                toc.add_link(name)
        for name, frame in validated_sheets:
            ws = report.sheet(name)
            ws.add_table(
                frame,
                include_index=include_index,
                semantic=sem_map.get(name, "auto"),
                column_rules=rules_map.get(name),
                autofilter=autofilter,
                freeze_header=freeze_header,
            )
