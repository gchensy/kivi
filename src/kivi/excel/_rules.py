"""Immutable formatting rules, themes and semantic detection for Excel export."""

import dataclasses
import math
import re
import typing

import numpy as np
import pandas as pd

from .. import _validation

_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
_AXES = ("automatic", "midpoint", "none")
_ALIGNS = ("left", "center", "right")
_OPERATORS = (">", ">=", "<", "<=", "==", "!=", "between")

SEMANTICS: frozenset[str] = frozenset(
    {
        "correlation",
        "vintage",
        "transition",
        "transition_pd",
        "scorecard",
        "master_scale",
        "woe",
        "psi",
        "csi",
        "comparison",
        "stability",
        "information",
    }
)

_COUNT_COLUMNS: frozenset[str] = frozenset(
    {
        "total",
        "event",
        "non_event",
        "known",
        "reference",
        "current",
        "count",
        "missing",
        "distinct",
        "special",
        "bins",
        "periods",
        "hits",
        "unique_hits",
        "new_hits",
        "new_event",
        "approved",
        "approved_event",
        "true_positive",
        "false_positive",
        "true_negative",
        "false_negative",
        "at_risk",
        "competing",
        "censored",
        "exited",
        "min_bin_events",
        "reference_count",
        "current_count",
        "reference_event",
        "current_event",
        "unique_event",
    }
)

_PROBABILITY_COLUMNS: frozenset[str] = frozenset(
    {
        "probability",
        "mean_probability",
        "exposure_weighted_probability",
        "cumulative_pd",
        "hazard",
        "survival",
        "coverage",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "lgd",
    }
)

_METRIC_FOUR_DECIMALS: frozenset[str] = frozenset(
    {
        "ks",
        "validation_ks",
        "auc",
        "validation_auc",
        "gini",
        "validation_gini",
    }
)

_STAT_FOUR_DECIMALS: frozenset[str] = frozenset(
    {
        "coef",
        "se",
        "z",
        "statistic",
        "variance",
        "difference",
        "estimate",
        "lower",
        "upper",
        "estimated",
        "realized",
        "skewness",
        "kurtosis",
        "cv",
        "cr",
        "ci",
        "ri",
        "lambda_max",
        "weight",
        "brier",
        "reliability",
        "resolution",
        "uncertainty",
        "min_coefficient",
    }
)

_LIFT_COLUMNS: frozenset[str] = frozenset(
    {
        "lift",
        "cum_lift",
        "missing_lift",
        "non_missing_lift",
        "reference_lift",
        "current_lift",
    }
)

_PVALUE_COLUMNS: frozenset[str] = frozenset({"p_value", "chi2_p_value", "max_p_value"})

_AMOUNT_COLUMNS: frozenset[str] = frozenset(
    {
        "exposure",
        "ead",
        "recovery",
        "cost",
        "expected_loss",
        "expected_credit_loss",
        "approved_loss",
        "approved_revenue",
    }
)

_PROFIT_COLUMNS: frozenset[str] = frozenset({"profit", "emp"})

_RATE_SCALE_COLUMNS: frozenset[str] = frozenset(
    {
        "event_rate",
        "approved_event_rate",
        "expected_loss_rate",
        "reference_event_rate",
        "current_event_rate",
    }
)

_SHARE_BAR_COLUMNS: frozenset[str] = frozenset({"total_share", "exposure_share", "share"})

_WOE_COLUMNS: frozenset[str] = frozenset({"woe", "reference_woe", "current_woe", "woe_diff"})

_IV_COLUMNS: frozenset[str] = frozenset({"iv", "reference_iv", "current_iv"})

_NON_SUM_SHARES: frozenset[str] = frozenset(
    {
        "missing_share",
        "special_share",
        "min_bin_share",
        "zero_share",
        "full_share",
        "rejected_event_share",
        "rejected_non_event_share",
        "rejected_share",
        "top_share",
        "share_diff",
    }
)


def _check_hex(value: object, name: str) -> str:
    """Validate a 6-digit hexadecimal RGB color string such as ``'#2f5bd3'``."""
    if not isinstance(value, str) or not _HEX_COLOR.match(value):
        raise ValueError(
            f"{name} must be a '#RRGGBB' hex color string, got {_validation.shown_argument(value)}"
        )
    return value


def _check_finite(value: object, name: str) -> float:
    """Validate a finite real scalar, rejecting booleans."""
    if (
        isinstance(value, (bool, np.bool_))
        or not _validation.is_real(value)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number, got {_validation.shown_argument(value)}")
    return float(value)


def _check_positive(value: object, name: str) -> float:
    """Validate a finite positive real scalar, rejecting booleans."""
    number = _check_finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {_validation.shown_argument(value)}")
    return number


def _check_non_negative_int(value: object, name: str) -> int:
    """Validate a non-negative integer, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)) or not _validation.is_integral(value) or value < 0:
        raise ValueError(
            f"{name} must be a non-negative integer, got {_validation.shown_argument(value)}"
        )
    return int(value)


def _check_non_empty_str(value: object, name: str) -> str:
    """Validate a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"{name} must be a non-empty string, got {_validation.shown_argument(value)}"
        )
    return value


def _check_bool(value: object, name: str) -> bool:
    """Validate a Python boolean."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {_validation.shown_argument(value)}")
    return value


@dataclasses.dataclass(frozen=True)
class CellRange:
    """Closed 0-based coordinates of a block written to a worksheet.

    Every writing method of `SheetWriter` returns a `CellRange` so that later
    blocks, charts or hyperlinks can be anchored relative to an earlier table
    without off-by-one arithmetic.

    Parameters
    ----------
    sheet : str
        Name of the worksheet that holds the block.
    first_row : int
        Zero-based index of the first row of the block.
    first_col : int
        Zero-based index of the first column of the block.
    last_row : int
        Zero-based index of the last row of the block, inclusive.
    last_col : int
        Zero-based index of the last column of the block, inclusive.
    header_rows : int, default 0
        Number of header rows at the top of the block.
    total_rows : int, default 0
        Number of summary total rows at the bottom of the block.

    Raises
    ------
    ValueError
        If `sheet` is not a non-empty string, any coordinate or row count is
        not a non-negative integer, `last_row` is before `first_row`,
        `last_col` is before `first_col`, or `header_rows` plus `total_rows`
        exceeds the height of the block.

    See Also
    --------
    SheetWriter : Returns a `CellRange` from each write method.
    ExcelReport : Manages the workbook and its sheets.

    Examples
    --------
    >>> from kivi.excel import CellRange
    >>> block = CellRange("WOE", 1, 0, 6, 9, header_rows=1, total_rows=1)
    >>> (block.data_first_row, block.data_last_row)
    (2, 5)
    """

    sheet: str
    first_row: int
    first_col: int
    last_row: int
    last_col: int
    header_rows: int = 0
    total_rows: int = 0

    def __post_init__(self) -> None:
        """Validate coordinates and row counts."""
        _check_non_empty_str(self.sheet, "sheet")
        first_row = _check_non_negative_int(self.first_row, "first_row")
        first_col = _check_non_negative_int(self.first_col, "first_col")
        last_row = _check_non_negative_int(self.last_row, "last_row")
        last_col = _check_non_negative_int(self.last_col, "last_col")
        header_rows = _check_non_negative_int(self.header_rows, "header_rows")
        total_rows = _check_non_negative_int(self.total_rows, "total_rows")
        if last_row < first_row:
            raise ValueError(f"last_row ({last_row}) must be at least first_row ({first_row})")
        if last_col < first_col:
            raise ValueError(f"last_col ({last_col}) must be at least first_col ({first_col})")
        height = last_row - first_row + 1
        if header_rows + total_rows > height:
            raise ValueError(
                f"header_rows ({header_rows}) + total_rows ({total_rows}) exceeds block height "
                f"({height})"
            )
        object.__setattr__(self, "first_row", first_row)
        object.__setattr__(self, "first_col", first_col)
        object.__setattr__(self, "last_row", last_row)
        object.__setattr__(self, "last_col", last_col)
        object.__setattr__(self, "header_rows", header_rows)
        object.__setattr__(self, "total_rows", total_rows)

    @property
    def data_first_row(self) -> int:
        """Zero-based index of the first data row, below any header rows.

        Returns ``first_row + header_rows`` so conditional formatting and
        follow-up annotations can target the data body directly.

        Returns
        -------
        int
            ``first_row + header_rows``.

        See Also
        --------
        data_last_row : Last data row above any total rows.

        Examples
        --------
        >>> from kivi.excel import CellRange
        >>> CellRange("Report", 0, 0, 5, 3, header_rows=1).data_first_row
        1
        """
        return self.first_row + self.header_rows

    @property
    def data_last_row(self) -> int:
        """Zero-based index of the last data row, above any total rows.

        Returns ``last_row - total_rows`` so filters and conditional formats
        automatically exclude summary total rows.

        Returns
        -------
        int
            ``last_row - total_rows``.

        See Also
        --------
        data_first_row : First data row below any header rows.

        Examples
        --------
        >>> from kivi.excel import CellRange
        >>> CellRange("Report", 0, 0, 5, 3, header_rows=1, total_rows=1).data_last_row
        4
        """
        return self.last_row - self.total_rows


@dataclasses.dataclass(frozen=True)
class DataBar:
    """Data-bar conditional formatting rule for numeric columns.

    Supports solid fills and diverging positive/negative bars with a central
    axis, as used for weight of evidence, information value and share columns.

    Parameters
    ----------
    color : str, optional
        Hex RGB color (``'#RRGGBB'``) for positive bars. Uses the active
        `Theme` accent color when omitted.
    negative_color : str, optional
        Hex RGB color for negative bars. Uses `color` when omitted.
    solid : bool, default True
        Whether to use a solid fill rather than a gradient.
    axis : {'automatic', 'midpoint', 'none'}, default 'automatic'
        Placement of the zero axis for diverging bars.
    min_value : float, optional
        Fixed minimum bound of the bar scale. Auto-scaled when omitted.
    max_value : float, optional
        Fixed maximum bound of the bar scale. Auto-scaled when omitted.

    Raises
    ------
    ValueError
        If a color is not a ``'#RRGGBB'`` string, `solid` is not a boolean,
        `axis` is not one of the allowed strings, a bound is not finite, or
        `min_value` is not less than `max_value`.

    See Also
    --------
    ColumnRule : Attaches a `DataBar` to a specific column.
    ColorScale : Two- or three-color gradient rule.
    ThresholdRule : Value-based highlight rule.

    Examples
    --------
    >>> from kivi.excel import DataBar
    >>> bar = DataBar(color="#2f5bd3", negative_color="#d97706", axis="midpoint")
    >>> bar.solid
    True
    """

    color: str | None = None
    negative_color: str | None = None
    solid: bool = True
    axis: typing.Literal["automatic", "midpoint", "none"] = "automatic"
    min_value: float | None = None
    max_value: float | None = None

    def __post_init__(self) -> None:
        """Validate colors, axis mode and optional numeric bounds."""
        if self.color is not None:
            _check_hex(self.color, "color")
        if self.negative_color is not None:
            _check_hex(self.negative_color, "negative_color")
        _check_bool(self.solid, "solid")
        if not isinstance(self.axis, str) or self.axis not in _AXES:  # type: ignore[redundant-expr]  # rejects non-str values
            raise ValueError(
                f"axis must be one of {_AXES}, got {_validation.shown_argument(self.axis)}"
            )
        low = None if self.min_value is None else _check_finite(self.min_value, "min_value")
        high = None if self.max_value is None else _check_finite(self.max_value, "max_value")
        if low is not None and high is not None and low >= high:
            raise ValueError(f"min_value ({low}) must be less than max_value ({high})")
        object.__setattr__(self, "min_value", low)
        object.__setattr__(self, "max_value", high)


@dataclasses.dataclass(frozen=True)
class ColorScale:
    """Two- or three-color heatmap conditional formatting rule.

    Shades cells along a color ramp between `low_color`, an optional
    `mid_color`, and `high_color`, with either automatic data extremes or
    fixed numeric anchor points.

    Parameters
    ----------
    low_color : str, default '#ffffff'
        Hex RGB color (``'#RRGGBB'``) at the low end of the scale.
    mid_color : str, optional
        Hex RGB color at the midpoint for a three-color scale. Omit for a
        two-color scale.
    high_color : str, default '#2f5bd3'
        Hex RGB color at the high end of the scale.
    min_value : float, optional
        Fixed numeric anchor for `low_color`.
    mid_value : float, optional
        Fixed numeric anchor for `mid_color`; requires `mid_color`.
    max_value : float, optional
        Fixed numeric anchor for `high_color`.

    Raises
    ------
    ValueError
        If any color is not a ``'#RRGGBB'`` string, `mid_value` is given
        without `mid_color`, any numeric anchor is not finite, or the given
        anchors are not strictly increasing.

    See Also
    --------
    ColumnRule : Attaches a `ColorScale` to a column.
    DataBar : Bar-based conditional formatting rule.
    ThresholdRule : Value-based highlight rule.

    Examples
    --------
    >>> from kivi.excel import ColorScale
    >>> corr_scale = ColorScale(
    ...     low_color="#d97706", mid_color="#ffffff", high_color="#2f5bd3",
    ...     min_value=-1.0, mid_value=0.0, max_value=1.0,
    ... )
    >>> corr_scale.mid_value
    0.0
    """

    low_color: str = "#ffffff"
    mid_color: str | None = None
    high_color: str = "#2f5bd3"
    min_value: float | None = None
    mid_value: float | None = None
    max_value: float | None = None

    def __post_init__(self) -> None:
        """Validate colors and optional anchor ordering."""
        _check_hex(self.low_color, "low_color")
        if self.mid_color is not None:
            _check_hex(self.mid_color, "mid_color")
        _check_hex(self.high_color, "high_color")
        low = None if self.min_value is None else _check_finite(self.min_value, "min_value")
        mid = None if self.mid_value is None else _check_finite(self.mid_value, "mid_value")
        high = None if self.max_value is None else _check_finite(self.max_value, "max_value")
        if mid is not None and self.mid_color is None:
            raise ValueError("mid_value requires mid_color to be set")
        if low is not None and mid is not None and low >= mid:
            raise ValueError(f"min_value ({low}) must be less than mid_value ({mid})")
        if mid is not None and high is not None and mid >= high:
            raise ValueError(f"mid_value ({mid}) must be less than max_value ({high})")
        if low is not None and high is not None and low >= high:
            raise ValueError(f"min_value ({low}) must be less than max_value ({high})")
        object.__setattr__(self, "min_value", low)
        object.__setattr__(self, "mid_value", mid)
        object.__setattr__(self, "max_value", high)


@dataclasses.dataclass(frozen=True)
class ThresholdRule:
    """Conditional highlight rule triggered by a cell's value.

    Applies a background fill, font color and/or bold emphasis whenever a cell
    satisfies `operator` against `value`, such as PSI warning and alert
    thresholds or VIF cut-offs.

    Parameters
    ----------
    operator : {'>', '>=', '<', '<=', '==', '!=', 'between'}
        Comparison operator applied to each cell.
    value : float, str, bool or tuple of two float
        Comparison threshold. Pass a ``(low, high)`` pair with ``low <= high``
        for ``'between'``, a finite number for ordering comparisons, or a
        finite number, string or boolean for ``'=='`` and ``'!='``.
    bg_color : str, optional
        Hex RGB background fill color (``'#RRGGBB'``).
    font_color : str, optional
        Hex RGB font color (``'#RRGGBB'``).
    bold : bool, default False
        Whether matching cells are rendered in bold.
    stop_if_true : bool, default False
        Whether Excel stops evaluating later rules on a matching cell. Set to
        ``True`` on a stricter rule that precedes an overlapping ``'between'``
        rule.

    Raises
    ------
    ValueError
        If `operator` is unknown, `value` does not match `operator`, a color
        is not a ``'#RRGGBB'`` string, `bold` or `stop_if_true` is not a
        boolean, or none of `bg_color`, `font_color` and `bold` is set.

    See Also
    --------
    ColumnRule : Combines threshold rules with number format and alignment.
    DataBar : Bar-based conditional formatting rule.
    ColorScale : Two- or three-color gradient rule.

    Examples
    --------
    >>> from kivi.excel import ThresholdRule
    >>> alert = ThresholdRule(
    ...     ">=", 0.25, bg_color="#fee2e2", font_color="#991b1b", bold=True, stop_if_true=True
    ... )
    >>> alert.stop_if_true
    True
    """

    operator: typing.Literal[">", ">=", "<", "<=", "==", "!=", "between"]
    value: float | str | bool | tuple[float, float]
    bg_color: str | None = None
    font_color: str | None = None
    bold: bool = False
    stop_if_true: bool = False

    def __post_init__(self) -> None:
        """Validate operator, threshold value and visual attributes."""
        if not isinstance(self.operator, str) or self.operator not in _OPERATORS:  # type: ignore[redundant-expr]  # rejects non-str values
            raise ValueError(
                f"operator must be one of {_OPERATORS}, got "
                f"{_validation.shown_argument(self.operator)}"
            )
        if self.operator == "between":
            if not isinstance(self.value, tuple) or len(self.value) != 2:
                raise ValueError(
                    "value must be a (low, high) pair for operator 'between', got "
                    f"{_validation.shown_argument(self.value)}"
                )
            low = _check_finite(self.value[0], "value[0]")
            high = _check_finite(self.value[1], "value[1]")
            if low > high:
                raise ValueError(f"between bounds must satisfy low <= high, got ({low}, {high})")
            object.__setattr__(self, "value", (low, high))
        elif self.operator in ("==", "!="):
            if isinstance(self.value, (bool, np.bool_)):
                object.__setattr__(self, "value", bool(self.value))
            elif isinstance(self.value, str):
                pass
            else:
                object.__setattr__(self, "value", _check_finite(self.value, "value"))
        else:
            object.__setattr__(self, "value", _check_finite(self.value, "value"))
        if self.bg_color is not None:
            _check_hex(self.bg_color, "bg_color")
        if self.font_color is not None:
            _check_hex(self.font_color, "font_color")
        _check_bool(self.bold, "bold")
        _check_bool(self.stop_if_true, "stop_if_true")
        if self.bg_color is None and self.font_color is None and not self.bold:
            raise ValueError("ThresholdRule must set at least one of bg_color, font_color or bold")


@dataclasses.dataclass(frozen=True)
class ColumnRule:
    """Explicit format and conditional formatting override for one column.

    Fields left as ``None`` inherit the rule inferred from the column's kivi
    semantic or dtype; passing ``data_bar=False``, ``color_scale=False`` or
    ``thresholds=()`` disables the corresponding automatic rule.

    Parameters
    ----------
    num_format : str, optional
        Excel number format string, such as ``'0.00%'`` or ``'0.0000'``.
    align : {'left', 'center', 'right'}, optional
        Horizontal text alignment.
    width : float, optional
        Explicit Excel column width in character units. Must be positive.
    data_bar : DataBar or bool, optional
        A `DataBar` rule, ``True`` for a default accent bar, or ``False`` to
        suppress an automatic bar.
    color_scale : ColorScale or bool, optional
        A `ColorScale` rule or ``False`` to suppress an automatic color scale.
    thresholds : tuple of ThresholdRule, optional
        Threshold rules evaluated in order. Pass ``()`` to clear automatic
        thresholds, or leave as ``None`` to keep them.

    Raises
    ------
    ValueError
        If `num_format` is empty or not a string, `align` is invalid, `width`
        is not positive and finite, `data_bar` or `color_scale` has an
        unsupported type, or `thresholds` is not a tuple of `ThresholdRule`.

    See Also
    --------
    DataBar : Bar-based conditional formatting rule.
    ColorScale : Gradient conditional formatting rule.
    ThresholdRule : Value-based highlight rule.
    SheetWriter.add_table : Applies `column_rules` overrides when writing.

    Examples
    --------
    >>> from kivi.excel import ColumnRule
    >>> rule = ColumnRule(num_format="0.000", thresholds=())
    >>> rule.num_format
    '0.000'
    """

    num_format: str | None = None
    align: typing.Literal["left", "center", "right"] | None = None
    width: float | None = None
    data_bar: DataBar | bool | None = None
    color_scale: ColorScale | bool | None = None
    thresholds: tuple[ThresholdRule, ...] | None = None

    def __post_init__(self) -> None:
        """Validate every explicit override field."""
        if self.num_format is not None:
            _check_non_empty_str(self.num_format, "num_format")
        if self.align is not None and (
            not isinstance(self.align, str) or self.align not in _ALIGNS  # type: ignore[redundant-expr]  # rejects non-str values
        ):
            raise ValueError(
                f"align must be one of {_ALIGNS}, got {_validation.shown_argument(self.align)}"
            )
        if self.width is not None:
            object.__setattr__(self, "width", _check_positive(self.width, "width"))
        if self.data_bar is not None and not isinstance(self.data_bar, (DataBar, bool)):
            raise ValueError(
                f"data_bar must be a DataBar, bool or None, got {type(self.data_bar).__name__}"
            )
        if self.color_scale is not None and not (
            isinstance(self.color_scale, ColorScale) or self.color_scale is False
        ):
            raise ValueError(
                "color_scale must be a ColorScale, False or None, got "
                f"{_validation.shown_argument(self.color_scale)}"
            )
        if self.thresholds is not None:
            raw_thresholds: object = self.thresholds
            if not isinstance(raw_thresholds, tuple) or not all(
                isinstance(rule, ThresholdRule) for rule in raw_thresholds
            ):
                raise ValueError(
                    "thresholds must be a tuple of ThresholdRule, got "
                    f"{_validation.shown_argument(self.thresholds)}"
                )


@dataclasses.dataclass(frozen=True)
class Theme:
    """Visual theme for an Excel report, aligned with `kivi.plotting` colors.

    The default palette matches the blue, light blue, amber, red and slate
    colors of `kivi.plotting`, so tables and embedded figures share one look.

    Parameters
    ----------
    font_name : str, default 'Calibri'
        Worksheet font family name.
    font_size : int, default 10
        Base body font size in points.
    text_color : str, default '#1f2937'
        Primary text color.
    primary_color : str, default '#2f5bd3'
        Primary accent color, used for positive WOE bars, titles and links.
    accent_color : str, default '#9fb4ee'
        Secondary accent color, used for share, IV and KS data bars.
    warning_color : str, default '#d97706'
        Amber highlight color, used for negative WOE bars and moderate alerts.
    warning_bg : str, default '#fef3c7'
        Soft amber fill for warning threshold cells.
    warning_text : str, default '#92400e'
        Dark amber text color on `warning_bg`.
    alert_color : str, default '#dc2626'
        Red highlight color for severe alerts and high-risk heatmaps.
    alert_bg : str, default '#fee2e2'
        Soft red fill for alert threshold cells.
    alert_text : str, default '#991b1b'
        Dark red text color on `alert_bg`.
    muted_color : str, default '#6b7280'
        Muted gray text color for notes, subtitles and weak IV markers.
    header_bg : str, default '#1e3a8a'
        Dark navy header background color.
    header_text : str, default '#ffffff'
        Header text color.
    stripe_bg : str, default '#f8fafc'
        Alternating row fill when `zebra` is ``True``.
    total_bg : str, default '#eef2ff'
        Summary total row background fill.
    border_color : str, default '#d1d5db'
        Light gray cell border color.
    zebra : bool, default True
        Whether data rows use alternating `stripe_bg` shading.
    min_col_width : float, default 8.0
        Minimum automatic column width in Excel character units.
    max_col_width : float, default 42.0
        Maximum automatic column width in Excel character units.

    Raises
    ------
    ValueError
        If `font_name` is empty, `font_size` is not a positive integer, any
        color is not a ``'#RRGGBB'`` string, `zebra` is not a boolean, or the
        column width bounds are not positive with
        ``min_col_width <= max_col_width``.

    See Also
    --------
    ExcelReport : Accepts a `Theme` to style every worksheet.
    write_table : Accepts a `Theme` for single-table exports.

    Examples
    --------
    >>> from kivi.excel import Theme
    >>> theme = Theme(font_name="Microsoft YaHei", zebra=False)
    >>> theme.primary_color
    '#2f5bd3'
    """

    font_name: str = "Calibri"
    font_size: int = 10
    text_color: str = "#1f2937"
    primary_color: str = "#2f5bd3"
    accent_color: str = "#9fb4ee"
    warning_color: str = "#d97706"
    warning_bg: str = "#fef3c7"
    warning_text: str = "#92400e"
    alert_color: str = "#dc2626"
    alert_bg: str = "#fee2e2"
    alert_text: str = "#991b1b"
    muted_color: str = "#6b7280"
    header_bg: str = "#1e3a8a"
    header_text: str = "#ffffff"
    stripe_bg: str = "#f8fafc"
    total_bg: str = "#eef2ff"
    border_color: str = "#d1d5db"
    zebra: bool = True
    min_col_width: float = 8.0
    max_col_width: float = 42.0

    def __post_init__(self) -> None:
        """Validate theme typography, colors and width bounds."""
        _check_non_empty_str(self.font_name, "font_name")
        font_size = _validation.check_count(self.font_size, "font_size")
        for field_name in (
            "text_color",
            "primary_color",
            "accent_color",
            "warning_color",
            "warning_bg",
            "warning_text",
            "alert_color",
            "alert_bg",
            "alert_text",
            "muted_color",
            "header_bg",
            "header_text",
            "stripe_bg",
            "total_bg",
            "border_color",
        ):
            _check_hex(getattr(self, field_name), field_name)
        _check_bool(self.zebra, "zebra")
        min_w = _check_positive(self.min_col_width, "min_col_width")
        max_w = _check_positive(self.max_col_width, "max_col_width")
        if min_w > max_w:
            raise ValueError(f"min_col_width ({min_w}) must not exceed max_col_width ({max_w})")
        object.__setattr__(self, "font_size", font_size)
        object.__setattr__(self, "min_col_width", min_w)
        object.__setattr__(self, "max_col_width", max_w)


DEFAULT_THEME = Theme()


def check_semantic(semantic: object) -> str | None:
    """Validate a `semantic` option: ``'auto'``, ``None``, or a known table semantic."""
    if semantic is None or semantic == "auto":
        return semantic
    if isinstance(semantic, str) and semantic in SEMANTICS:
        return semantic
    allowed = ", ".join(sorted(SEMANTICS))
    raise ValueError(
        f"semantic must be 'auto', None or one of ({allowed}), got "
        f"{_validation.shown_argument(semantic)}"
    )


def detect_semantic(frame: pd.DataFrame) -> str | None:
    """Infer the kivi table semantic from index, column names and value structure."""
    idx_name = frame.index.name
    col_name = frame.columns.name
    col_set = {str(col) for col in frame.columns}

    if idx_name == "cohort" and col_name == "month_on_book":
        return "vintage"
    if idx_name == "before" and col_name == "after":
        return "transition"
    if idx_name == "state" and col_name == "horizon":
        return "transition_pd"
    if idx_name == "variable" and {"bin", "woe", "points"}.issubset(col_set):
        return "scorecard"
    if idx_name == "grade" and {"lower", "probability", "upper"}.issubset(col_set):
        return "master_scale"
    if idx_name == "bin" and {"reference_count", "current_count", "share_diff", "psi"}.issubset(
        col_set
    ):
        return "comparison"
    if idx_name == "bin" and {"reference_share", "current_share", "psi"}.issubset(col_set):
        return "psi"
    if idx_name == "bin" and {"reference_share", "current_share", "csi"}.issubset(col_set):
        return "csi"
    if idx_name == "bin" and {
        "non_event",
        "event",
        "total_share",
        "event_rate",
        "woe",
        "iv",
    }.issubset(col_set):
        return "woe"
    if idx_name == "period" and col_name == "variable":
        return "_period_matrix"
    if _looks_like_correlation(frame):
        return "correlation"
    return None


def _looks_like_correlation(frame: pd.DataFrame) -> bool:
    """Whether `frame` is a square numeric matrix with matching labels and values in [-1, 1]."""
    if len(frame) == 0 or len(frame) != len(frame.columns):
        return False
    if not frame.index.equals(frame.columns):
        return False
    if not all(_validation.is_real_dtype(dtype) for dtype in frame.dtypes):
        return False
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    finite = values[np.isfinite(values)]
    return bool(finite.size > 0 and np.all((finite >= -1.0 - 1e-9) & (finite <= 1.0 + 1e-9)))


def _all_integers(series: pd.Series) -> bool:
    """Whether every finite numeric value in `series` is a whole number."""
    if pd.api.types.is_integer_dtype(series.dtype):
        return True
    if not _validation.is_real_dtype(series.dtype):
        return False
    values = series.to_numpy(dtype=float, na_value=np.nan)
    finite = values[np.isfinite(values)]
    return bool(finite.size == 0 or np.all(np.floor(finite) == finite))


def _is_proportion_transition(frame: pd.DataFrame) -> bool:
    """Whether a transition matrix holds row probabilities rather than counts."""
    if frame.empty or not all(_validation.is_real_dtype(dtype) for dtype in frame.dtypes):
        return False
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    finite = values[np.isfinite(values)]
    if finite.size == 0 or np.any(finite < -1e-9) or np.any(finite > 1.0 + 1e-9):
        return False
    row_sums = np.nansum(values, axis=1)
    nonzero = row_sums[row_sums > 0]
    return bool(nonzero.size > 0 and np.all(np.abs(nonzero - 1.0) <= 1e-6))


def _has_small_probability(frame: pd.DataFrame) -> bool:
    """Whether any positive finite value in `frame` is smaller than 0.1%."""
    numeric_cols = [c for c in frame.columns if _validation.is_real_dtype(frame[c].dtype)]
    if not numeric_cols:
        return False
    values = frame[numeric_cols].to_numpy(dtype=float, na_value=np.nan)
    positive = values[np.isfinite(values) & (values > 0)]
    return bool(positive.size > 0 and float(positive.min()) < 0.001)


def _has_time_of_day(series: pd.Series) -> bool:
    """Whether a datetime series has any non-midnight timestamp."""
    if not isinstance(series.dtype, pd.DatetimeTZDtype) and pd.api.types.is_datetime64_any_dtype(
        series.dtype
    ):
        non_null = series.dropna()
        if non_null.empty:
            return False
        normalized = non_null.dt.normalize()
        return bool((non_null != normalized).any())
    return False


def psi_thresholds(theme: Theme) -> tuple[ThresholdRule, ThresholdRule]:
    """Return the standard PSI alert (>= 0.25) and warning (0.10..0.25) threshold rules.

    The ``>= 0.25`` rule comes first with ``stop_if_true=True`` so that the
    boundary value ``0.25`` receives the alert fill rather than the closed
    ``between (0.10, 0.25)`` warning rule.
    """
    return (
        ThresholdRule(
            ">=",
            0.25,
            bg_color=theme.alert_bg,
            font_color=theme.alert_text,
            bold=True,
            stop_if_true=True,
        ),
        ThresholdRule(
            "between",
            (0.10, 0.25),
            bg_color=theme.warning_bg,
            font_color=theme.warning_text,
        ),
    )


def default_matrix_scale(semantic: str | None, theme: Theme) -> ColorScale | None:
    """Return the default whole-matrix color scale for matrix-shaped kivi tables."""
    if semantic == "correlation":
        return ColorScale(
            low_color=theme.warning_color,
            mid_color="#ffffff",
            high_color=theme.primary_color,
            min_value=-1.0,
            mid_value=0.0,
            max_value=1.0,
        )
    if semantic in ("vintage", "transition_pd"):
        return ColorScale(
            low_color="#ffffff",
            mid_color="#fde68a",
            high_color=theme.alert_color,
        )
    if semantic == "transition":
        return ColorScale(low_color="#ffffff", high_color=theme.accent_color)
    if semantic == "information":
        return ColorScale(
            low_color="#ffffff",
            mid_color=theme.accent_color,
            high_color=theme.primary_color,
        )
    return None


def resolve_column_rule(
    col_name: str,
    series: pd.Series,
    *,
    semantic: str | None,
    frame: pd.DataFrame,
    theme: Theme,
    override: ColumnRule | None = None,
    auto_format: bool = True,
) -> ColumnRule:
    """Resolve the effective `ColumnRule` for one data column."""
    inferred = (
        _infer_column_rule(col_name, series, semantic=semantic, frame=frame, theme=theme)
        if auto_format
        else _dtype_fallback_rule(series)
    )
    if override is None:
        return inferred
    return _merge_rules(inferred, override, theme)


def _infer_column_rule(
    col_name: str,
    series: pd.Series,
    *,
    semantic: str | None,
    frame: pd.DataFrame,
    theme: Theme,
) -> ColumnRule:
    """Infer format, alignment and conditional formatting from table and column semantics."""
    # Table-wide matrix semantics take precedence over column names.
    if semantic == "correlation":
        return ColumnRule(num_format="0.00", align="right")
    if semantic in ("vintage", "transition_pd"):
        return ColumnRule(num_format="0.00%", align="right")
    if semantic == "transition":
        if _is_proportion_transition(frame):
            return ColumnRule(num_format="0.00%", align="right")
        fmt = "#,##0" if _all_integers(series) else "#,##0.00"
        return ColumnRule(num_format=fmt, align="right")
    if semantic == "stability":
        return ColumnRule(num_format="0.0000", align="right", thresholds=psi_thresholds(theme))
    if semantic in ("information", "_period_matrix"):
        return ColumnRule(num_format="0.0000", align="right")
    if semantic == "master_scale" and col_name in ("lower", "probability", "upper"):
        small = _has_small_probability(frame[["lower", "probability", "upper"]])
        fmt = "0.000%" if small else "0.00%"
        bar = (
            DataBar(color=theme.accent_color, solid=True, min_value=0.0)
            if col_name == "probability"
            else None
        )
        return ColumnRule(num_format=fmt, align="right", data_bar=bar)

    # Column-level kivi semantic mapping.
    if col_name in _WOE_COLUMNS:
        return ColumnRule(
            num_format="0.0000",
            align="right",
            data_bar=DataBar(
                color=theme.primary_color,
                negative_color=theme.warning_color,
                solid=True,
                axis="midpoint",
            ),
        )
    if col_name in _IV_COLUMNS:
        thresholds: tuple[ThresholdRule, ...] = ()
        if col_name == "iv" and frame.index.name == "variable":
            thresholds = (
                ThresholdRule("<", 0.02, font_color=theme.muted_color),
                ThresholdRule(
                    ">=", 0.30, bg_color=theme.total_bg, font_color=theme.primary_color, bold=True
                ),
            )
        return ColumnRule(
            num_format="0.0000",
            align="right",
            data_bar=DataBar(color=theme.accent_color, solid=True, min_value=0.0),
            thresholds=thresholds,
        )
    if col_name in ("psi", "csi"):
        return ColumnRule(num_format="0.0000", align="right", thresholds=psi_thresholds(theme))
    if col_name in _METRIC_FOUR_DECIMALS:
        bar = (
            DataBar(color=theme.accent_color, solid=True, min_value=0.0)
            if col_name in ("ks", "validation_ks")
            else None
        )
        return ColumnRule(num_format="0.0000", align="right", data_bar=bar)
    if col_name in _LIFT_COLUMNS:
        return ColumnRule(
            num_format="0.00",
            align="right",
            thresholds=(ThresholdRule(">=", 1.0, font_color=theme.primary_color, bold=True),),
        )
    if col_name == "points":
        fmt = "#,##0" if _all_integers(series) else "0.0"
        bar = DataBar(color=theme.accent_color, solid=True) if semantic == "scorecard" else None
        return ColumnRule(num_format=fmt, align="right", data_bar=bar)
    if col_name.endswith("_rate") or col_name == "event_rate_diff":
        scale = (
            ColorScale(low_color="#ffffff", high_color="#fde68a")
            if col_name in _RATE_SCALE_COLUMNS
            else None
        )
        return ColumnRule(num_format="0.00%", align="right", color_scale=scale)
    if col_name.endswith("_share") or col_name in ("share", "share_diff"):
        bar = (
            DataBar(color=theme.accent_color, solid=True, min_value=0.0)
            if col_name in _SHARE_BAR_COLUMNS
            else None
        )
        return ColumnRule(num_format="0.00%", align="right", data_bar=bar)
    if col_name in _PROBABILITY_COLUMNS:
        return ColumnRule(num_format="0.00%", align="right")
    if col_name in _PVALUE_COLUMNS:
        return ColumnRule(
            num_format="0.0000",
            align="right",
            thresholds=(ThresholdRule("<", 0.05, bg_color=theme.total_bg, bold=True),),
        )
    if col_name == "vif":
        return ColumnRule(
            num_format="0.00",
            align="right",
            thresholds=(
                ThresholdRule(
                    ">=",
                    10.0,
                    bg_color=theme.alert_bg,
                    font_color=theme.alert_text,
                    bold=True,
                    stop_if_true=True,
                ),
                ThresholdRule(">=", 5.0, bg_color=theme.warning_bg, font_color=theme.warning_text),
            ),
        )
    if col_name in _STAT_FOUR_DECIMALS:
        stat_thresholds: tuple[ThresholdRule, ...] = ()
        if col_name == "min_coefficient":
            stat_thresholds = (
                ThresholdRule("<=", 0.0, bg_color=theme.warning_bg, font_color=theme.warning_text),
            )
        elif col_name == "coef":
            stat_thresholds = (
                ThresholdRule("<", 0.0, bg_color=theme.warning_bg, font_color=theme.warning_text),
            )
        return ColumnRule(num_format="0.0000", align="right", thresholds=stat_thresholds)
    if col_name in _COUNT_COLUMNS and _validation.is_real_dtype(series.dtype):
        fmt = "#,##0" if _all_integers(series) else "#,##0.00"
        return ColumnRule(num_format=fmt, align="right")
    if col_name in _AMOUNT_COLUMNS:
        return ColumnRule(num_format="#,##0.00", align="right")
    if col_name in _PROFIT_COLUMNS:
        bar = (
            DataBar(
                color=theme.primary_color,
                negative_color=theme.alert_color,
                solid=True,
                axis="midpoint",
            )
            if col_name == "profit"
            else None
        )
        return ColumnRule(num_format="#,##0.00;[Red]-#,##0.00", align="right", data_bar=bar)
    if col_name == "trend":
        return ColumnRule(
            align="center",
            thresholds=(
                ThresholdRule(
                    "==", "irregular", bg_color=theme.warning_bg, font_color=theme.warning_text
                ),
            ),
        )
    if col_name == "tied_bins":
        return ColumnRule(
            align="center",
            thresholds=(
                ThresholdRule("==", True, bg_color=theme.warning_bg, font_color=theme.warning_text),
            ),
        )
    if col_name in ("kind", "operator"):
        return ColumnRule(align="center")
    if col_name in ("bin", "variable"):
        return ColumnRule(align="left")
    return _dtype_fallback_rule(series)


def _dtype_fallback_rule(series: pd.Series) -> ColumnRule:
    """Fallback alignment and number format derived solely from a column's dtype."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return ColumnRule(align="center")
    if pd.api.types.is_integer_dtype(dtype):
        return ColumnRule(num_format="#,##0", align="right")
    if _validation.is_real_dtype(dtype):
        return ColumnRule(num_format="#,##0.00", align="right")
    if not isinstance(dtype, pd.DatetimeTZDtype) and pd.api.types.is_datetime64_any_dtype(dtype):
        fmt = "yyyy-mm-dd hh:mm:ss" if _has_time_of_day(series) else "yyyy-mm-dd"
        return ColumnRule(num_format=fmt, align="center")
    return ColumnRule(align="left")


def _merge_rules(base: ColumnRule, override: ColumnRule, theme: Theme) -> ColumnRule:
    """Merge an explicit `ColumnRule` override onto an inferred rule."""
    num_format = override.num_format if override.num_format is not None else base.num_format
    align = override.align if override.align is not None else base.align
    width = override.width if override.width is not None else base.width
    data_bar: DataBar | bool | None
    if override.data_bar is None:
        data_bar = base.data_bar
    elif override.data_bar is False:
        data_bar = None
    elif override.data_bar is True:
        data_bar = DataBar(color=theme.accent_color, solid=True)
    else:
        data_bar = override.data_bar
    color_scale: ColorScale | bool | None
    if override.color_scale is None:
        color_scale = base.color_scale
    elif override.color_scale is False:
        color_scale = None
    else:
        color_scale = override.color_scale
    thresholds = base.thresholds if override.thresholds is None else override.thresholds
    return ColumnRule(
        num_format=num_format,
        align=align,
        width=width,
        data_bar=data_bar,
        color_scale=color_scale,
        thresholds=thresholds,
    )


def compute_auto_totals(frame: pd.DataFrame, semantic: str | None) -> dict[str, object]:
    """Compute summary totals for additive columns of a kivi table."""
    totals: dict[str, object] = {}
    for col in frame.columns:
        name = str(col)
        series = frame[col]
        if not _validation.is_real_dtype(series.dtype):
            continue
        if name in _COUNT_COLUMNS or name in _AMOUNT_COLUMNS or name in _PROFIT_COLUMNS:
            totals[name] = _sum_series(series)
        elif name in _IV_COLUMNS or name in ("psi", "csi"):
            totals[name] = float(series.sum(min_count=1)) if series.notna().any() else None
        elif (
            (name.endswith("_share") or name == "share")
            and not name.startswith("cum_")
            and name not in _NON_SUM_SHARES
        ):
            totals[name] = float(series.sum(min_count=1)) if series.notna().any() else None
        elif name == "share_diff" and semantic == "comparison":
            totals[name] = float(series.sum(min_count=1)) if series.notna().any() else None

    # Derive overall event rates on total rows when count columns are present.
    if (
        "event_rate" in frame.columns
        and "event" in totals
        and "total" in totals
        and isinstance(totals["event"], (int, float))
        and isinstance(totals["total"], (int, float))
        and totals["total"] > 0
    ):
        totals["event_rate"] = float(totals["event"]) / float(totals["total"])

    if semantic == "comparison":
        ref_count = totals.get("reference_count")
        cur_count = totals.get("current_count")
        ref_event = totals.get("reference_event")
        cur_event = totals.get("current_event")
        if (
            "reference_event_rate" in frame.columns
            and isinstance(ref_count, (int, float))
            and isinstance(ref_event, (int, float))
            and ref_count > 0
        ):
            totals["reference_event_rate"] = float(ref_event) / float(ref_count)
        if (
            "current_event_rate" in frame.columns
            and isinstance(cur_count, (int, float))
            and isinstance(cur_event, (int, float))
            and cur_count > 0
        ):
            totals["current_event_rate"] = float(cur_event) / float(cur_count)
        ref_rate = totals.get("reference_event_rate")
        cur_rate = totals.get("current_event_rate")
        if (
            "event_rate_diff" in frame.columns
            and isinstance(ref_rate, float)
            and isinstance(cur_rate, float)
        ):
            totals["event_rate_diff"] = cur_rate - ref_rate
    return totals


def _sum_series(series: pd.Series) -> int | float | None:
    """Sum a numeric series, keeping Python int when all finite entries are whole numbers."""
    if not series.notna().any():
        return None
    total = float(series.sum())
    if _all_integers(series) and math.isfinite(total):
        return int(round(total))
    return total
