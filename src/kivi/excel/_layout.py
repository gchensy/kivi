"""Pure-Python layout, sheet-name validation, CJK width and cell normalization helpers."""

import datetime
import math
import re
import struct
import unicodedata
from collections import abc

import numpy as np
import pandas as pd

from .. import _validation

_FORBIDDEN_SHEET_CHARS = frozenset(r"\/?*[]:")
_CELL_REF = re.compile(r"^[A-Za-z]{1,3}[1-9][0-9]*$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_SAMPLE_LIMIT = 2000
_SAMPLE_EDGE = 1000
_DEFAULT_DPI = 96.0


def validate_sheet_name(name: object, existing: abc.Collection[str] = ()) -> str:
    """Validate an Excel worksheet name against OOXML rules and existing sheets."""
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"sheet name must be a non-empty string, got {_validation.shown_argument(name)}"
        )
    if len(name) > 31:
        raise ValueError(
            f"sheet name must be at most 31 characters, got {len(name)} for "
            f"{_validation.shown(name)}"
        )
    bad = sorted(ch for ch in set(name) if ch in _FORBIDDEN_SHEET_CHARS)
    if bad:
        raise ValueError(
            f"sheet name must not contain {_validation.shown_list(bad)}, got "
            f"{_validation.shown(name)}"
        )
    if name.startswith("'") or name.endswith("'"):
        raise ValueError(
            f"sheet name must not start or end with an apostrophe, got {_validation.shown(name)}"
        )
    folded = name.casefold()
    for other in existing:
        if other.casefold() == folded:
            raise ValueError(
                f"sheet name {_validation.shown(name)} duplicates existing sheet "
                f"{_validation.shown(other)} (sheet names are case-insensitive)"
            )
    return name


def internal_sheet_url(sheet_name: str, cell: object = "A1") -> str:
    """Build an Excel internal hyperlink target with safe single-quote escaping."""
    validate_sheet_name(sheet_name)
    if not isinstance(cell, str) or not _CELL_REF.match(cell):
        raise ValueError(
            f"cell must be an A1-style reference such as 'A1', got "
            f"{_validation.shown_argument(cell)}"
        )
    escaped = sheet_name.replace("'", "''")
    return f"internal:'{escaped}'!{cell.upper()}"


def display_width(text: str) -> float:
    """Estimate Excel character width of a string, accounting for CJK wide characters."""
    if not text:
        return 0.0
    widest = 0.0
    for line in text.splitlines() or [""]:
        width = 0.0
        for ch in line:
            width += 2.1 if unicodedata.east_asian_width(ch) in ("W", "F") else 1.05
        if width > widest:
            widest = width
    return widest


def format_preview(kind: str, value: object, num_format: str | None) -> str:
    """Estimate rendered cell text for automatic column width sizing."""
    if kind == "blank":
        return ""
    if kind == "bool":
        return "TRUE" if value else "FALSE"
    if kind == "string":
        return str(value)
    if kind == "date" and isinstance(value, datetime.date):
        return value.strftime("%Y-%m-%d")
    if kind == "datetime" and isinstance(value, datetime.datetime):
        if num_format and "hh" in num_format.lower():
            return value.strftime("%Y-%m-%d %H:%M:%S")
        return value.strftime("%Y-%m-%d")
    if kind == "number" and isinstance(value, (int, float)):
        return _preview_number(value, num_format)
    return str(value)


def _preview_number(value: int | float, num_format: str | None) -> str:
    """Approximate the formatted display string of a number for width estimation."""
    if not num_format:
        return f"{value:g}"
    section = num_format.split(";", 1)[0]
    if "%" in section:
        decimals = _decimal_places(section)
        return f"{value * 100:,.{decimals}f}%" if "," in section else f"{value * 100:.{decimals}f}%"
    decimals = _decimal_places(section)
    if "," in section:
        return f"{value:,.{decimals}f}"
    if "." in section or section in ("0", "#"):
        return f"{value:.{decimals}f}"
    return f"{value:g}"


def _decimal_places(format_section: str) -> int:
    """Count decimal digits requested by a positive Excel numeric format section."""
    if "." not in format_section:
        return 0
    frac = format_section.split(".", 1)[1]
    count = 0
    for ch in frac:
        if ch in ("0", "#", "?"):
            count += 1
        else:
            break
    return count


def estimate_column_width(
    headers: abc.Sequence[str],
    previews: abc.Sequence[str],
    *,
    min_width: float,
    max_width: float,
    has_filter: bool = False,
    has_data_bar: bool = False,
) -> float:
    """Estimate a column's Excel width from header labels and formatted cell previews."""
    header_width = max((display_width(h) for h in headers), default=0.0)
    if has_filter:
        header_width += 3.0
    if len(previews) > _SAMPLE_LIMIT:
        sampled: abc.Iterable[str] = (*previews[:_SAMPLE_EDGE], *previews[-_SAMPLE_EDGE:])
    else:
        sampled = previews
    body_width = max((display_width(v) for v in sampled), default=0.0)
    if has_data_bar:
        body_width += 2.0
    width = max(header_width, body_width) + 2.0
    return min(max(width, min_width), max_width)


def normalize_cell(value: object, *, is_index: bool = False) -> tuple[str, object]:
    """Normalize any pandas or Python scalar into a safe ``(kind, value)`` pair.

    Returns ``kind`` in ``{'blank', 'string', 'number', 'bool', 'datetime', 'date'}``.
    Missing values become ``('string', 'NaN')`` in index columns and
    ``('blank', None)`` in data cells; infinities become ``'inf'`` / ``'-inf'``;
    intervals, periods and timezone-aware timestamps become explicit strings.
    """
    if _validation.is_missing(value):
        return ("string", "NaN") if is_index else ("blank", None)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (pd.Interval, pd.Period)):
        return ("string", str(value))
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            return ("string", value.isoformat())
        return ("datetime", value.to_pydatetime())
    if isinstance(value, np.datetime64):
        ts = pd.Timestamp(value)
        return ("datetime", ts.to_pydatetime())
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            return ("string", value.isoformat())
        return ("datetime", value)
    if isinstance(value, datetime.date):
        return ("date", value)
    if _validation.is_real(value):
        number = float(value)
        if math.isinf(number):
            return ("string", "inf" if number > 0 else "-inf")
        if _validation.is_integral(value):
            return ("number", int(value))
        return ("number", number)
    return ("string", str(value))


def as_frame(table: object, name: str = "table") -> pd.DataFrame:
    """Validate `table` as a DataFrame or Series and return a DataFrame without mutating input."""
    if isinstance(table, pd.DataFrame):
        return table
    if isinstance(table, pd.Series):
        col_name = "value" if table.name is None else table.name
        return table.to_frame(name=col_name)
    raise ValueError(f"{name} must be a pandas DataFrame or Series, got {type(table).__name__}")


def index_columns(index: pd.Index) -> tuple[list[str], list[list[object]]]:
    """Expand a single-level Index or MultiIndex into unmerged header names and column lists."""
    if isinstance(index, pd.MultiIndex):
        headers = ["" if name is None else str(name) for name in index.names]
        columns = [index.get_level_values(level).tolist() for level in range(index.nlevels)]
        return headers, columns
    header = "" if index.name is None else str(index.name)
    return [header], [index.tolist()]


def column_header_rows(columns: pd.Index) -> list[list[str]]:
    """Return one list of header labels per column-index level."""
    if isinstance(columns, pd.MultiIndex):
        return [
            ["" if _validation.is_missing(v) else str(v) for v in columns.get_level_values(level)]
            for level in range(columns.nlevels)
        ]
    return [["" if _validation.is_missing(v) else str(v) for v in columns]]


def column_key(col: object) -> str:
    """Return the string key identifying a column for semantic lookup and rule matching."""
    if isinstance(col, tuple):
        return str(col[-1])
    return str(col)


def image_dimensions(data: bytes) -> tuple[int, int, float, float]:
    """Parse pixel width, pixel height and X/Y DPI from PNG or JPEG bytes without Pillow.

    Falls back to ``(600, 400, 96.0, 96.0)`` for other image formats supported
    by xlsxwriter such as GIF or BMP.
    """
    if len(data) >= 24 and data[:8] == _PNG_SIGNATURE and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        dpi_x, dpi_y = _png_dpi(data)
        return width, height, dpi_x, dpi_y
    jpeg = _jpeg_dimensions(data)
    if jpeg is not None:
        return jpeg[0], jpeg[1], _DEFAULT_DPI, _DEFAULT_DPI
    return 600, 400, _DEFAULT_DPI, _DEFAULT_DPI


def _png_dpi(data: bytes) -> tuple[float, float]:
    """Read optional PNG ``pHYs`` chunk to recover DPI; default to 96 DPI."""
    pos = 8
    limit = len(data)
    while pos + 12 <= limit:
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_end = pos + 8 + length
        if chunk_type == b"pHYs" and length == 9 and chunk_end <= limit:
            ppu_x, ppu_y, unit = struct.unpack(">IIB", data[pos + 8 : chunk_end])
            if unit == 1 and ppu_x > 0 and ppu_y > 0:
                return ppu_x * 0.0254, ppu_y * 0.0254
            return _DEFAULT_DPI, _DEFAULT_DPI
        if chunk_type == b"IDAT" or chunk_type == b"IEND":
            break
        pos = chunk_end + 4
    return _DEFAULT_DPI, _DEFAULT_DPI


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Scan JPEG SOF markers for ``(width, height)``, or return None if not JPEG."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    pos = 2
    limit = len(data)
    while pos + 4 <= limit:
        if data[pos] != 0xFF:
            return None
        while pos < limit and data[pos] == 0xFF:
            pos += 1
        if pos >= limit:
            return None
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > limit:
            return None
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > limit:
            return None
        if marker in (0xC0, 0xC1, 0xC2) and seg_len >= 7:
            height, width = struct.unpack(">HH", data[pos + 3 : pos + 7])
            return width, height
        pos += seg_len
    return None


def image_span(
    width_px: int,
    height_px: int,
    *,
    dpi_x: float = _DEFAULT_DPI,
    dpi_y: float = _DEFAULT_DPI,
    scale: float = 1.0,
    row_height_pt: float = 15.0,
    col_width_px: float = 64.0,
) -> tuple[int, int]:
    """Convert image pixel dimensions and DPI into occupied worksheet ``(rows, cols)``."""
    logical_w = width_px * (_DEFAULT_DPI / dpi_x) * scale
    logical_h = height_px * (_DEFAULT_DPI / dpi_y) * scale
    row_px = row_height_pt * (_DEFAULT_DPI / 72.0)
    rows = max(1, math.ceil(logical_h / row_px))
    cols = max(1, math.ceil(logical_w / col_width_px))
    return rows, cols
