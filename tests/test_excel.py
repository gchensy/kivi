"""Tests for kivi.excel rules, layout, OOXML output, charts and report templates."""

import dataclasses
import datetime
import io
import math
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np
import pandas as pd
import pytest

from kivi import excel
from kivi.calibration import assign_grades, backtest_table, calibration_table, master_scale
from kivi.datasets import load_bank, make_loan_panel
from kivi.excel import (
    CellRange,
    ColorScale,
    ColumnRule,
    DataBar,
    ExcelReport,
    Theme,
    ThresholdRule,
    _layout,
    _rules,
    monitoring_report,
    scorecard_report,
    write_table,
    write_workbook,
)
from kivi.lifetime import stage_table, transition_pd
from kivi.metrics import gains_table, roc_table
from kivi.monitoring import information_table, monitoring_table, stability_table
from kivi.plotting import comparison_chart, woe_chart
from kivi.scorecard import ScorecardSpec
from kivi.selection import logistic_regression, selection_path, vif
from kivi.spec import fit_spec
from kivi.stability import comparison_table, csi_table, psi_table
from kivi.strategy import cutoff_table
from kivi.univariate import profile_table
from kivi.vintage import default_rate_table, roll_rates, transition_matrix, vintage_table
from kivi.woe import woe_table

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_X14 = "http://schemas.microsoft.com/office/spreadsheetml/2009/9/main"
NS_XM = "http://schemas.microsoft.com/office/excel/2006/main"
NS_XDR = "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"

BUILTIN_NUMFMTS = {
    0: "General",
    1: "0",
    2: "0.00",
    3: "#,##0",
    4: "#,##0.00",
    9: "0%",
    10: "0.00%",
    14: "mm-dd-yy",
    22: "m/d/yy h:mm",
}


def _tiny_png(*, width: int = 20, height: int = 12, dpi: int | None = None) -> bytes:
    """Build a minimal valid PNG in pure Python, optionally with a pHYs DPI chunk."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunks = [chunk(b"IHDR", ihdr)]
    if dpi is not None:
        ppm = int(round(dpi / 0.0254))
        chunks.append(chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1)))
    raw_rows = b"".join(b"\x00" + b"\x2f\x5b\xd3" * width for _ in range(height))
    chunks.append(chunk(b"IDAT", zlib.compress(raw_rows)))
    chunks.append(chunk(b"IEND", b""))
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunks)


def _tiny_jpeg(width: int = 32, height: int = 16) -> bytes:
    """Build a minimal JPEG byte sequence containing an SOF0 dimension header."""
    # SOI + APP0 (minimal) + SOF0 (width, height) + EOI
    app0 = b"\xff\xe0" + struct.pack(">H", 6) + b"JFIF"
    sof0_body = struct.pack(">BHHB", 8, height, width, 1) + b"\x01\x11\x00"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_body) + 2) + sof0_body
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


class _XlsxInspector:
    """Pure-stdlib OOXML reader for asserting workbook structure and formatting."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            self.namelist = zf.namelist()
            self.files = {name: zf.read(name) for name in self.namelist}

        wb_root = ET.fromstring(self.files["xl/workbook.xml"])
        rels_root = ET.fromstring(self.files["xl/_rels/workbook.xml.rels"])
        rel_targets = {el.attrib["Id"]: el.attrib["Target"] for el in rels_root}
        self.sheets: list[str] = []
        self._sheet_paths: dict[str, str] = {}
        for sheet_el in wb_root.findall(f".//{{{NS_MAIN}}}sheet"):
            name = sheet_el.attrib["name"]
            rid = sheet_el.attrib[f"{{{NS_REL}}}id"]
            target = rel_targets[rid]
            path = target.lstrip("/") if target.startswith("xl/") else f"xl/{target.lstrip('/')}"
            self.sheets.append(name)
            self._sheet_paths[name] = path

        self.shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in self.files:
            ss_root = ET.fromstring(self.files["xl/sharedStrings.xml"])
            for si in ss_root.findall(f"{{{NS_MAIN}}}si"):
                text = "".join(t.text or "" for t in si.iter(f"{{{NS_MAIN}}}t"))
                self.shared_strings.append(text)

        styles_root = ET.fromstring(self.files["xl/styles.xml"])
        self.num_fmts = dict(BUILTIN_NUMFMTS)
        for nf in styles_root.findall(f".//{{{NS_MAIN}}}numFmt"):
            self.num_fmts[int(nf.attrib["numFmtId"])] = nf.attrib["formatCode"]

        self.fonts: list[dict[str, object]] = []
        for font_el in styles_root.findall(f"{{{NS_MAIN}}}fonts/{{{NS_MAIN}}}font"):
            color_el = font_el.find(f"{{{NS_MAIN}}}color")
            name_el = font_el.find(f"{{{NS_MAIN}}}name")
            size_el = font_el.find(f"{{{NS_MAIN}}}sz")
            self.fonts.append(
                {
                    "bold": font_el.find(f"{{{NS_MAIN}}}b") is not None,
                    "italic": font_el.find(f"{{{NS_MAIN}}}i") is not None,
                    "color": None if color_el is None else color_el.attrib.get("rgb"),
                    "name": None if name_el is None else name_el.attrib.get("val"),
                    "size": None if size_el is None else float(size_el.attrib["val"]),
                }
            )

        self.fills: list[str | None] = []
        for fill_el in styles_root.findall(f"{{{NS_MAIN}}}fills/{{{NS_MAIN}}}fill"):
            pf = fill_el.find(f"{{{NS_MAIN}}}patternFill")
            fg = None if pf is None else pf.find(f"{{{NS_MAIN}}}fgColor")
            self.fills.append(None if fg is None else fg.attrib.get("rgb"))

        self.borders: list[dict[str, str | None]] = []
        for b_el in styles_root.findall(f"{{{NS_MAIN}}}borders/{{{NS_MAIN}}}border"):
            sides: dict[str, str | None] = {}
            for side in ("left", "right", "top", "bottom"):
                s_el = b_el.find(f"{{{NS_MAIN}}}{side}")
                sides[side] = None if s_el is None else s_el.attrib.get("style")
            self.borders.append(sides)

        self.cell_xfs: list[dict[str, object]] = []
        for xf in styles_root.findall(f"{{{NS_MAIN}}}cellXfs/{{{NS_MAIN}}}xf"):
            num_id = int(xf.attrib.get("numFmtId", 0))
            font_id = int(xf.attrib.get("fontId", 0))
            fill_id = int(xf.attrib.get("fillId", 0))
            border_id = int(xf.attrib.get("borderId", 0))
            align_el = xf.find(f"{{{NS_MAIN}}}alignment")
            self.cell_xfs.append(
                {
                    "num_format": self.num_fmts.get(num_id, str(num_id)),
                    "font": self.fonts[font_id],
                    "fill": self.fills[fill_id],
                    "border": self.borders[border_id],
                    "align": None if align_el is None else align_el.attrib.get("horizontal"),
                }
            )

    def _sheet_root(self, sheet: str) -> ET.Element:
        return ET.fromstring(self.files[self._sheet_paths[sheet]])

    def cells(self, sheet: str) -> dict[str, dict[str, object]]:
        root = self._sheet_root(sheet)
        out: dict[str, dict[str, object]] = {}
        for c in root.findall(f".//{{{NS_MAIN}}}sheetData/{{{NS_MAIN}}}row/{{{NS_MAIN}}}c"):
            ref = c.attrib["r"]
            ctype = c.attrib.get("t", "n")
            style_idx = int(c.attrib.get("s", 0))
            f_el = c.find(f"{{{NS_MAIN}}}f")
            v_el = c.find(f"{{{NS_MAIN}}}v")
            val: object
            if v_el is None or v_el.text is None:
                val = None
            elif ctype == "s":
                val = self.shared_strings[int(v_el.text)]
            elif ctype == "b":
                val = v_el.text == "1"
            elif ctype == "n":
                val = float(v_el.text)
            else:
                val = v_el.text
            out[ref] = {
                "type": ctype,
                "value": val,
                "formula": None if f_el is None else f_el.text,
                "style": self.cell_xfs[style_idx],
            }
        return out

    def autofilter(self, sheet: str) -> str | None:
        el = self._sheet_root(sheet).find(f"{{{NS_MAIN}}}autoFilter")
        return None if el is None else el.attrib.get("ref")

    def freeze_pane(self, sheet: str) -> tuple[int, int] | None:
        pane = self._sheet_root(sheet).find(f".//{{{NS_MAIN}}}pane")
        if pane is None or pane.attrib.get("state") != "frozen":
            return None
        return (int(pane.attrib.get("ySplit", 0)), int(pane.attrib.get("xSplit", 0)))

    def col_widths(self, sheet: str) -> dict[int, float]:
        widths: dict[int, float] = {}
        for col_el in self._sheet_root(sheet).findall(f".//{{{NS_MAIN}}}cols/{{{NS_MAIN}}}col"):
            width = float(col_el.attrib["width"])
            for idx in range(int(col_el.attrib["min"]), int(col_el.attrib["max"]) + 1):
                widths[idx] = width
        return widths

    def conditional_formats(self, sheet: str) -> list[dict[str, object]]:
        root = self._sheet_root(sheet)
        results: list[dict[str, object]] = []
        for cf in root.findall(f"{{{NS_MAIN}}}conditionalFormatting"):
            rules = []
            for rule in cf.findall(f"{{{NS_MAIN}}}cfRule"):
                formulas = [el.text for el in rule.findall(f"{{{NS_MAIN}}}formula")]
                rules.append(
                    {
                        "type": rule.attrib.get("type"),
                        "operator": rule.attrib.get("operator"),
                        "priority": int(rule.attrib.get("priority", 0)),
                        "stopIfTrue": rule.attrib.get("stopIfTrue") == "1",
                        "formulas": formulas,
                    }
                )
            results.append({"sqref": cf.attrib["sqref"], "rules": rules})
        return results

    def x14_data_bars(self, sheet: str) -> list[dict[str, object]]:
        root = self._sheet_root(sheet)
        bars: list[dict[str, object]] = []
        for cf in root.findall(f".//{{{NS_X14}}}conditionalFormatting"):
            sqref_el = cf.find(f"{{{NS_XM}}}sqref")
            db = cf.find(f".//{{{NS_X14}}}dataBar")
            if db is not None:
                neg = db.find(f"{{{NS_X14}}}negativeFillColor")
                bars.append(
                    {
                        "sqref": None if sqref_el is None else sqref_el.text,
                        "gradient": db.attrib.get("gradient"),
                        "axisPosition": db.attrib.get("axisPosition"),
                        "negativeFillColor": None if neg is None else neg.attrib.get("rgb"),
                    }
                )
        return bars

    def hyperlinks(self, sheet: str) -> list[tuple[str, str | None, str | None]]:
        root = self._sheet_root(sheet)
        return [
            (h.attrib["ref"], h.attrib.get("location"), h.attrib.get("display"))
            for h in root.findall(f".//{{{NS_MAIN}}}hyperlinks/{{{NS_MAIN}}}hyperlink")
        ]

    def media(self) -> dict[str, bytes]:
        return {k: v for k, v in self.files.items() if k.startswith("xl/media/")}

    def drawings(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for name, content in sorted(self.files.items()):
            if not name.startswith("xl/drawings/drawing") or not name.endswith(".xml"):
                continue
            root = ET.fromstring(content)
            for anchor in root.findall(f"{{{NS_XDR}}}twoCellAnchor"):
                frm = anchor.find(f"{{{NS_XDR}}}from")
                to = anchor.find(f"{{{NS_XDR}}}to")
                cnv = anchor.find(f".//{{{NS_XDR}}}cNvPr")
                assert frm is not None and to is not None
                out.append(
                    {
                        "from_row": int(frm.findtext(f"{{{NS_XDR}}}row") or 0),
                        "from_col": int(frm.findtext(f"{{{NS_XDR}}}col") or 0),
                        "to_row": int(to.findtext(f"{{{NS_XDR}}}row") or 0),
                        "to_col": int(to.findtext(f"{{{NS_XDR}}}col") or 0),
                        "descr": None if cnv is None else cnv.attrib.get("descr"),
                    }
                )
        return out

    def gridlines_visible(self, sheet: str) -> bool:
        view = self._sheet_root(sheet).find(f".//{{{NS_MAIN}}}sheetView")
        assert view is not None
        return view.attrib.get("showGridLines", "1") != "0"


@pytest.fixture
def xlsxwriter_mod():
    return pytest.importorskip("xlsxwriter")


@pytest.fixture
def plt_mod():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    plt = pytest.importorskip("matplotlib.pyplot")
    before = list(plt.get_fignums())
    yield plt
    plt.close("all")
    assert plt.get_fignums() == before or before == []


# ---------------------------------------------------------------------------
# Zero-import and optional-dependency tests (run even without xlsxwriter)
# ---------------------------------------------------------------------------


def test_public_all_matches_design():
    expected = [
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
    assert excel.__all__ == expected


def test_import_kivi_excel_loads_neither_xlsxwriter_nor_matplotlib():
    code = (
        "import sys, kivi.excel; "
        "assert 'xlsxwriter' not in sys.modules; "
        "assert 'matplotlib' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_missing_xlsxwriter_raises_clear_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "xlsxwriter", None)
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ImportError, match=r'pip install "kivi\[excel\]"'):
        ExcelReport(io.BytesIO())
    with pytest.raises(ImportError, match=r'pip install "kivi\[excel\]"'):
        write_table(df, io.BytesIO())
    with pytest.raises(ImportError, match=r'pip install "kivi\[excel\]"'):
        write_workbook({"S": df}, io.BytesIO())
    with pytest.raises(ImportError, match=r'pip install "kivi\[excel\]"'):
        scorecard_report(io.BytesIO(), profile=df)
    with pytest.raises(ImportError, match=r'pip install "kivi\[excel\]"'):
        monitoring_report(io.BytesIO(), monitoring=df)


def test_missing_matplotlib_raises_clear_import_error(monkeypatch, xlsxwriter_mod):
    for mod in ("matplotlib", "matplotlib.pyplot", "matplotlib.axes", "matplotlib.figure"):
        monkeypatch.setitem(sys.modules, mod, None)
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ImportError, match=r'pip install "kivi\[excel,plot\]"'):
        scorecard_report(io.BytesIO(), profile=df, charts=True)
    with pytest.raises(ImportError, match=r'pip install "kivi\[excel,plot\]"'):
        monitoring_report(io.BytesIO(), monitoring=df, charts=True)
    with ExcelReport(io.BytesIO()) as report:
        ws = report.sheet("S")
        with pytest.raises(ImportError, match=r'pip install "kivi\[excel,plot\]"'):
            ws.add_figure(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Pure-logic tests: _rules.py (run without xlsxwriter)
# ---------------------------------------------------------------------------


def test_cell_range_validation_and_properties():
    cr = CellRange("WOE", 2, 1, 8, 5, header_rows=2, total_rows=1)
    assert cr.data_first_row == 4
    assert cr.data_last_row == 7
    with pytest.raises(dataclasses.FrozenInstanceError):
        cr.sheet = "other"  # type: ignore[misc]
    with pytest.raises(ValueError, match="sheet must be a non-empty string"):
        CellRange("", 0, 0, 1, 1)
    with pytest.raises(ValueError, match="first_row must be a non-negative integer"):
        CellRange("S", -1, 0, 1, 1)
    with pytest.raises(ValueError, match="first_col must be a non-negative integer"):
        CellRange("S", 0, True, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="last_row .* must be at least first_row"):
        CellRange("S", 3, 0, 2, 1)
    with pytest.raises(ValueError, match="last_col .* must be at least first_col"):
        CellRange("S", 0, 3, 2, 2)
    with pytest.raises(ValueError, match="exceeds block height"):
        CellRange("S", 0, 0, 1, 1, header_rows=2, total_rows=1)


def test_data_bar_validation():
    bar = DataBar(
        color="#2f5bd3",
        negative_color="#d97706",
        solid=False,
        axis="midpoint",
        min_value=-2.0,
        max_value=2.0,
    )
    assert bar.min_value == -2.0 and bar.max_value == 2.0
    with pytest.raises(ValueError, match="color must be a '#RRGGBB'"):
        DataBar(color="blue")
    with pytest.raises(ValueError, match="negative_color must be a '#RRGGBB'"):
        DataBar(negative_color="#123")
    with pytest.raises(ValueError, match="solid must be a bool"):
        DataBar(solid=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="axis must be one of"):
        DataBar(axis="left")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_value must be a finite number"):
        DataBar(min_value=math.nan)
    with pytest.raises(ValueError, match="max_value must be a finite number"):
        DataBar(max_value=True)
    with pytest.raises(ValueError, match="min_value .* must be less than max_value"):
        DataBar(min_value=1.0, max_value=1.0)


def test_color_scale_validation():
    cs = ColorScale("#ffffff", "#fde68a", "#dc2626", min_value=0, mid_value=0.5, max_value=1)
    assert (cs.min_value, cs.mid_value, cs.max_value) == (0.0, 0.5, 1.0)
    with pytest.raises(ValueError, match="low_color must be a '#RRGGBB'"):
        ColorScale(low_color="white")
    with pytest.raises(ValueError, match="mid_color must be a '#RRGGBB'"):
        ColorScale(mid_color="bad")
    with pytest.raises(ValueError, match="high_color must be a '#RRGGBB'"):
        ColorScale(high_color="#zzzzzz")
    with pytest.raises(ValueError, match="mid_value requires mid_color"):
        ColorScale(mid_value=0.5)
    with pytest.raises(ValueError, match="min_value .* must be less than mid_value"):
        ColorScale("#ffffff", "#aaaaaa", "#000000", min_value=0.5, mid_value=0.5)
    with pytest.raises(ValueError, match="mid_value .* must be less than max_value"):
        ColorScale("#ffffff", "#aaaaaa", "#000000", mid_value=1.0, max_value=0.5)
    with pytest.raises(ValueError, match="min_value .* must be less than max_value"):
        ColorScale(min_value=2.0, max_value=1.0)


def test_threshold_rule_validation():
    t_num = ThresholdRule(
        ">=", 0.25, bg_color="#fee2e2", font_color="#991b1b", bold=True, stop_if_true=True
    )
    t_bet = ThresholdRule("between", (0.10, 0.25), bg_color="#fef3c7")
    t_str = ThresholdRule("==", "irregular", font_color="#92400e")
    t_bool = ThresholdRule("!=", False, bold=True)
    assert t_num.stop_if_true and t_bet.value == (0.10, 0.25) and t_str.value == "irregular"
    assert t_bool.value is False
    with pytest.raises(ValueError, match="operator must be one of"):
        ThresholdRule("~=", 1.0, bold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pair for operator 'between'"):
        ThresholdRule("between", 0.5, bold=True)
    with pytest.raises(ValueError, match="low <= high"):
        ThresholdRule("between", (0.5, 0.1), bold=True)
    with pytest.raises(ValueError, match="value must be a finite number"):
        ThresholdRule(">", math.inf, bold=True)
    with pytest.raises(ValueError, match="value must be a finite number"):
        ThresholdRule("==", math.nan, bold=True)
    with pytest.raises(ValueError, match="bg_color must be a '#RRGGBB'"):
        ThresholdRule(">", 0.0, bg_color="red")
    with pytest.raises(ValueError, match="font_color must be a '#RRGGBB'"):
        ThresholdRule(">", 0.0, font_color="red")
    with pytest.raises(ValueError, match="bold must be a bool"):
        ThresholdRule(">", 0.0, bold="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stop_if_true must be a bool"):
        ThresholdRule(">", 0.0, bold=True, stop_if_true=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must set at least one"):
        ThresholdRule(">", 0.0)


def test_column_rule_and_theme_validation():
    cr = ColumnRule(
        num_format="0.00%",
        align="right",
        width=12,
        data_bar=False,
        color_scale=False,
        thresholds=(),
    )
    assert cr.width == 12.0
    with pytest.raises(ValueError, match="num_format must be a non-empty string"):
        ColumnRule(num_format="")
    with pytest.raises(ValueError, match="align must be one of"):
        ColumnRule(align="justify")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="width must be positive"):
        ColumnRule(width=0)
    with pytest.raises(ValueError, match="data_bar must be a DataBar, bool or None"):
        ColumnRule(data_bar="bar")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="color_scale must be a ColorScale, False or None"):
        ColumnRule(color_scale=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="thresholds must be a tuple of ThresholdRule"):
        ColumnRule(thresholds=[ThresholdRule(">", 0, bold=True)])  # type: ignore[arg-type]

    theme = Theme(font_name="Arial", font_size=11, min_col_width=6, max_col_width=30, zebra=False)
    assert theme.font_size == 11
    with pytest.raises(ValueError, match="font_name must be a non-empty string"):
        Theme(font_name="")
    with pytest.raises(ValueError, match="font_size must be a positive integer"):
        Theme(font_size=0)
    with pytest.raises(ValueError, match="primary_color must be a '#RRGGBB'"):
        Theme(primary_color="navy")
    with pytest.raises(ValueError, match="zebra must be a bool"):
        Theme(zebra=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_col_width .* must not exceed max_col_width"):
        Theme(min_col_width=20, max_col_width=10)


def test_semantic_detection_and_disambiguation():
    assert _rules.check_semantic("auto") == "auto"
    assert _rules.check_semantic(None) is None
    assert _rules.check_semantic("comparison") == "comparison"
    with pytest.raises(ValueError, match="semantic must be 'auto', None or one of"):
        _rules.check_semantic("unknown")

    # PSI thresholds put >= 0.25 with stop_if_true FIRST before between (0.10, 0.25)
    t_alert, t_warn = _rules.psi_thresholds(_rules.DEFAULT_THEME)
    assert t_alert.operator == ">=" and t_alert.value == 0.25 and t_alert.stop_if_true is True
    assert (
        t_warn.operator == "between"
        and t_warn.value == (0.10, 0.25)
        and t_warn.stop_if_true is False
    )

    # stability_table and information_table share period x variable -> neutral in auto
    groups = pd.DataFrame({"x": list("aabbabbb"), "y": list("ccddcdcd")})
    period = pd.Series(["2025-01"] * 4 + ["2025-02"] * 4)
    target = pd.Series([0, 1, 0, 1, 0, 0, 1, 1])
    stab = stability_table(groups, period, reference_period="2025-01")
    info = information_table(groups, target, period)
    assert _rules.detect_semantic(stab) == "_period_matrix"
    assert _rules.detect_semantic(info) == "_period_matrix"

    # comparison_table detected cleanly
    comp = comparison_table(["a", "a", "b", "b"], ["a", "b", "b", "b"], [1, 0, 0, 1], [1, 1, 0, 0])
    assert _rules.detect_semantic(comp) == "comparison"

    # transition_matrix is detected as transition, NOT correlation even if square [0, 1]
    tm = transition_matrix(["A", "A", "B", "B"], ["A", "B", "A", "B"], normalize=True)
    assert _rules.detect_semantic(tm) == "transition"
    assert _rules._is_proportion_transition(tm) is True
    tm_counts = transition_matrix(["A", "A", "B", "B"], ["A", "B", "A", "B"], normalize=False)
    assert _rules._is_proportion_transition(tm_counts) is False

    # correlation edge cases: non-square, non-numeric, out-of-range, all-NaN
    corr = pd.DataFrame({"a": [1.0, 0.5], "b": [0.5, 1.0]}, index=["a", "b"])
    assert _rules.detect_semantic(corr) == "correlation"
    assert (
        _rules.detect_semantic(pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 1.0]}, index=["a", "b"]))
        is None
    )
    assert _rules.detect_semantic(pd.DataFrame({"a": ["x"]}, index=["a"])) is None
    assert _rules.detect_semantic(pd.DataFrame({"a": [np.nan]}, index=["a"])) is None
    assert _rules.detect_semantic(pd.DataFrame({"a": [1.0]}, index=["b"])) is None

    # Helper edge cases
    assert _rules._all_integers(pd.Series(["a", "b"])) is False
    assert _rules._all_integers(pd.Series([1.0, 2.0, np.nan])) is True
    assert _rules._all_integers(pd.Series([1.5, 2.0])) is False
    assert _rules._has_small_probability(pd.DataFrame({"label": ["a"]})) is False
    assert _rules._has_time_of_day(pd.Series([pd.NaT], dtype="datetime64[ns]")) is False
    assert _rules._has_time_of_day(pd.Series(["a"])) is False
    assert _rules._sum_series(pd.Series([np.nan, np.nan])) is None


# ---------------------------------------------------------------------------
# Pure-logic tests: _layout.py (run without xlsxwriter)
# ---------------------------------------------------------------------------


def test_layout_sheet_names_urls_and_widths():
    assert _layout.validate_sheet_name("Report_1") == "Report_1"
    with pytest.raises(ValueError, match="non-empty string"):
        _layout.validate_sheet_name("")
    with pytest.raises(ValueError, match="at most 31 characters"):
        _layout.validate_sheet_name("a" * 32)
    for bad_ch in r"\/?*[]:":
        with pytest.raises(ValueError, match="must not contain"):
            _layout.validate_sheet_name(f"bad{bad_ch}name")
    with pytest.raises(ValueError, match="apostrophe"):
        _layout.validate_sheet_name("'Sheet")
    with pytest.raises(ValueError, match="apostrophe"):
        _layout.validate_sheet_name("Sheet'")
    with pytest.raises(ValueError, match="duplicates existing sheet"):
        _layout.validate_sheet_name("woe", ["WOE"])

    assert _layout.internal_sheet_url("O'Brien Data", "b2") == "internal:'O''Brien Data'!B2"
    with pytest.raises(ValueError, match="A1-style reference"):
        _layout.internal_sheet_url("Sheet1", "not_a_cell")

    # CJK width > ASCII width for equal character count
    ascii_w = _layout.display_width("abcdef")
    cjk_w = _layout.display_width("信用评分模型")
    assert cjk_w == pytest.approx(ascii_w * 2.0)
    assert _layout.display_width("") == 0.0
    assert _layout.display_width("short\nlonger line") == _layout.display_width("longer line")

    # Width sampling for > 2000 rows
    previews = ["a"] * 1500 + ["x" * 20] + ["a"] * 1500
    w_sampled = _layout.estimate_column_width(["h"], previews, min_width=8.0, max_width=42.0)
    assert w_sampled == 8.0
    previews_tail = ["a"] * 2100 + ["x" * 20]
    w_tail = _layout.estimate_column_width(
        ["h"], previews_tail, min_width=8.0, max_width=42.0, has_filter=True, has_data_bar=True
    )
    assert w_tail > 22.0


def test_layout_cell_normalization_previews_and_images():
    assert _layout.normalize_cell(np.nan, is_index=False) == ("blank", None)
    assert _layout.normalize_cell(np.nan, is_index=True) == ("string", "NaN")
    assert _layout.normalize_cell(pd.NA, is_index=False) == ("blank", None)
    assert _layout.normalize_cell(True) == ("bool", True)
    assert _layout.normalize_cell(np.bool_(False)) == ("bool", False)
    assert _layout.normalize_cell(pd.Interval(0, 10)) == ("string", "(0, 10]")
    assert _layout.normalize_cell(pd.Period("2025-01", freq="M")) == ("string", "2025-01")
    naive_ts = pd.Timestamp("2025-01-02 03:04:05")
    assert _layout.normalize_cell(naive_ts) == ("datetime", datetime.datetime(2025, 1, 2, 3, 4, 5))
    aware_ts = pd.Timestamp("2025-01-02 03:04:05", tz="UTC")
    assert _layout.normalize_cell(aware_ts) == ("string", aware_ts.isoformat())
    assert _layout.normalize_cell(np.datetime64("2025-01-02")) == (
        "datetime",
        datetime.datetime(2025, 1, 2, 0, 0),
    )
    aware_dt = datetime.datetime(2025, 1, 2, tzinfo=datetime.UTC)
    assert _layout.normalize_cell(aware_dt) == ("string", aware_dt.isoformat())
    naive_dt = datetime.datetime(2025, 1, 2)
    assert _layout.normalize_cell(naive_dt) == ("datetime", naive_dt)
    assert _layout.normalize_cell(datetime.date(2025, 1, 2)) == ("date", datetime.date(2025, 1, 2))
    assert _layout.normalize_cell(math.inf) == ("string", "inf")
    assert _layout.normalize_cell(-math.inf) == ("string", "-inf")
    assert _layout.normalize_cell(np.int64(7)) == ("number", 7)
    assert _layout.normalize_cell(1.25) == ("number", 1.25)
    assert _layout.normalize_cell("=SUM(A1:A2)") == ("string", "=SUM(A1:A2)")

    # Preview formatting coverage
    assert _layout.format_preview("blank", None, None) == ""
    assert _layout.format_preview("bool", True, None) == "TRUE"
    assert _layout.format_preview("bool", False, None) == "FALSE"
    assert _layout.format_preview("string", "abc", None) == "abc"
    assert _layout.format_preview("date", datetime.date(2025, 1, 2), None) == "2025-01-02"
    assert (
        _layout.format_preview("datetime", naive_dt, "yyyy-mm-dd hh:mm:ss") == "2025-01-02 00:00:00"
    )
    assert _layout.format_preview("datetime", naive_dt, "yyyy-mm-dd") == "2025-01-02"
    assert _layout.format_preview("number", 0.1234, "0.00%") == "12.34%"
    assert _layout.format_preview("number", 12.34, "#,##0.0%") == "1,234.0%"
    assert _layout.format_preview("number", 1234.5, "#,##0.00") == "1,234.50"
    assert _layout.format_preview("number", 1.5, "0.0000") == "1.5000"
    assert _layout.format_preview("number", 42, None) == "42"
    assert _layout.format_preview("number", 42, "General") == "42"
    assert _layout.format_preview("other", 99, None) == "99"

    # Table conversion & MultiIndex headers
    assert _layout.as_frame(pd.Series([1, 2])).columns.tolist() == ["value"]
    assert _layout.as_frame(pd.Series([1, 2], name="s")).columns.tolist() == ["s"]
    with pytest.raises(ValueError, match="must be a pandas DataFrame or Series"):
        _layout.as_frame([1, 2])
    mi = pd.MultiIndex.from_tuples([("A", 1), ("A", 2)], names=["grp", None])
    assert _layout.index_columns(mi) == (["grp", ""], [["A", "A"], [1, 2]])
    assert _layout.column_header_rows(mi) == [["A", "A"], ["1", "2"]]
    assert _layout.column_key(("top", "iv")) == "iv"

    # Image dimensions: PNG (no pHYs), PNG (150 DPI), PNG (unit=0 pHYs), JPEG, fallback
    w, h, dx, dy = _layout.image_dimensions(_tiny_png(width=40, height=20))
    assert (w, h, dx, dy) == (40, 20, 96.0, 96.0)
    w, h, dx, dy = _layout.image_dimensions(_tiny_png(width=300, height=150, dpi=150))
    assert (w, h) == (300, 150) and dx == pytest.approx(150.0, rel=0.01)
    # PNG with non-meter pHYs unit -> 96 DPI
    crc_phys = zlib.crc32(b"pHYs" + struct.pack(">IIB", 100, 100, 0)) & 0xFFFFFFFF
    phys_chunk = (
        struct.pack(">I", 9)
        + b"pHYs"
        + struct.pack(">IIB", 100, 100, 0)
        + struct.pack(">I", crc_phys)
    )
    png_u0 = _tiny_png()[:33] + phys_chunk + _tiny_png()[33:]
    assert _layout.image_dimensions(png_u0)[2:] == (96.0, 96.0)
    # JPEG SOF0 & malformed JPEG
    assert _layout.image_dimensions(_tiny_jpeg(32, 16)) == (32, 16, 96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\x00\x00") == (600, 400, 96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\xff\xff") == (600, 400, 96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\xff\xd0\xff\xd9") == (600, 400, 96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\xff\xe0\x00\x01") == (600, 400, 96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\xff\xe0") == (600, 400, 96.0, 96.0)
    assert _layout.image_dimensions(b"GIF89a") == (600, 400, 96.0, 96.0)
    assert _layout.image_span(1050, 600, dpi_x=150.0, dpi_y=150.0) == (20, 11)


# ---------------------------------------------------------------------------
# OOXML & Writer tests (require xlsxwriter)
# ---------------------------------------------------------------------------


def test_write_table_woe_ooxml_formats_databar_and_totals(xlsxwriter_mod):
    groups = pd.Series(
        [
            pd.Interval(-math.inf, 30.0),
            pd.Interval(-math.inf, 30.0),
            pd.Interval(30.0, math.inf),
            None,
        ],
        dtype=object,
    )
    target = pd.Series([1, 0, 0, 1])
    tbl = woe_table(groups, target)
    original = tbl.copy()

    buf = io.BytesIO()
    write_table(tbl, buf, sheet_name="WOE_Age", title="Age Binning", totals=True)
    pd.testing.assert_frame_equal(tbl, original)

    book = _XlsxInspector(buf.getvalue())
    assert book.sheets == ["WOE_Age"]
    cells = book.cells("WOE_Age")
    assert cells["A1"]["value"] == "Age Binning"
    assert cells["A2"]["value"] == "bin"
    assert cells["A3"]["value"] == "(-inf, 30.0]"
    assert cells["A5"]["value"] == "NaN"  # missing index label shown as NaN
    assert cells["A6"]["value"] == "Total"
    # Formats: counts #,##0, shares/event_rate 0.00%, woe/iv 0.0000
    assert cells["B3"]["style"]["num_format"] == "#,##0"
    assert cells["G3"]["style"]["num_format"] == "0.00%"
    assert cells["H3"]["style"]["num_format"] == "0.00%"
    assert cells["I3"]["style"]["num_format"] == "0.0000"
    assert cells["J3"]["style"]["num_format"] == "0.0000"
    # Totals row sums counts, total_share, iv, computes event_rate, leaves woe blank
    assert cells["D6"]["value"] == pytest.approx(4.0)
    assert cells["G6"]["value"] == pytest.approx(1.0)
    assert cells["H6"]["value"] == pytest.approx(0.5)
    assert cells["I6"]["value"] is None
    assert cells["J6"]["value"] == pytest.approx(float(tbl["iv"].sum()))
    # Autofilter & conditional formats exclude totals row (row 6)!
    assert book.autofilter("WOE_Age") == "A2:J5"
    assert book.freeze_pane("WOE_Age") == (2, 1)
    cf_sqrefs = {item["sqref"] for item in book.conditional_formats("WOE_Age")}
    assert cf_sqrefs == {"G3:G5", "H3:H5", "I3:I5", "J3:J5"}
    # WOE x14 diverging solid data bar with midpoint axis and amber negative fill
    bars = {b["sqref"]: b for b in book.x14_data_bars("WOE_Age")}
    assert bars["I3:I5"]["gradient"] == "0"
    assert bars["I3:I5"]["axisPosition"] == "middle"
    assert bars["I3:I5"]["negativeFillColor"] == "FFD97706"


def test_psi_threshold_order_and_total_alert_and_override(xlsxwriter_mod):
    ref = pd.Series(["a"] * 10 + ["b"] * 10 + ["c"] * 10)
    cur = pd.Series(["a"] * 2 + ["b"] * 10 + ["c"] * 18)
    tbl = psi_table(ref, cur)
    buf = io.BytesIO()
    write_table(tbl, buf, sheet_name="PSI", totals=True)
    book = _XlsxInspector(buf.getvalue())

    # >= 0.25 with stopIfTrue MUST precede between (0.10, 0.25)
    cfs = book.conditional_formats("PSI")
    psi_cf = [c for c in cfs if c["sqref"] == "F2:F4"]
    assert len(psi_cf) == 1
    rules = psi_cf[0]["rules"]
    assert rules[0]["operator"] == "greaterThanOrEqual"
    assert rules[0]["formulas"] == ["0.25"]
    assert rules[0]["stopIfTrue"] is True
    assert rules[1]["operator"] == "between"
    assert rules[1]["formulas"] == ["0.1", "0.25"]
    # Total PSI > 0.25 gets alert fill (#FEE2E2)
    cells = book.cells("PSI")
    assert cells["F5"]["style"]["fill"] == "FFFEE2E2"

    # Moderate PSI (0.10 <= total < 0.25) gets warning fill (#FEF3C7)
    tbl_warn = psi_table(["a", "a", "b", "b", "c", "c"], ["a", "b", "b", "c", "c", "c"])
    buf_w = io.BytesIO()
    write_table(tbl_warn, buf_w, sheet_name="PSI", totals=True)
    assert _XlsxInspector(buf_w.getvalue()).cells("PSI")["F5"]["style"]["fill"] == "FFFEF3C7"

    # Override format & clear thresholds explicitly with thresholds=()
    buf_ov = io.BytesIO()
    write_table(
        tbl,
        buf_ov,
        sheet_name="PSI",
        column_rules={"psi": ColumnRule(num_format="0.000", thresholds=())},
    )
    book_ov = _XlsxInspector(buf_ov.getvalue())
    assert book_ov.cells("PSI")["F2"]["style"]["num_format"] == "0.000"
    assert book_ov.conditional_formats("PSI") == []


def test_comparison_table_and_ks_decimal_format(xlsxwriter_mod):
    ref = pd.Series(["a", "a", "a", "b", "b", "b"])
    cur = pd.Series(["a", "a", "b", "b", "b", "b"])
    comp = comparison_table(ref, cur, [1, 1, 0, 1, 0, 0], [1, 0, 1, 0, 0, 0])
    gains = gains_table([0.1, 0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 1, 0, 1, 1], bins=3)
    buf = io.BytesIO()
    write_workbook({"Comparison": comp, "Gains": gains}, buf, include_toc=True)
    book = _XlsxInspector(buf.getvalue())
    assert book.sheets == ["Contents", "Comparison", "Gains"]
    assert book.hyperlinks("Contents") == [
        ("A3", "'Comparison'!A1", "Comparison"),
        ("A4", "'Gains'!A1", "Gains"),
    ]
    # Check comparison formats
    cc = book.cells("Comparison")
    assert cc["B2"]["style"]["num_format"] == "#,##0"  # reference_count
    assert cc["D2"]["style"]["num_format"] == "0.00%"  # reference_share
    assert cc["F2"]["style"]["num_format"] == "0.00%"  # share_diff
    assert cc["G2"]["style"]["num_format"] == "0.0000"  # psi
    assert cc["J2"]["style"]["num_format"] == "0.00%"  # reference_event_rate
    assert cc["M2"]["style"]["num_format"] == "0.0000"  # reference_woe
    assert cc["R2"]["style"]["num_format"] == "0.00"  # reference_lift
    # Approved Decision #3: ks formatted as decimal 0.0000 (not %)
    gc = book.cells("Gains")
    assert gc["J2"]["style"]["num_format"] == "0.0000"  # ks
    assert gc["E2"]["style"]["num_format"] == "0.00%"  # event_rate
    # Totals on comparison_table
    buf_tot = io.BytesIO()
    write_table(comp, buf_tot, sheet_name="Comp", totals=True)
    tc = _XlsxInspector(buf_tot.getvalue()).cells("Comp")
    assert tc["A4"]["value"] == "Total"
    assert tc["B4"]["value"] == pytest.approx(6.0)
    assert tc["J4"]["value"] == pytest.approx(0.5)
    assert tc["K4"]["value"] == pytest.approx(2 / 6)
    assert tc["L4"]["value"] == pytest.approx(2 / 6 - 0.5)


def test_special_values_safety_multiindex_and_cjk_widths(xlsxwriter_mod):
    idx = pd.MultiIndex.from_tuples(
        [("G1", pd.Period("2025-01", "M")), ("G1", pd.Period("2025-02", "M"))],
        names=["group", "month"],
    )
    df = pd.DataFrame(
        {
            ("m", "raw"): ["=1+1", "-00123"],
            ("m", "dt"): [pd.Timestamp("2025-01-01 12:30:00"), pd.NaT],
            ("m", "tz"): [
                pd.Timestamp("2025-01-01", tz="UTC"),
                pd.Timestamp("2025-01-02", tz="UTC"),
            ],
            ("m", "flag"): [True, False],
        },
        index=idx,
    )
    df[("m", "inf_col")] = [math.inf, -math.inf]
    df[("m", "nan_col")] = [1.5, np.nan]

    buf = io.BytesIO()
    write_table(df, buf, sheet_name="Edge")
    book = _XlsxInspector(buf.getvalue())
    cells = book.cells("Edge")
    # MultiIndex outer label repeated unmerged on rows 3 and 4
    assert cells["A3"]["value"] == "G1" and cells["A4"]["value"] == "G1"
    assert cells["B3"]["value"] == "2025-01"
    # Formula injection blocked: t="s", no formula element
    assert (
        cells["C3"]["type"] == "s"
        and cells["C3"]["value"] == "=1+1"
        and cells["C3"]["formula"] is None
    )
    assert cells["C4"]["type"] == "s" and cells["C4"]["value"] == "-00123"
    # tz-naive datetime uses datetime number format; tz-aware written as ISO string
    assert cells["D3"]["style"]["num_format"] == "yyyy-mm-dd hh:mm:ss"
    assert cells["D4"]["value"] is None  # NaT -> blank, never #NUM!
    assert cells["E3"]["type"] == "s" and "+00:00" in str(cells["E3"]["value"])
    assert cells["F3"]["type"] == "b" and cells["F3"]["value"] is True
    assert cells["G3"]["type"] == "s" and cells["G3"]["value"] == "inf"
    assert cells["G4"]["type"] == "s" and cells["G4"]["value"] == "-inf"
    assert cells["H4"]["value"] is None  # NaN -> blank

    # CJK vs ASCII column width check + max_col_width cap
    width_df = pd.DataFrame(
        {
            "ascii": ["abcdefghij"],
            "cjk": ["信用评分模型稳定性测"],
            "huge": ["很" * 50],
        }
    )
    buf_w = io.BytesIO()
    write_table(width_df, buf_w, sheet_name="Widths", include_index=False, autofilter=False)
    widths = _XlsxInspector(buf_w.getvalue()).col_widths("Widths")
    assert widths[2] > widths[1] * 1.5
    assert widths[3] == pytest.approx(Theme().max_col_width + 5 / 7, abs=0.05)


def test_all_table_semantics_and_matrix_rules(xlsxwriter_mod):
    data = load_bank().iloc[:250]
    cols = ["age", "balance", "housing", "poutcome"]
    prof = profile_table(data[cols], data["target"])
    bspec = fit_spec(data[cols], data["target"], bins=3, unseen={c: 0.0 for c in cols})
    X = bspec.woe_transform(data[cols])
    corr = X.corr()
    mod = logistic_regression(X, data["target"])
    vifs = vif(X)
    spath = selection_path(X, data["target"], order=cols)
    card = ScorecardSpec.from_model(
        bspec,
        mod.loc[cols, "coef"],
        float(mod.loc["intercept", "coef"]),
        pdo=20,
        base_score=600,
        base_odds=50,
        decimals=0,
        scale=master_scale([0.0005, 0.01, 0.05], labels=["A", "B", "C"]),
    )
    csi = csi_table(
        bspec.cut(data[cols])["age"], bspec.cut(data[cols])["age"], card.table.loc[["age"]]
    )

    panel = make_loan_panel(n_loans=60, n_months=8, rng=0)
    vint = vintage_table(
        panel["loan_id"], panel["cohort"], panel["month_on_book"], panel["status"] == "90+"
    )
    tm = transition_matrix(["A", "A", "B", "B"], ["A", "B", "A", "B"], normalize=True)
    tm_w = transition_matrix(
        ["A", "A", "B", "B"], ["A", "B", "A", "B"], normalize=False, weights=[1.5, 1.0, 2.0, 0.5]
    )
    tpd = transition_pd(
        pd.DataFrame(
            [[0.9, 0.1], [0.0, 1.0]],
            index=pd.Index(["A", "D"], name="state"),
            columns=pd.Index(["A", "D"], name="state"),
        ),
        horizons=[1, 2],
        default_state="D",
    )
    groups = pd.DataFrame({"x": list("aabbabbb"), "y": list("ccddcdcd")})
    period = pd.Series(["2025-01"] * 4 + ["2025-02"] * 4)
    stab = stability_table(groups, period, reference_period="2025-01")
    info = information_table(groups, pd.Series([0, 1, 0, 1, 0, 0, 1, 1]), period)
    cut = cutoff_table(
        [0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
        [0, 0, 0, 1, 0, 1],
        cutoffs=[0.2, 0.5, 0.9],
        loss=[0, 0, 0, 10, 0, 10],
        revenue=[2] * 6,
    )
    # Weighted WOE with fractional counts
    woe_w = woe_table(["a", "a", "b", "b"], [1, 0, 0, 1], weights=[1.5, 0.5, 1.0, 2.0])

    buf = io.BytesIO()
    write_workbook(
        {
            "Profile": prof,
            "BinSum": bspec.summary(),
            "Corr": corr,
            "Model": mod,
            "VIF": vifs,
            "Path": spath,
            "Card": card.table,
            "Scale": card.scale,
            "CSI": csi,
            "Vintage": vint,
            "Trans": tm,
            "TransW": tm_w,
            "TransPD": tpd,
            "StabAuto": stab,
            "StabExpl": stab,
            "InfoExpl": info,
            "Cutoff": cut,
            "WoeFrac": woe_w,
        },
        buf,
        semantics={"StabExpl": "stability", "InfoExpl": "information"},
        column_rules={
            "Model": {
                "coef": ColumnRule(width=14.0, data_bar=True, color_scale=False),
            },
            "Cutoff": {
                "approved_event_rate": ColumnRule(color_scale=False),
            },
        },
    )
    book = _XlsxInspector(buf.getvalue())
    # Stability auto is neutral (no CF), explicit stability has PSI CF, explicit info has ColorScale
    assert book.conditional_formats("StabAuto") == []
    assert len(book.conditional_formats("StabExpl")) == 2
    assert len(book.conditional_formats("InfoExpl")) == 1
    assert book.conditional_formats("InfoExpl")[0]["rules"][0]["type"] == "colorScale"
    # Master scale min < 0.001 upgrades to 0.000%
    assert book.cells("Scale")["C2"]["style"]["num_format"] == "0.000%"
    # Scorecard integer points #,##0, group divider border on variable switch
    card_cells = book.cells("Card")
    assert card_cells["D2"]["style"]["num_format"] == "#,##0"
    # Transition diagonal bold, fractional weighted counts #,##0.00
    assert book.cells("Trans")["B2"]["style"]["font"]["bold"] is True
    assert book.cells("Trans")["C2"]["style"]["font"]["bold"] is False
    assert book.cells("TransW")["B2"]["style"]["num_format"] == "#,##0.00"
    assert book.cells("WoeFrac")["B2"]["style"]["num_format"] == "#,##0.00"
    # CSI points has NO data bar
    csi_bars = [b["sqref"] for b in book.x14_data_bars("CSI")]
    assert csi_bars == []
    # Explicit width & data_bar=True override applied
    assert book.col_widths("Model")[2] == pytest.approx(14.0 + 5 / 7, abs=0.05)
    assert any(b["sqref"].startswith("B") for b in book.x14_data_bars("Model"))


def test_excel_report_builder_determinism_and_error_cleanup(xlsxwriter_mod, tmp_path):
    df = pd.DataFrame({"x": [1, 2], "y": [0.1, 0.2]}, index=pd.Index(["a", "b"], name="bin"))
    png = _tiny_png(width=40, height=20)
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(png)

    def build(target, *, created=datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)):
        with ExcelReport(target, created=created, theme=Theme(zebra=False)) as report:
            ws = report.sheet("Main", freeze_panes=(1, 0), gridlines=False)
            assert ws.name == "Main" and ws.next_row == 0
            ws.add_heading("Title", level=1, subtitle="Sub")
            ws.add_heading("Section", level=2)
            ws.add_heading("Sub", level=3)
            ws.add_note("Footnote")
            ws.add_kv_block(
                [("Date", datetime.date(2025, 1, 2)), ("OK", True), ("Score", 620)],
                title="Meta",
                columns=2,
                formats={"Score": "#,##0"},
            )
            ws.advance(1)
            ws.add_table(df, matrix_scale=True, totals={"bin": "Sum", "x": 3})
            ws.add_table(df, matrix_scale=False, include_index=False, totals=True)
            ws.add_table(
                df,
                matrix_scale=ColorScale("#ffffff", high_color="#2f5bd3", min_value=0, max_value=2),
                column_rules={
                    "x": ColumnRule(data_bar=DataBar(axis="none", min_value=0, max_value=5))
                },
            )
            ws.add_image(png, alt_text="from bytes")
            ws.add_image(img_path)
            ws.add_image(io.BytesIO(png))
            ws.add_link("Main", cell="A1", label="Top")

    b1, b2 = io.BytesIO(), io.BytesIO()
    build(b1)
    build(b2)
    assert b1.getvalue() == b2.getvalue()

    book = _XlsxInspector(b1.getvalue())
    assert book.gridlines_visible("Main") is False
    assert len(book.drawings()) == 3
    assert any(d["descr"] == "from bytes" for d in book.drawings())

    # created=None works too
    b3 = io.BytesIO()
    build(b3, created=None)
    assert b3.getvalue()[:2] == b"PK"

    # Writing to disk path succeeds cleanly
    out_file = tmp_path / "ok.xlsx"
    write_table(df, out_file)
    assert out_file.exists() and out_file.read_bytes()[:2] == b"PK"

    # Fail-fast / exception inside context leaves ZERO file on disk and 0 bytes in stream
    failed_file = tmp_path / "should_not_exist.xlsx"
    with pytest.raises(RuntimeError, match="boom"):
        with ExcelReport(failed_file) as report:
            report.sheet("S").add_table(df)
            raise RuntimeError("boom")
    assert not failed_file.exists()

    failed_buf = io.BytesIO()
    with pytest.raises(ValueError, match="sheet name"):
        with ExcelReport(failed_buf) as report:
            report.sheet("bad:name")
    assert failed_buf.getvalue() == b""

    # Double close is a no-op; using after close raises
    rep = ExcelReport(io.BytesIO())
    rep.sheet("S")
    rep.close()
    rep.close()
    with pytest.raises(ValueError, match="already closed"):
        rep.sheet("S2")


def test_add_grouped_tables_and_figures_no_leak(xlsxwriter_mod, plt_mod):
    plt = plt_mod
    groups = pd.Series(["a", "a", "b", "b", "c", "c"])
    target = pd.Series([1, 0, 0, 1, 0, 0])
    w1 = woe_table(groups, target)
    comp = comparison_table(["a", "a", "b", "b"], ["a", "b", "b", "b"], [1, 0, 0, 1], [1, 1, 0, 0])

    fig_plain, ax_plain = plt.subplots(figsize=(4, 2))
    ax_plain.plot([1, 2], [3, 4])
    woe_pair = woe_chart(w1)
    comp_pair = comparison_chart(comp)
    rc_before = dict(plt.rcParams)

    long_col = pd.concat({"age": w1, "bal": w1}, names=["var"]).reset_index(level=0)
    long_idx = pd.concat({"age": w1, "bal": w1}, names=["variable"]).droplevel("bin")

    buf = io.BytesIO()
    with ExcelReport(buf) as report:
        ws = report.sheet("Grouped")
        r_map = ws.add_grouped_tables(
            {"age": w1, "comp": comp},
            totals=True,
            charts={"age": woe_pair, "comp": comp_pair},
            chart_position="right",
            spacing=3,
        )
        assert list(r_map) == ["age", "comp"]
        ws2 = report.sheet("Below")
        ws2.add_grouped_tables(
            long_col, by="var", charts={"age": fig_plain, "bal": ax_plain}, chart_position="below"
        )
        ws3 = report.sheet("ByIndex")
        ws3.add_grouped_tables(long_idx, by="variable")

    # Caller's figures are NOT closed and rcParams are untouched
    assert plt.fignum_exists(fig_plain.number)
    assert plt.fignum_exists(woe_pair[0].figure.number)
    assert plt.fignum_exists(comp_pair[0].figure.number)
    assert dict(plt.rcParams) == rc_before

    book = _XlsxInspector(buf.getvalue())
    media = book.media()
    assert len(book.drawings()) == 4
    assert len(media) >= 3
    for payload in media.values():
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")


def test_writer_and_report_validation_errors(xlsxwriter_mod, tmp_path):
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="target must be a file path"):
        ExcelReport(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target path must not be empty"):
        ExcelReport("")
    with pytest.raises(ValueError, match="not a directory"):
        ExcelReport(tmp_path)
    with pytest.raises(ValueError, match="theme must be a Theme or None"):
        ExcelReport(io.BytesIO(), theme="dark")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="created must be a datetime.datetime or None"):
        ExcelReport(io.BytesIO(), created="2025-01-01")  # type: ignore[arg-type]

    with ExcelReport(io.BytesIO()) as rep:
        with pytest.raises(ValueError, match="freeze_panes must be a"):
            rep.sheet("S", freeze_panes=(1,))  # type: ignore[arg-type]
        ws = rep.sheet("S")
        with pytest.raises(ValueError, match="text must be a string"):
            ws.add_heading(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="level must be 1, 2 or 3"):
            ws.add_heading("H", level=4)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="subtitle must be a string"):
            ws.add_heading("H", subtitle=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="text must be a string"):
            ws.add_note(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="items must be a mapping or sequence"):
            ws.add_kv_block(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="items keys must be strings"):
            ws.add_kv_block({1: "a"})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="sequence entries must be"):
            ws.add_kv_block([(1, "a")])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="at least one entry"):
            ws.add_kv_block({})
        with pytest.raises(ValueError, match="title must be a string"):
            ws.add_kv_block({"a": 1}, title=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="formats must be a mapping"):
            ws.add_kv_block({"a": 1}, formats=["0.0"])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-empty format strings"):
            ws.add_kv_block({"a": 1}, formats={"a": ""})
        with pytest.raises(ValueError, match="title must be a string"):
            ws.add_table(df, title=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="column_rules must be a mapping"):
            ws.add_table(df, column_rules=[])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="column_rules keys must be strings"):
            ws.add_table(df, column_rules={1: ColumnRule()})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="must be a ColumnRule"):
            ws.add_table(df, column_rules={"a": "bad"})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="matrix_scale must be"):
            ws.add_table(df, matrix_scale="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="totals must be a bool or mapping"):
            ws.add_table(df, totals="sum")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="totals keys must be strings"):
            ws.add_table(df, totals={1: 2})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="at least one column or index"):
            ws.add_table(pd.DataFrame(), include_index=False)
        with pytest.raises(ValueError, match="by is only used"):
            ws.add_grouped_tables({"a": df}, by="a")
        with pytest.raises(ValueError, match="at least one table"):
            ws.add_grouped_tables({})
        with pytest.raises(ValueError, match="tables keys must be strings"):
            ws.add_grouped_tables({1: df})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="must be a DataFrame"):
            ws.add_grouped_tables({"a": [1, 2]})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="by must name a column or the index"):
            ws.add_grouped_tables(df)
        with pytest.raises(ValueError, match="must not be empty"):
            ws.add_grouped_tables(pd.DataFrame({"a": []}), by="a")
        with pytest.raises(ValueError, match="by must name a column or the index"):
            ws.add_grouped_tables(df, by="missing")
        with pytest.raises(ValueError, match="tables must be a mapping"):
            ws.add_grouped_tables([df])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="chart_position must be"):
            ws.add_grouped_tables({"a": df}, chart_position="left")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="charts must be a mapping"):
            ws.add_grouped_tables({"a": df}, charts=[])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alt_text must be a string"):
            ws.add_image(_tiny_png(), alt_text=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="image source must not be empty"):
            ws.add_image(b"")
        with pytest.raises(ValueError, match="image stream must yield bytes"):
            ws.add_image(io.StringIO("abc"))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="source must be a file path"):
            ws.add_image(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="label must be a string"):
            ws.add_link("S", label=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-empty mapping"):
        write_workbook({}, io.BytesIO())
    with pytest.raises(ValueError, match="semantics must be a mapping"):
        write_workbook({"S": df}, io.BytesIO(), semantics=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="semantics names unknown sheet"):
        write_workbook({"S": df}, io.BytesIO(), semantics={"Other": "woe"})
    with pytest.raises(ValueError, match="column_rules must be a mapping"):
        write_workbook({"S": df}, io.BytesIO(), column_rules=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="column_rules names unknown sheet"):
        write_workbook({"S": df}, io.BytesIO(), column_rules={"Other": {}})


def test_add_figure_errors(xlsxwriter_mod, plt_mod):
    plt = plt_mod
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    with ExcelReport(io.BytesIO()) as rep:
        ws = rep.sheet("S")
        with pytest.raises(ValueError, match="alt_text must be a string"):
            ws.add_figure(fig1, alt_text=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="same matplotlib Figure"):
            ws.add_figure((ax1, ax2))
        with pytest.raises(ValueError, match="figure must be a matplotlib Figure"):
            ws.add_figure("not a figure")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# End-to-end scorecard_report and monitoring_report tests
# ---------------------------------------------------------------------------


def test_scorecard_report_full_with_and_without_charts(xlsxwriter_mod, plt_mod):
    plt = plt_mod
    data = load_bank().iloc[:400]
    dev, oot = data.iloc[:250], data.iloc[250:]
    cols = ["age", "balance", "housing", "poutcome"]

    prof = profile_table(dev[cols], dev["target"])
    bspec = fit_spec(dev[cols], dev["target"], bins=3, unseen={c: 0.0 for c in cols})
    X_dev = bspec.woe_transform(dev[cols])
    mod = logistic_regression(X_dev, dev["target"])
    vifs = vif(X_dev)
    spath = selection_path(X_dev, dev["target"], order=cols)
    scale = master_scale([0.05, 0.15, 0.35], labels=["A", "B", "C"])
    card = ScorecardSpec.from_model(
        bspec,
        mod.loc[cols, "coef"],
        float(mod.loc["intercept", "coef"]),
        pdo=20,
        base_score=600,
        base_odds=50,
        scale=scale,
    )
    dev_pd = card.probability(dev[cols])
    oot_pd = card.probability(oot[cols])
    dev_cut = bspec.cut(dev[cols])
    oot_cut = bspec.cut(oot[cols])
    comp_with_target = comparison_table(
        dev_cut["age"], oot_cut["age"], dev["target"], oot["target"]
    )
    comp_no_target = comparison_table(dev_cut["housing"], oot_cut["housing"])
    cut_df = cutoff_table(
        oot_pd,
        oot["target"],
        cutoffs=5,
        loss=np.where(oot["target"] == 1, 5.0, 0.0),
        revenue=np.ones(len(oot)),
    )

    kwargs = dict(
        scorecard=card,
        profile=prof,
        correlation=X_dev.corr(),
        model=mod,
        vif=vifs,
        selection_path=spath,
        gains={
            "Dev": gains_table(dev_pd, dev["target"], bins=4),
            "OOT": gains_table(oot_pd, oot["target"], bins=4),
        },
        roc={"Dev": roc_table(dev_pd, dev["target"]), "OOT": roc_table(oot_pd, oot["target"])},
        calibration={
            "Dev": calibration_table(assign_grades(dev_pd, scale), dev["target"], dev_pd),
            "OOT": calibration_table(assign_grades(oot_pd, scale), oot["target"], oot_pd),
        },
        cutoff=cut_df,
        psi={"age": psi_table(dev_cut["age"], oot_cut["age"]), "age_cmp": comp_with_target},
        comparison={"age": comp_with_target, "housing": comp_no_target},
        metadata={"Model": "Bank Scorecard", "Dev": len(dev), "OOT": len(oot)},
        sheet_names={"overview": "报告概览", "scorecard": "评分卡明细"},
    )

    # charts=False default
    buf_no_charts = io.BytesIO()
    scorecard_report(buf_no_charts, **kwargs)
    b_no = _XlsxInspector(buf_no_charts.getvalue())
    assert b_no.sheets[0] == "报告概览"
    assert "评分卡明细" in b_no.sheets
    assert "Comparison" in b_no.sheets
    assert b_no.media() == {}

    # charts=True embeds figures and leaks zero open matplotlib figures
    fignums_before = list(plt.get_fignums())
    buf_charts = io.BytesIO()
    scorecard_report(buf_charts, charts=True, **kwargs)
    assert list(plt.get_fignums()) == fignums_before
    b_ch = _XlsxInspector(buf_charts.getvalue())
    assert len(b_ch.media()) >= 12

    # Single-DataFrame variants (not dicts) and errors
    buf_single = io.BytesIO()
    scorecard_report(
        buf_single,
        gains=gains_table(dev_pd, dev["target"], bins=3),
        roc=roc_table(dev_pd, dev["target"]),
        calibration=calibration_table(assign_grades(oot_pd, scale), oot["target"], oot_pd),
        psi=psi_table(dev_cut["age"], oot_cut["age"]),
        comparison=comp_with_target,
    )
    assert "Overview" in _XlsxInspector(buf_single.getvalue()).sheets


def test_monitoring_report_full_with_and_without_charts(xlsxwriter_mod, plt_mod):
    plt = plt_mod
    rng = np.random.default_rng(7)
    n = 120
    score = pd.Series(rng.uniform(0.05, 0.95, n))
    target = pd.Series((score + rng.normal(0, 0.25, n) > 0.5).astype(int))
    period = pd.Series(["2025-01"] * 40 + ["2025-02"] * 40 + ["2025-03"] * 40)
    groups = pd.DataFrame(
        {
            "g1": np.where(score < 0.5, "low", "high"),
            "g2": rng.choice(["x", "y", "z"], size=n),
        }
    )
    mon = monitoring_table(score, period, target, reference_period="2025-01", bins=4)
    stab = stability_table(groups, period, reference_period="2025-01")
    info = information_table(groups, target, period)
    psi_d = {
        "g1": psi_table(groups["g1"].iloc[:40], groups["g1"].iloc[80:]),
        "g1_cmp": comparison_table(
            groups["g1"].iloc[:40], groups["g1"].iloc[80:], target.iloc[:40], target.iloc[80:]
        ),
    }
    csi_d = {
        "g1": csi_table(groups["g1"].iloc[:40], groups["g1"].iloc[80:], {"low": 50.0, "high": 20.0})
    }
    panel = make_loan_panel(n_loans=60, n_months=8, rng=2)
    vint = vintage_table(
        panel["loan_id"], panel["cohort"], panel["month_on_book"], panel["status"] == "90+"
    )
    tm = transition_matrix(
        ["current", "current", "1-29", "1-29"], ["current", "1-29", "1-29", "30-59"]
    )
    rr = roll_rates(
        ["current", "current", "1-29", "1-29"],
        ["current", "1-29", "1-29", "30-59"],
        states=["current", "1-29", "30-59"],
    )
    dr = default_rate_table(
        panel["loan_id"],
        panel["month"],
        pd.Series(np.where(panel["amount"] > panel["amount"].median(), "A", "B")),
        panel["status"] == "90+",
        horizon=3,
    )
    bt = backtest_table(groups["g1"], target, score)
    st = stage_table([1, 1, 2, 3], [100.0, 200.0, 150.0, 50.0], [1.0, 2.0, 15.0, 25.0])

    kwargs = dict(
        monitoring=mon,
        stability=stab,
        information=info,
        psi_details=psi_d,
        csi_details=csi_d,
        vintage=vint,
        transition=tm,
        roll_rates=rr,
        default_rates=dr,
        backtest=bt,
        stage=st,
        metadata={"Portfolio": "Retail"},
    )
    buf_no = io.BytesIO()
    monitoring_report(buf_no, **kwargs)
    b_no = _XlsxInspector(buf_no.getvalue())
    assert b_no.sheets == [
        "Overview",
        "Monitoring",
        "Feature_PSI",
        "Feature_IV",
        "Vintage",
        "Migration",
        "Calibration_ECL",
    ]
    assert b_no.media() == {}
    # Stability sheet explicitly has PSI thresholds while Info sheet has ColorScale
    assert len(b_no.conditional_formats("Feature_PSI")) > 0
    assert any(
        r["type"] == "colorScale"
        for cf in b_no.conditional_formats("Feature_IV")
        for r in cf["rules"]
    )

    fignums_before = list(plt.get_fignums())
    buf_ch = io.BytesIO()
    monitoring_report(buf_ch, charts=True, **kwargs)
    assert list(plt.get_fignums()) == fignums_before
    assert len(_XlsxInspector(buf_ch.getvalue()).media()) >= 6


def test_report_template_validation_errors(xlsxwriter_mod):
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="at least one table or specification"):
        scorecard_report(io.BytesIO())
    with pytest.raises(ValueError, match="scorecard must be a ScorecardSpec"):
        scorecard_report(io.BytesIO(), scorecard="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="binning must be a BinningSpec"):
        scorecard_report(io.BytesIO(), binning="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="profile must be a pandas DataFrame"):
        scorecard_report(io.BytesIO(), profile=[1, 2])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vif must be a pandas Series"):
        scorecard_report(io.BytesIO(), vif=df)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gains mapping must not be empty"):
        scorecard_report(io.BytesIO(), gains={})
    with pytest.raises(ValueError, match="gains keys must be strings"):
        scorecard_report(io.BytesIO(), gains={1: df})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be a DataFrame"):
        scorecard_report(io.BytesIO(), gains={"Dev": [1]})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="gains must be a DataFrame"):
        scorecard_report(io.BytesIO(), gains=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metadata must be a mapping"):
        scorecard_report(io.BytesIO(), profile=df, metadata=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sheet_names must be a mapping"):
        scorecard_report(io.BytesIO(), profile=df, sheet_names=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown sheet_names key"):
        scorecard_report(io.BytesIO(), profile=df, sheet_names={"bogus": "X"})

    with pytest.raises(ValueError, match="at least one monitoring table"):
        monitoring_report(io.BytesIO())
    with pytest.raises(ValueError, match="psi_details must be a non-empty mapping"):
        monitoring_report(io.BytesIO(), psi_details={})
    with pytest.raises(ValueError, match="psi_details keys must be strings"):
        monitoring_report(io.BytesIO(), psi_details={1: df})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be a DataFrame"):
        monitoring_report(io.BytesIO(), psi_details={"a": [1]})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="metadata must be a mapping"):
        monitoring_report(io.BytesIO(), monitoring=df, metadata=[])  # type: ignore[arg-type]


def test_write_table_and_reports_without_charts_never_import_matplotlib(xlsxwriter_mod):
    code = (
        "import io, sys, pandas as pd; "
        "from kivi.excel import write_table, scorecard_report, monitoring_report; "
        "df = pd.DataFrame({'total': [10, 20]}, index=pd.Index(['a', 'b'], name='bin')); "
        "write_table(df, io.BytesIO()); "
        "scorecard_report(io.BytesIO(), profile=df); "
        "monitoring_report(io.BytesIO(), monitoring=df); "
        "assert 'matplotlib' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_openpyxl_roundtrip_smoke(xlsxwriter_mod):
    pytest.importorskip("openpyxl")
    tbl = woe_table(["a", "a", "b", "b"], [1, 0, 0, 1])
    buf = io.BytesIO()
    write_table(tbl, buf, sheet_name="WOE")
    buf.seek(0)
    read_back = pd.read_excel(buf, sheet_name="WOE", index_col=0, engine="openpyxl")
    assert list(read_back.columns) == list(tbl.columns)
    assert np.allclose(read_back["woe"].to_numpy(), tbl["woe"].to_numpy())


def test_branch_edge_cases_across_rules_layout_writer_and_reports(xlsxwriter_mod, plt_mod):
    plt = plt_mod
    # _layout edge cases
    assert _layout.display_width("longer line\nshort") == _layout.display_width("longer line")
    assert _layout.image_dimensions(_tiny_png()[:33])[2:] == (96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\x00\x00\x00\x00") == (600, 400, 96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\xff\xff\xff\xff") == (600, 400, 96.0, 96.0)
    assert _layout.image_dimensions(b"\xff\xd8\xff\xd0\xff\xd0\xff\xe0\x00") == (
        600,
        400,
        96.0,
        96.0,
    )
    assert _layout.image_dimensions(b"\xff\xd8\xff\xff\xe0\x00") == (600, 400, 96.0, 96.0)

    # _rules edge cases
    assert _rules._is_proportion_transition(pd.DataFrame()) is False
    comp_no_target = comparison_table(["a", "a", "b"], ["a", "b", "b"])
    assert "reference_event_rate" not in _rules.compute_auto_totals(comp_no_target, "comparison")
    comp_partial = pd.DataFrame(
        {
            "label": ["a", "b"],
            "reference_count": [2, 2],
            "current_count": [1, 3],
            "reference_event": [1, 0],
            "current_event": [0, 1],
            "reference_event_rate": [0.5, 0.0],
        },
        index=pd.Index(["a", "b"], name="bin"),
    )
    tot_partial = _rules.compute_auto_totals(comp_partial, "comparison")
    assert tot_partial["reference_event_rate"] == pytest.approx(0.25)
    comp_cur_only = comp_partial.rename(columns={"reference_event_rate": "current_event_rate"})
    assert _rules.compute_auto_totals(comp_cur_only, "comparison")[
        "current_event_rate"
    ] == pytest.approx(0.25)

    # _writer edge cases: semantic=None, data_bar=False, custom color_scale, date object col,
    # empty 0-row DataFrame, KV without title, already-closed error exit
    df_mixed = pd.DataFrame(
        {
            "woe": [0.5, -0.5],
            "event_rate": [0.2, 0.1],
            "day": [datetime.date(2025, 1, 1), datetime.date(2025, 1, 2)],
        },
        index=pd.Index(["a", "b"], name="bin"),
    )
    empty_df = pd.DataFrame({"total": pd.Series([], dtype="int64")}, index=pd.Index([], name="bin"))
    buf = io.BytesIO()
    with ExcelReport(buf) as rep:
        ws = rep.sheet("Edge")
        ws.add_kv_block({"Key": "Val"})
        ws.add_table(
            df_mixed,
            column_rules={
                "woe": ColumnRule(data_bar=False),
                "event_rate": ColumnRule(color_scale=ColorScale("#ffffff", high_color="#dc2626")),
            },
        )
        ws.add_table(df_mixed, semantic=None)
        ws.add_table(empty_df, autofilter=True, totals=True)
    book = _XlsxInspector(buf.getvalue())
    assert book.x14_data_bars("Edge") == []
    assert book.cells("Edge")["D4"]["style"]["num_format"] == "yyyy-mm-dd"

    with pytest.raises(RuntimeError, match="after close"):
        with ExcelReport(io.BytesIO()) as rep:
            rep.sheet("S")
            rep.close()
            raise RuntimeError("after close")

    # Unattached figure Axes raises ValueError
    fig, ax = plt.subplots()
    ax._parent_figure = None
    with ExcelReport(io.BytesIO()) as rep:
        ws = rep.sheet("S")
        with pytest.raises(ValueError, match="not attached"):
            ws.add_figure(ax)
    plt.close(fig)

    # Minimal single-section scorecard_report & monitoring_report calls (covers all False branches)
    data = load_bank().iloc[:120]
    bspec = fit_spec(data[["age", "housing"]], data["target"], bins=2)
    X = bspec.woe_transform(data[["age", "housing"]])
    mod = logistic_regression(X, data["target"])
    mod_plain = mod.copy()
    mod_plain.attrs.clear()
    card_min = ScorecardSpec.from_model(
        bspec,
        mod.loc[["age", "housing"], "coef"],
        float(mod.loc["intercept", "coef"]),
        pdo=20,
        base_score=600,
        base_odds=50,
    )
    cut_no_profit = cutoff_table(
        card_min.probability(data[["age", "housing"]]), data["target"], cutoffs=3
    )

    scorecard_report(io.BytesIO(), profile=profile_table(data[["age"]], data["target"]))
    scorecard_report(io.BytesIO(), vif=vif(X))
    scorecard_report(io.BytesIO(), model=mod_plain)
    scorecard_report(io.BytesIO(), scorecard=card_min)
    scorecard_report(
        io.BytesIO(),
        gains=gains_table(card_min.probability(data[["age", "housing"]]), data["target"], bins=3),
    )
    scorecard_report(
        io.BytesIO(), roc=roc_table(card_min.probability(data[["age", "housing"]]), data["target"])
    )
    scorecard_report(io.BytesIO(), cutoff=cut_no_profit, charts=True)
    scorecard_report(io.BytesIO(), comparison=comp_no_target, charts=True)

    mon_plain = pd.DataFrame(
        {"total": [10, 20]}, index=pd.Index(["2025-01", "2025-02"], name="period")
    )
    monitoring_report(io.BytesIO(), monitoring=mon_plain, charts=True)
    monitoring_report(
        io.BytesIO(), stability=pd.DataFrame(index=pd.Index(["2025-01"], name="period"))
    )
    monitoring_report(
        io.BytesIO(), csi_details={"x": csi_table(["a", "b"], ["a", "a"], {"a": 10.0, "b": 20.0})}
    )
    monitoring_report(io.BytesIO(), transition=transition_matrix(["a", "b"], ["a", "a"]))
    monitoring_report(
        io.BytesIO(),
        roll_rates=pd.Series(
            [0.1, 0.2], index=pd.Index(["a", "b"], name="before"), name="roll_rate"
        ),
    )
    monitoring_report(
        io.BytesIO(),
        backtest=backtest_table(["a", "a", "b", "b"], [0, 1, 0, 1], [0.2, 0.8, 0.3, 0.7]),
    )
    monitoring_report(
        io.BytesIO(),
        vintage=vintage_table([1, 1, 2, 2], ["2024-01"] * 4, [1, 2, 1, 2], [0, 1, 0, 0]),
    )
    monitoring_report(
        io.BytesIO(),
        information=information_table(
            pd.DataFrame({"x": list("aabbabbb")}), [0, 1, 0, 1, 0, 0, 1, 1], ["p1"] * 4 + ["p2"] * 4
        ),
    )
    monitoring_report(
        io.BytesIO(), psi_details={"x": psi_table(["a", "b"], ["a", "a"])}, charts=True
    )
    monitoring_report(
        io.BytesIO(),
        default_rates=pd.DataFrame(
            {"total": [10], "event": [1], "exited": [0], "event_rate": [0.1]},
            index=pd.Index(["A"], name="grade"),
        ),
    )
    monitoring_report(
        io.BytesIO(), stage=stage_table([1, 2, 3], [100.0, 50.0, 25.0], [1.0, 5.0, 10.0])
    )
