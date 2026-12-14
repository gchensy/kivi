"""Ready-to-use multi-sheet scorecard and monitoring Excel report templates."""

import os
import typing
from collections import abc

import numpy as np
import pandas as pd

from .. import _validation, plotting
from .. import scorecard as scorecard_mod
from .. import spec as spec_mod
from . import _layout, _rules, _writer

_SCORECARD_DEFAULTS: dict[str, str] = {
    "overview": "Overview",
    "profile": "Profile",
    "binning_summary": "Binning_Summary",
    "woe_tables": "WOE_Tables",
    "selection": "Selection",
    "scorecard": "Scorecard",
    "performance": "Performance",
    "calibration_strategy": "Calibration_Strategy",
    "stability": "Stability",
    "comparison": "Comparison",
}

_MONITORING_DEFAULTS: dict[str, str] = {
    "overview": "Overview",
    "monitoring": "Monitoring",
    "feature_psi": "Feature_PSI",
    "feature_iv": "Feature_IV",
    "vintage": "Vintage",
    "migration": "Migration",
    "calibration_ecl": "Calibration_ECL",
}


def _resolve_sheet_names(
    defaults: dict[str, str],
    overrides: abc.Mapping[str, str] | None,
    active_keys: abc.Sequence[str],
) -> dict[str, str]:
    """Validate optional `sheet_names` overrides and check uniqueness of active sheets."""
    resolved = dict(defaults)
    if overrides is not None:
        if not isinstance(overrides, abc.Mapping):
            raise ValueError(
                f"sheet_names must be a mapping of section key to sheet name, got "
                f"{type(overrides).__name__}"
            )
        for key, value in overrides.items():
            if key not in defaults:
                raise ValueError(
                    f"unknown sheet_names key {_validation.shown(key)}; "
                    f"expected one of {_validation.shown_list(sorted(defaults))}"
                )
            resolved[key] = _layout.validate_sheet_name(value)
    seen: list[str] = []
    for key in active_keys:
        name = _layout.validate_sheet_name(resolved[key], seen)
        seen.append(name)
    return resolved


def _check_df(value: object, name: str) -> pd.DataFrame | None:
    """Validate an optional DataFrame argument."""
    if value is None:
        return None
    if not isinstance(value, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame or None, got {type(value).__name__}")
    return value


def _check_series(value: object, name: str) -> pd.Series | None:
    """Validate an optional Series argument."""
    if value is None:
        return None
    if not isinstance(value, pd.Series):
        raise ValueError(f"{name} must be a pandas Series or None, got {type(value).__name__}")
    return value


def _check_df_or_mapping(value: object, name: str) -> dict[str, pd.DataFrame] | None:
    """Validate an optional DataFrame or non-empty mapping of str to DataFrame."""
    if value is None:
        return None
    if isinstance(value, pd.DataFrame):
        return {"": value}
    if isinstance(value, abc.Mapping):
        if not value:
            raise ValueError(f"{name} mapping must not be empty")
        result: dict[str, pd.DataFrame] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(
                    f"{name} keys must be strings, got {_validation.shown_argument(k)}"
                )
            if not isinstance(v, pd.DataFrame):
                raise ValueError(
                    f"{name}[{_validation.shown(k)}] must be a DataFrame, got {type(v).__name__}"
                )
            result[k] = v
        return result
    raise ValueError(
        f"{name} must be a DataFrame, a mapping of DataFrames or None, got {type(value).__name__}"
    )


def _check_df_mapping(value: object, name: str) -> dict[str, pd.DataFrame] | None:
    """Validate an optional non-empty mapping of str to DataFrame."""
    if value is None:
        return None
    if not isinstance(value, abc.Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty mapping of DataFrames or None")
    result: dict[str, pd.DataFrame] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise ValueError(f"{name} keys must be strings, got {_validation.shown_argument(k)}")
        if not isinstance(v, pd.DataFrame):
            raise ValueError(
                f"{name}[{_validation.shown(k)}] must be a DataFrame, got {type(v).__name__}"
            )
        result[k] = v
    return result


def _embed_and_close(
    ws: _writer.SheetWriter,
    plt: typing.Any,
    drawn: typing.Any,
    *,
    row: int | None = None,
    col: int = 0,
    scale: float = 0.85,
) -> None:
    """Embed a temporary matplotlib chart on `ws` and close its figure immediately."""
    fig = drawn[0].figure if isinstance(drawn, tuple) else drawn.figure
    try:
        ws.add_figure(drawn, row=row, col=col, scale=scale)
    finally:
        plt.close(fig)


def _has_comparison_targets(table: pd.DataFrame) -> bool:
    """Whether a table has the target columns required by `kivi.plotting.comparison_chart`."""
    required = {
        "reference_share",
        "current_share",
        "psi",
        "reference_event_rate",
        "current_event_rate",
    }
    return required.issubset(table.columns)


def scorecard_report(
    target: str | os.PathLike[str] | typing.BinaryIO,
    *,
    scorecard: scorecard_mod.ScorecardSpec | None = None,
    binning: spec_mod.BinningSpec | None = None,
    profile: pd.DataFrame | None = None,
    correlation: pd.DataFrame | None = None,
    model: pd.DataFrame | None = None,
    vif: pd.Series | None = None,
    selection_path: pd.DataFrame | None = None,
    gains: pd.DataFrame | abc.Mapping[str, pd.DataFrame] | None = None,
    roc: pd.DataFrame | abc.Mapping[str, pd.DataFrame] | None = None,
    calibration: pd.DataFrame | abc.Mapping[str, pd.DataFrame] | None = None,
    cutoff: pd.DataFrame | None = None,
    psi: pd.DataFrame | abc.Mapping[str, pd.DataFrame] | None = None,
    comparison: pd.DataFrame | abc.Mapping[str, pd.DataFrame] | None = None,
    metadata: abc.Mapping[str, object] | None = None,
    sheet_names: abc.Mapping[str, str] | None = None,
    charts: bool = False,
    theme: _rules.Theme | None = None,
) -> None:
    """Build a multi-sheet scorecard development and validation Excel report.

    Creates an ``Overview`` directory sheet plus one formatted worksheet for
    each non-``None`` modeling artifact supplied. Never recalculates model
    statistics or mutates caller inputs.

    Parameters
    ----------
    target : str, os.PathLike or binary file-like
        Output ``.xlsx`` path or writable binary stream such as `io.BytesIO`.
    scorecard : kivi.scorecard.ScorecardSpec, optional
        Fitted scorecard specification. When given without `binning`, its
        ``scorecard.binning`` is also used for the binning summary and WOE
        tables.
    binning : kivi.spec.BinningSpec, optional
        Fitted binning specification for ``Binning_Summary`` and ``WOE_Tables``.
    profile : pandas.DataFrame, optional
        Univariate profile from `kivi.univariate.profile_table`.
    correlation : pandas.DataFrame, optional
        Correlation matrix such as ``X.corr()``.
    model : pandas.DataFrame, optional
        Regression table from `kivi.selection.logistic_regression`.
    vif : pandas.Series, optional
        Variance inflation factors from `kivi.selection.vif`.
    selection_path : pandas.DataFrame, optional
        Nested model path from `kivi.selection.selection_path`.
    gains : pandas.DataFrame or mapping, optional
        One `kivi.metrics.gains_table` or a mapping by sample name (such as
        ``{"Dev": ..., "OOT": ...}``).
    roc : pandas.DataFrame or mapping, optional
        One `kivi.metrics.roc_table` or a mapping by sample name. When
        ``charts=True``, multiple samples are overlaid on one ROC chart.
    calibration : pandas.DataFrame or mapping, optional
        One `kivi.calibration.calibration_table` or a mapping by sample name.
    cutoff : pandas.DataFrame, optional
        Cut-off table from `kivi.strategy.cutoff_table`.
    psi : pandas.DataFrame or mapping, optional
        One `kivi.stability.psi_table` (or `kivi.stability.comparison_table`)
        or a mapping by variable or sample name.
    comparison : pandas.DataFrame or mapping, optional
        One `kivi.stability.comparison_table` or a mapping by variable or
        sample name.
    metadata : mapping of str to object, optional
        Report metadata key-value entries shown on the ``Overview`` sheet.
    sheet_names : mapping of str to str, optional
        Custom worksheet names keyed by section identifier (``'overview'``,
        ``'profile'``, ``'binning_summary'``, ``'woe_tables'``,
        ``'selection'``, ``'scorecard'``, ``'performance'``,
        ``'calibration_strategy'``, ``'stability'``, ``'comparison'``).
    charts : bool, default False
        Whether to render and embed matching `kivi.plotting` charts. Requires
        ``matplotlib`` (``pip install "kivi[excel,plot]"``).
    theme : Theme, optional
        Visual theme for the workbook.

    Raises
    ------
    ImportError
        If ``xlsxwriter`` is not installed, or if ``charts=True`` and
        ``matplotlib`` is not installed.
    ValueError
        If no modeling artifact is provided or any argument is invalid.

    See Also
    --------
    monitoring_report : Multi-sheet periodic monitoring and vintage report.
    ExcelReport : Build custom multi-sheet layouts directly.

    Examples
    --------
    >>> import io
    >>> from kivi.datasets import load_bank
    >>> from kivi.excel import scorecard_report
    >>> from kivi.spec import fit_spec
    >>> data = load_bank().iloc[:200]
    >>> binning = fit_spec(data[["age", "housing"]], data["target"], bins=3)
    >>> buf = io.BytesIO()
    >>> scorecard_report(buf, binning=binning, metadata={"Sample": "Bank 200"})
    >>> buf.getvalue()[:2]
    b'PK'
    """
    _writer._check_target(target)
    _writer._check_theme(theme)
    _rules._check_bool(charts, "charts")
    if scorecard is not None and not isinstance(scorecard, scorecard_mod.ScorecardSpec):
        raise ValueError(
            f"scorecard must be a ScorecardSpec or None, got {type(scorecard).__name__}"
        )
    if binning is not None and not isinstance(binning, spec_mod.BinningSpec):
        raise ValueError(f"binning must be a BinningSpec or None, got {type(binning).__name__}")
    resolved_binning = (
        binning if binning is not None else (scorecard.binning if scorecard is not None else None)
    )
    _check_df(profile, "profile")
    _check_df(correlation, "correlation")
    _check_df(model, "model")
    _check_series(vif, "vif")
    _check_df(selection_path, "selection_path")
    gains_map = _check_df_or_mapping(gains, "gains")
    roc_map = _check_df_or_mapping(roc, "roc")
    cal_map = _check_df_or_mapping(calibration, "calibration")
    _check_df(cutoff, "cutoff")
    psi_map = _check_df_or_mapping(psi, "psi")
    comp_map = _check_df_or_mapping(comparison, "comparison")
    if metadata is not None and not isinstance(metadata, abc.Mapping):
        raise ValueError(f"metadata must be a mapping or None, got {type(metadata).__name__}")

    has_selection = any(x is not None for x in (correlation, vif, selection_path, model))
    has_perf = gains_map is not None or roc_map is not None
    has_cal_strat = cal_map is not None or cutoff is not None
    active_sections: list[str] = []
    if profile is not None:
        active_sections.append("profile")
    if resolved_binning is not None:
        active_sections.extend(["binning_summary", "woe_tables"])
    if has_selection:
        active_sections.append("selection")
    if scorecard is not None:
        active_sections.append("scorecard")
    if has_perf:
        active_sections.append("performance")
    if has_cal_strat:
        active_sections.append("calibration_strategy")
    if psi_map is not None:
        active_sections.append("stability")
    if comp_map is not None:
        active_sections.append("comparison")
    if not active_sections:
        raise ValueError("scorecard_report requires at least one table or specification")

    names = _resolve_sheet_names(_SCORECARD_DEFAULTS, sheet_names, ["overview", *active_sections])
    plt = _writer.require_matplotlib() if charts else None

    with _writer.ExcelReport(target, theme=theme) as report:
        overview = report.sheet(names["overview"])
        overview.add_heading("Scorecard Report")
        if metadata:
            overview.add_kv_block(metadata, title="Report Metadata")
        if scorecard is not None:
            cal_kind = (
                str(scorecard.calibration["kind"]) if scorecard.calibration is not None else "none"
            )
            scale_grades: object = len(scorecard.scale) if scorecard.scale is not None else "none"
            overview.add_kv_block(
                {
                    "PDO": scorecard.pdo,
                    "Base Score": scorecard.base_score,
                    "Base Odds": scorecard.base_odds,
                    "Characteristics": len(scorecard.binning.columns),
                    "Calibration": cal_kind,
                    "Master Scale Grades": scale_grades,
                },
                title="Scorecard Scaling",
                formats={"PDO": "0.0", "Base Score": "#,##0.0", "Base Odds": "0.0"},
            )
        overview.add_heading("Contents", level=2)
        for sec in active_sections:
            overview.add_link(names[sec])

        if profile is not None:
            ws = report.sheet(names["profile"])
            ws.add_heading("Univariate Profile")
            ws.add_table(profile, autofilter=True, freeze_header=True)

        if resolved_binning is not None:
            ws_sum = report.sheet(names["binning_summary"])
            ws_sum.add_heading("Binning Summary")
            ws_sum.add_table(resolved_binning.summary(), autofilter=True, freeze_header=True)

            ws_woe = report.sheet(names["woe_tables"])
            ws_woe.add_heading("WOE Tables")
            for var_name, woe_df in resolved_binning.tables.items():
                rng = ws_woe.add_table(woe_df, title=var_name, totals=True)
                if charts:
                    _embed_and_close(
                        ws_woe,
                        plt,
                        plotting.woe_chart(woe_df),
                        row=rng.first_row,
                        col=rng.last_col + 2,
                    )

        if has_selection:
            ws = report.sheet(names["selection"])
            ws.add_heading("Variable Selection and Model")
            if correlation is not None:
                rng = ws.add_table(correlation, title="Correlation Matrix", semantic="correlation")
                if charts:
                    _embed_and_close(
                        ws,
                        plt,
                        plotting.correlation_chart(correlation),
                        row=rng.first_row,
                        col=rng.last_col + 2,
                    )
            if vif is not None:
                ws.add_table(vif, title="Variance Inflation Factors")
            if selection_path is not None:
                ws.add_table(selection_path, title="Selection Path")
            if model is not None:
                ws.add_table(model, title="Model Coefficients")
                attrs = model.attrs
                notes = [
                    f"{k} = {attrs[k]:.4f}" if isinstance(attrs[k], float) else f"{k} = {attrs[k]}"
                    for k in ("log_likelihood", "converged", "iterations")
                    if k in attrs
                ]
                if notes:
                    ws.add_note("Model fit: " + ", ".join(notes))

        if scorecard is not None:
            ws = report.sheet(names["scorecard"])
            ws.add_heading("Scorecard Points and Scale")
            ws.add_table(scorecard.table, title="Points Table", semantic="scorecard")
            if scorecard.unseen_points:
                unseen_series = pd.Series(dict(scorecard.unseen_points), name="points")
                unseen_series.index.name = "variable"
                ws.add_table(unseen_series, title="Unseen Points")
            if scorecard.scale is not None:
                ws.add_table(scorecard.scale, title="Master Scale", semantic="master_scale")

        if has_perf:
            ws = report.sheet(names["performance"])
            ws.add_heading("Model Performance")
            if gains_map is not None:
                for label, tbl in gains_map.items():
                    section_title = f"Gains - {label}" if label else "Gains Table"
                    rng = ws.add_table(tbl, title=section_title)
                    if charts:
                        _embed_and_close(
                            ws,
                            plt,
                            plotting.gains_chart(tbl),
                            row=rng.first_row,
                            col=rng.last_col + 2,
                        )
                        _embed_and_close(
                            ws,
                            plt,
                            plotting.distribution_chart(tbl),
                            col=0,
                        )
            if roc_map is not None:
                if charts:
                    ax = None
                    for sample_name, roc_df in roc_map.items():
                        ax = plotting.roc_chart(roc_df, label=sample_name or None, ax=ax)
                    _embed_and_close(ws, plt, ax, col=0)
                for label, tbl in roc_map.items():
                    section_title = f"ROC - {label}" if label else "ROC Table"
                    ws.add_table(tbl, title=section_title)

        if has_cal_strat:
            ws = report.sheet(names["calibration_strategy"])
            ws.add_heading("Calibration and Strategy")
            if cal_map is not None:
                for label, tbl in cal_map.items():
                    section_title = f"Calibration - {label}" if label else "Calibration Table"
                    ws.add_table(tbl, title=section_title)
                if charts:
                    ax = None
                    for sample_name, cal_df in cal_map.items():
                        ax = plotting.calibration_chart(cal_df, label=sample_name or None, ax=ax)
                    _embed_and_close(ws, plt, ax, col=0)
            if cutoff is not None:
                rng = ws.add_table(cutoff, title="Cut-off Table")
                if charts:
                    _embed_and_close(
                        ws,
                        plt,
                        plotting.cutoff_chart(cutoff),
                        row=rng.first_row,
                        col=rng.last_col + 2,
                    )
                    if "profit" in cutoff.columns and cutoff["profit"].notna().any():
                        _embed_and_close(ws, plt, plotting.profit_chart(cutoff), col=0)

        if psi_map is not None:
            ws = report.sheet(names["stability"])
            ws.add_heading("Population Stability")
            for label, tbl in psi_map.items():
                section_title = label or "PSI Table"
                rng = ws.add_table(tbl, title=section_title, totals=True)
                if charts:
                    chart = (
                        plotting.comparison_chart(tbl)
                        if _has_comparison_targets(tbl)
                        else plotting.psi_chart(tbl)
                    )
                    _embed_and_close(ws, plt, chart, row=rng.first_row, col=rng.last_col + 2)

        if comp_map is not None:
            ws = report.sheet(names["comparison"])
            ws.add_heading("Sample Comparison")
            for label, tbl in comp_map.items():
                section_title = label or "Comparison Table"
                rng = ws.add_table(tbl, title=section_title, semantic="comparison", totals=True)
                if charts:
                    chart = (
                        plotting.comparison_chart(tbl)
                        if _has_comparison_targets(tbl)
                        else plotting.psi_chart(tbl)
                    )
                    _embed_and_close(ws, plt, chart, row=rng.first_row, col=rng.last_col + 2)


def monitoring_report(
    target: str | os.PathLike[str] | typing.BinaryIO,
    *,
    monitoring: pd.DataFrame | None = None,
    stability: pd.DataFrame | None = None,
    information: pd.DataFrame | None = None,
    psi_details: abc.Mapping[str, pd.DataFrame] | None = None,
    csi_details: abc.Mapping[str, pd.DataFrame] | None = None,
    vintage: pd.DataFrame | None = None,
    transition: pd.DataFrame | None = None,
    roll_rates: pd.Series | None = None,
    default_rates: pd.DataFrame | None = None,
    backtest: pd.DataFrame | None = None,
    stage: pd.DataFrame | None = None,
    metadata: abc.Mapping[str, object] | None = None,
    sheet_names: abc.Mapping[str, str] | None = None,
    charts: bool = False,
    theme: _rules.Theme | None = None,
) -> None:
    """Build a multi-sheet out-of-time monitoring and portfolio Excel report.

    Creates an ``Overview`` sheet with PSI alert summaries and internal links,
    followed by formatted worksheets for each non-``None`` monitoring, vintage,
    migration, calibration or IFRS 9 ECL table supplied.

    Parameters
    ----------
    target : str, os.PathLike or binary file-like
        Output ``.xlsx`` path or writable binary stream such as `io.BytesIO`.
    monitoring : pandas.DataFrame, optional
        Periodic score report from `kivi.monitoring.monitoring_table`.
    stability : pandas.DataFrame, optional
        Variable PSI matrix from `kivi.monitoring.stability_table`. Explicitly
        formatted with ``semantic='stability'`` (0.10 / 0.25 alerts).
    information : pandas.DataFrame, optional
        Variable IV matrix from `kivi.monitoring.information_table`. Explicitly
        formatted with ``semantic='information'``.
    psi_details : mapping of str to DataFrame, optional
        Per-variable `kivi.stability.psi_table` or
        `kivi.stability.comparison_table` drill-down tables.
    csi_details : mapping of str to DataFrame, optional
        Per-variable `kivi.stability.csi_table` drill-down tables.
    vintage : pandas.DataFrame, optional
        Vintage table from `kivi.vintage.vintage_table`.
    transition : pandas.DataFrame, optional
        Transition matrix from `kivi.vintage.transition_matrix`.
    roll_rates : pandas.Series, optional
        Roll rates from `kivi.vintage.roll_rates`.
    default_rates : pandas.DataFrame, optional
        Default rate table from `kivi.vintage.default_rate_table`.
    backtest : pandas.DataFrame, optional
        Back-test table from `kivi.calibration.backtest_table`.
    stage : pandas.DataFrame, optional
        IFRS 9 staging summary from `kivi.lifetime.stage_table`.
    metadata : mapping of str to object, optional
        Report metadata key-value entries shown on ``Overview``.
    sheet_names : mapping of str to str, optional
        Custom worksheet names keyed by section identifier (``'overview'``,
        ``'monitoring'``, ``'feature_psi'``, ``'feature_iv'``, ``'vintage'``,
        ``'migration'``, ``'calibration_ecl'``).
    charts : bool, default False
        Whether to render and embed matching `kivi.plotting` charts. Requires
        ``matplotlib`` (``pip install "kivi[excel,plot]"``).
    theme : Theme, optional
        Visual theme for the workbook.

    Raises
    ------
    ImportError
        If ``xlsxwriter`` is not installed, or if ``charts=True`` and
        ``matplotlib`` is not installed.
    ValueError
        If no monitoring table is provided or any argument is invalid.

    See Also
    --------
    scorecard_report : Multi-sheet scorecard development and validation report.
    ExcelReport : Build custom multi-sheet layouts directly.

    Examples
    --------
    >>> import io
    >>> import pandas as pd
    >>> from kivi.excel import monitoring_report
    >>> from kivi.monitoring import monitoring_table
    >>> score = [0.1, 0.3, 0.7, 0.9, 0.2, 0.4, 0.6, 0.8]
    >>> period = ["2025-01"] * 4 + ["2025-02"] * 4
    >>> target = [0, 0, 1, 1, 0, 1, 0, 1]
    >>> mon = monitoring_table(score, period, target, reference_period="2025-01", bins=2)
    >>> buf = io.BytesIO()
    >>> monitoring_report(buf, monitoring=mon)
    >>> buf.getvalue()[:2]
    b'PK'
    """
    _writer._check_target(target)
    _writer._check_theme(theme)
    _rules._check_bool(charts, "charts")
    _check_df(monitoring, "monitoring")
    _check_df(stability, "stability")
    _check_df(information, "information")
    psi_map = _check_df_mapping(psi_details, "psi_details")
    csi_map = _check_df_mapping(csi_details, "csi_details")
    _check_df(vintage, "vintage")
    _check_df(transition, "transition")
    _check_series(roll_rates, "roll_rates")
    _check_df(default_rates, "default_rates")
    _check_df(backtest, "backtest")
    _check_df(stage, "stage")
    if metadata is not None and not isinstance(metadata, abc.Mapping):
        raise ValueError(f"metadata must be a mapping or None, got {type(metadata).__name__}")

    has_feature_psi = stability is not None or psi_map is not None or csi_map is not None
    has_migration = transition is not None or roll_rates is not None
    has_cal_ecl = default_rates is not None or backtest is not None or stage is not None

    active_sections: list[str] = []
    if monitoring is not None:
        active_sections.append("monitoring")
    if has_feature_psi:
        active_sections.append("feature_psi")
    if information is not None:
        active_sections.append("feature_iv")
    if vintage is not None:
        active_sections.append("vintage")
    if has_migration:
        active_sections.append("migration")
    if has_cal_ecl:
        active_sections.append("calibration_ecl")
    if not active_sections:
        raise ValueError("monitoring_report requires at least one monitoring table")

    names = _resolve_sheet_names(_MONITORING_DEFAULTS, sheet_names, ["overview", *active_sections])
    plt = _writer.require_matplotlib() if charts else None

    with _writer.ExcelReport(target, theme=theme) as report:
        overview = report.sheet(names["overview"])
        overview.add_heading("Monitoring Report")
        if metadata:
            overview.add_kv_block(metadata, title="Report Metadata")

        alert_summary: dict[str, object] = {}
        if monitoring is not None and "psi" in monitoring.columns:
            psi_vals = monitoring["psi"].to_numpy(dtype=float, na_value=np.nan)
            alert_summary["Monitoring Periods"] = len(monitoring)
            alert_summary["Score PSI >= 0.10 Periods"] = int(np.sum(psi_vals >= 0.10))
            alert_summary["Score PSI >= 0.25 Periods"] = int(np.sum(psi_vals >= 0.25))
        if stability is not None and len(stability.columns) > 0:
            stab_vals = stability.to_numpy(dtype=float, na_value=np.nan)
            col_max = np.nanmax(stab_vals, axis=0) if stab_vals.size > 0 else np.array([])
            alert_summary["Monitored Variables"] = len(stability.columns)
            alert_summary["Variables with PSI >= 0.10"] = int(np.sum(col_max >= 0.10))
            alert_summary["Variables with PSI >= 0.25"] = int(np.sum(col_max >= 0.25))
        if alert_summary:
            overview.add_kv_block(
                alert_summary,
                title="PSI Alert Summary",
                formats={k: "#,##0" for k in alert_summary},
            )
        overview.add_heading("Contents", level=2)
        for sec in active_sections:
            overview.add_link(names[sec])

        if monitoring is not None:
            ws = report.sheet(names["monitoring"])
            ws.add_heading("Score Monitoring")
            ws.add_table(monitoring, autofilter=True, freeze_header=True)
            if charts:
                if "gini" in monitoring.columns and monitoring["gini"].notna().any():
                    _embed_and_close(
                        ws, plt, plotting.monitoring_chart(monitoring, column="gini"), col=0
                    )
                if "psi" in monitoring.columns and monitoring["psi"].notna().any():
                    _embed_and_close(
                        ws,
                        plt,
                        plotting.monitoring_chart(
                            monitoring, column="psi", kind="bar", levels=[0.1, 0.25]
                        ),
                        col=0,
                    )

        if has_feature_psi:
            ws = report.sheet(names["feature_psi"])
            ws.add_heading("Feature Stability")
            if stability is not None:
                ws.add_table(
                    stability,
                    title="Feature PSI by Period",
                    semantic="stability",
                    autofilter=True,
                    freeze_header=True,
                )
            if psi_map is not None:
                for var_name, tbl in psi_map.items():
                    rng = ws.add_table(tbl, title=f"PSI - {var_name}", totals=True)
                    if charts:
                        chart = (
                            plotting.comparison_chart(tbl)
                            if _has_comparison_targets(tbl)
                            else plotting.psi_chart(tbl)
                        )
                        _embed_and_close(ws, plt, chart, row=rng.first_row, col=rng.last_col + 2)
            if csi_map is not None:
                for var_name, tbl in csi_map.items():
                    ws.add_table(tbl, title=f"CSI - {var_name}", totals=True)

        if information is not None:
            ws = report.sheet(names["feature_iv"])
            ws.add_heading("Feature Information Value")
            ws.add_table(information, semantic="information", autofilter=True, freeze_header=True)

        if vintage is not None:
            ws = report.sheet(names["vintage"])
            ws.add_heading("Vintage Analysis")
            ws.add_table(vintage, semantic="vintage", freeze_header=True)
            if charts:
                _embed_and_close(ws, plt, plotting.vintage_chart(vintage), col=0)

        if has_migration:
            ws = report.sheet(names["migration"])
            ws.add_heading("Delinquency Migration")
            if transition is not None:
                rng = ws.add_table(transition, title="Transition Matrix", semantic="transition")
                if charts:
                    _embed_and_close(
                        ws,
                        plt,
                        plotting.transition_chart(transition),
                        row=rng.first_row,
                        col=rng.last_col + 2,
                    )
            if roll_rates is not None:
                ws.add_table(roll_rates, title="Roll Rates")

        if has_cal_ecl:
            ws = report.sheet(names["calibration_ecl"])
            ws.add_heading("Calibration and Expected Credit Loss")
            if default_rates is not None:
                ws.add_table(default_rates, title="Default Rates")
            if backtest is not None:
                ws.add_table(backtest, title="Back-test")
            if stage is not None:
                ws.add_table(stage, title="IFRS 9 Stages", totals=True)
