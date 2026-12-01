import copy
import dataclasses
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

import kivi
from kivi.binning import (
    bin_edges,
    chimerge_edges,
    cut,
    ks_edges,
    monotonic_edges,
    optimal_edges,
    tree_edges,
)
from kivi.datasets import load_bank
from kivi.scorecard import ScorecardSpec
from kivi.spec import BinningSpec, fit_spec
from kivi.woe import woe_table, woe_transform, woe_trend

INF = np.inf

# x has the special code -1 and two missing values; c has a missing label.
FRAME = pd.DataFrame(
    {
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -1.0, np.nan, np.nan],
        "c": ["a", "a", "b", "b", "a", "b", "c", "a", None, "b"],
    }
)
TARGET = pd.Series([0, 1, 0, 0, 1, 1, 1, 0, 1, 0], name="y")


def _fit(**kwargs):
    kwargs.setdefault("bins", 2)
    kwargs.setdefault("special", {"x": [-1]})
    return fit_spec(FRAME, TARGET, **kwargs)


@pytest.fixture(scope="module")
def bank():
    data = load_bank()
    return data.iloc[:3000], data.iloc[3000:]


@pytest.fixture(scope="module")
def bank_spec(bank):
    development, _ = bank
    return fit_spec(
        development.drop(columns="target"),
        development["target"],
        method={
            "balance": "monotonic",
            "duration": "chimerge",
            "pdays": "tree",
            "campaign": "tree",
            "previous": "tree",
            "day": "uniform",
        },
        bins={"age": [-INF, 25, 35, 45, 55, 65, INF]},
        special={"pdays": [-1]},
        options={"duration": {"alpha": None}},
    )


def test_fit_matches_hand_calculation():
    spec = _fit()
    assert dict(spec.kinds) == {"x": "numeric", "c": "categorical"}
    # The median of the fitted values 1..6; -1 and the missing values are set aside.
    np.testing.assert_array_equal(spec.edges["x"], [-INF, 3.5, INF])
    assert spec.special["x"] == (-1,)
    assert list(spec.special) == ["x"]

    x = spec.tables["x"]
    assert x.index.tolist()[:3] == [-1, pd.Interval(-INF, 3.5), pd.Interval(3.5, INF)]
    assert pd.isna(x.index[3])
    assert x.index.name == "bin"
    assert x.columns.tolist() == [
        "non_event",
        "event",
        "total",
        "non_event_share",
        "event_share",
        "total_share",
        "event_rate",
        "woe",
        "iv",
    ]
    np.testing.assert_array_equal(x["non_event"], [1, 2, 1, 1])
    np.testing.assert_array_equal(x["event"], [1, 1, 2, 1])
    # Five events and five non-events, so the WOE is ln(event / non_event) per group.
    np.testing.assert_allclose(x["woe"], np.log([1, 0.5, 2, 1]))
    np.testing.assert_allclose(x["iv"].sum(), 2 * 0.2 * np.log(2))

    c = spec.tables["c"]
    assert c.index.tolist()[:3] == ["a", "b", "c"]
    assert pd.isna(c.index[3])
    np.testing.assert_array_equal(c["non_event"], [2, 3, 0, 0])
    np.testing.assert_array_equal(c["event"], [2, 1, 1, 1])
    # Zero non-event cells become 0.5: non-event shares 2/6, 3/6, 0.5/6, 0.5/6.
    np.testing.assert_allclose(c["woe"], np.log([0.4 * 3, 0.2 * 2, 0.2 * 12, 0.2 * 12]))
    assert spec.smoothing == 0.5
    assert spec.kivi_version == kivi.__version__
    assert spec.format_version == 1


def test_columns_follow_the_frame_or_the_argument():
    assert _fit().columns.tolist() == ["x", "c"]
    spec = _fit(columns=["c", "x"])
    assert spec.columns.tolist() == ["c", "x"]
    assert spec.cut(FRAME).columns.tolist() == ["c", "x"]
    assert _fit(columns=["c"], special=None).columns.tolist() == ["c"]


def test_cut_groups_like_binning_cut():
    spec = _fit()
    new = pd.DataFrame(
        {"x": [-1, 0.5, 3.5, 3.6, INF, None], "c": ["b", "z", None, "a", "a", "c"], "id": 1},
        index=[10, 11, 12, 13, 14, 15],
    )
    groups = spec.cut(new)
    assert groups.columns.tolist() == ["x", "c"]
    assert groups.index.tolist() == [10, 11, 12, 13, 14, 15]
    expected = cut(new["x"].replace(INF, np.nan), [-INF, 3.5, INF], special=[-1])
    assert groups["x"].cat.categories.tolist() == expected.cat.categories.tolist()
    # inf is not a special code, so it falls into no group and stays missing.
    np.testing.assert_array_equal(groups["x"].cat.codes, [0, 1, 1, 2, -1, -1])
    # Categorical columns are returned as they are.
    pd.testing.assert_series_equal(groups["c"], new["c"])


def test_woe_transform_matches_hand_calculation():
    spec = _fit(unseen={"c": 0.0})
    new = pd.DataFrame(
        {"x": [-1, 0.5, 3.5, 3.6, 70.0, None], "c": ["b", "z", None, "a", "a", "c"]},
        index=[10, 11, 12, 13, 14, 15],
    )
    encoded = spec.woe_transform(new)
    assert encoded.index.tolist() == [10, 11, 12, 13, 14, 15]
    assert encoded.dtypes.tolist() == [np.float64, np.float64]
    # -1, the lower bin twice, the upper bin twice and the missing group.
    np.testing.assert_allclose(encoded["x"], np.log([1, 0.5, 0.5, 2, 2, 1]))
    # "z" is unseen and gets 0; the missing label has its own group.
    np.testing.assert_allclose(encoded["c"], np.log([0.4, 1, 2.4, 1.2, 1.2, 2.4]))
    for column in ("x", "c"):
        groups = spec.cut(new)[column]
        np.testing.assert_array_equal(
            encoded[column], woe_transform(groups, spec.tables[column], unseen=0.0)
        )


@pytest.mark.parametrize(
    "fit,column,value,shown",
    [
        ({}, "c", "new", "'new'"),
        ({"special": {"x": [-1, -2]}}, "x", -2.0, "-2"),
        ({"bins": {"x": [-INF, 0, 3.5, INF]}}, "x", -5.0, r"Interval\(-inf, 0.0"),
    ],
)
def test_unseen_groups_raise_by_default(fit, column, value, shown):
    spec = _fit(**fit)
    with pytest.raises(
        ValueError, match=rf"column '{column}': 1 group\(s\) are not in table, such as {shown}"
    ):
        spec.woe_transform(FRAME.assign(**{column: value}).iloc[:1])


def test_missing_values_are_unseen_without_a_missing_group():
    observed = FRAME["c"].notna()
    spec = fit_spec(FRAME.loc[observed, ["c"]], TARGET[observed])
    assert not spec.tables["c"].index.hasnans
    with pytest.raises(ValueError, match="column 'c': 1 group.* such as nan"):
        spec.woe_transform(FRAME)


def test_unseen_policy_is_per_column():
    spec = _fit(special={"x": [-1, -2]}, unseen={"x": -0.25})
    assert dict(spec.unseen) == {"x": -0.25, "c": "raise"}
    new = pd.DataFrame({"x": [-2.0, 1.0], "c": ["a", "a"]})
    np.testing.assert_allclose(spec.woe_transform(new)["x"], [-0.25, np.log(0.5)])
    with pytest.raises(ValueError, match="column 'c': 1 group"):
        spec.woe_transform(new.assign(c=["a", "new"]))
    everywhere = _fit(unseen=1)
    assert dict(everywhere.unseen) == {"x": 1.0, "c": 1.0}
    assert isinstance(everywhere.unseen["x"], float)


@pytest.mark.parametrize("infinite", [-INF, INF])
def test_infinity_is_unseen_rather_than_missing(infinite):
    new = pd.DataFrame({"x": [infinite, None], "c": ["a", "a"]})
    spec = _fit()
    assert spec.cut(new)["x"].isna().all()
    with pytest.raises(
        ValueError,
        match=f"column 'x': 1 value\\(s\\) are infinite and not special codes, such as {infinite}",
    ):
        spec.woe_transform(new)
    lenient = _fit(unseen={"x": 0.5})
    # The missing value keeps the WOE of the missing group, ln(1 / 1); inf no longer gets the
    # WOE of the last interval, ln(2).
    np.testing.assert_allclose(lenient.woe_transform(new)["x"], [0.5, 0.0])


def test_infinite_special_codes_keep_their_group():
    frame = FRAME.assign(x=FRAME["x"].replace(-1.0, INF))
    spec = fit_spec(frame, TARGET, bins=2, special={"x": [INF]})
    new = pd.DataFrame({"x": [INF, 0.5, -INF], "c": ["a", "a", "a"]})
    assert spec.cut(new)["x"].tolist()[:2] == [INF, spec.cut(new)["x"].cat.categories[1]]
    with pytest.raises(ValueError, match="1 value\\(s\\) are infinite and not special codes"):
        spec.woe_transform(new)
    np.testing.assert_allclose(
        spec.woe_transform(new.iloc[:2])["x"], spec.tables["x"]["woe"].to_numpy()[:2]
    )


def test_complex_columns_are_rejected():
    frame = pd.DataFrame({"z": np.arange(10) + 1j * np.arange(10), "x": FRAME["x"]})
    with pytest.raises(
        ValueError, match="column 'z' has the complex dtype complex128, which kivi can neither"
    ):
        fit_spec(frame, TARGET, bins=2)
    spec = _fit()
    with pytest.raises(
        ValueError, match="column 'x' was fitted as numeric but has the complex dtype complex128"
    ):
        spec.woe_transform(pd.DataFrame({"x": [1.0 + 0j], "c": ["a"]}))


def test_tables_may_label_intervals_by_their_exact_edges():
    values = pd.Series(np.arange(1, 9.0) / 7)
    target = pd.Series([0, 0, 1, 0, 1, 1, 0, 1])
    spec = fit_spec(pd.DataFrame({"x": values}), target, bins=2)
    edges = spec.edges["x"]
    # pandas.cut shows the edge rounded, as 0.643.
    assert str(spec.tables["x"].index[0]) == "(-inf, 0.643]"
    exact = woe_table(pd.cut(values, pd.IntervalIndex.from_breaks(edges)), target)
    assert exact.index[0] == pd.Interval(-np.inf, edges[1]) != spec.tables["x"].index[0]
    replaced = dataclasses.replace(spec, tables={"x": exact})
    assert replaced == spec
    assert replaced.tables["x"].index.tolist() == spec.tables["x"].index.tolist()
    assert_frame_equal(
        replaced.woe_transform(pd.DataFrame({"x": values})),
        spec.woe_transform(pd.DataFrame({"x": values})),
    )
    # An exact and a rounded label of the same interval are the same group. Object indices
    # keep pandas from hashing the intervals, which warns on NumPy < 2.2.
    rounded = spec.tables["x"]
    both = pd.DataFrame(
        rounded.to_numpy()[[0, 0, 1]],
        columns=rounded.columns,
        index=pd.Index([exact.index[0], *rounded.index], dtype=object),
    )
    with pytest.raises(ValueError, match="table of column 'x' must have one row per group"):
        dataclasses.replace(spec, tables={"x": both})
    other = exact.set_axis(pd.Index([pd.Interval(-np.inf, 0.6), exact.index[1]], dtype=object))
    with pytest.raises(ValueError, match="neither special codes nor intervals of its edges"):
        dataclasses.replace(spec, tables={"x": other})


def test_minus_infinity_is_reported_without_a_missing_group():
    observed = FRAME["x"].notna()
    spec = fit_spec(FRAME.loc[observed, ["x"]], TARGET[observed], bins=2, special={"x": [-1]})
    with pytest.raises(ValueError, match="column 'x': 1 value\\(s\\) are infinite and not special"):
        spec.woe_transform(pd.DataFrame({"x": [-INF, 1.0]}))


def test_columns_accept_a_numpy_array():
    spec = _fit(columns=np.array(["c", "x"]))
    assert spec.columns.tolist() == ["c", "x"]
    assert all(type(name) is str for name in spec.kinds)
    assert repr(spec.select(np.array(["x"]))) == "BinningSpec(columns=['x'])"


def test_methods_match_the_binning_functions(bank, bank_spec):
    development, _ = bank
    target = development["target"]
    expected = {
        "balance": monotonic_edges(development["balance"], target, smoothing=0.5),
        "duration": chimerge_edges(development["duration"], target, alpha=None),
        "pdays": tree_edges(development["pdays"], target, special=[-1]),
        "previous": tree_edges(development["previous"], target),
        "day": bin_edges(development["day"], bins=5, method="uniform"),
        "age": np.array([-INF, 25, 35, 45, 55, 65, INF]),
    }
    for column, edges in expected.items():
        np.testing.assert_array_equal(bank_spec.edges[column], edges)
    np.testing.assert_array_equal(bank_spec.edges["pdays"], [-INF, 100, 177, 192, 370, INF])
    for column, edges in expected.items():
        special = [-1] if column == "pdays" else None
        table = woe_table(cut(development[column], edges, special=special), target)
        assert bank_spec.tables[column].index.tolist() == list(table.index)
        np.testing.assert_array_equal(bank_spec.tables[column].to_numpy(), table.to_numpy())
    job = woe_table(development["job"], target)
    assert bank_spec.tables["job"].index.tolist() == job.index.tolist()
    np.testing.assert_array_equal(bank_spec.tables["job"].to_numpy(), job.to_numpy())
    assert bank_spec.kinds["job"] == "categorical"
    assert list(bank_spec.special) == [
        "age",
        "balance",
        "day",
        "duration",
        "campaign",
        "pdays",
        "previous",
    ]


def test_options_reach_the_binning_function(bank):
    development, _ = bank
    target = development["target"]
    spec = fit_spec(
        development[["balance", "pdays"]],
        target,
        method="tree",
        bins={"balance": 3},
        special={"pdays": [-1]},
        options={"balance": {"min_bin_share": 0.2, "criterion": "gini"}},
    )
    np.testing.assert_array_equal(
        spec.edges["balance"],
        tree_edges(development["balance"], target, max_bins=3, min_bin_share=0.2, criterion="gini"),
    )
    np.testing.assert_array_equal(
        spec.edges["pdays"], tree_edges(development["pdays"], target, special=[-1])
    )


def test_ks_method_matches_ks_edges(bank):
    development, _ = bank
    frame, target = development[["age", "balance", "pdays"]], development["target"]
    spec = fit_spec(
        frame,
        target,
        method="ks",
        bins={"balance": 4},
        special={"pdays": [-1]},
        options={"balance": {"min_bin_share": 0.1}},
    )
    expected = {
        "age": ks_edges(frame["age"], target),
        "balance": ks_edges(frame["balance"], target, max_bins=4, min_bin_share=0.1),
        "pdays": ks_edges(frame["pdays"], target, special=[-1]),
    }
    np.testing.assert_array_equal(expected["balance"], [-INF, 99, 259, 888, INF])
    for column, edges in expected.items():
        np.testing.assert_array_equal(spec.edges[column], edges)
        special = [-1] if column == "pdays" else None
        table = woe_table(cut(frame[column], edges, special=special), target)
        assert spec.tables[column].index.tolist() == list(table.index)
        np.testing.assert_array_equal(spec.tables[column].to_numpy(), table.to_numpy())
    by_column = fit_spec(
        frame, target, method={"balance": "ks", "pdays": "ks"}, special={"pdays": [-1]}
    )
    np.testing.assert_array_equal(by_column.edges["balance"], ks_edges(frame["balance"], target))
    np.testing.assert_array_equal(by_column.edges["pdays"], expected["pdays"])
    np.testing.assert_array_equal(by_column.edges["age"], bin_edges(frame["age"]))
    pdays = woe_table(cut(frame["pdays"], expected["pdays"], special=[-1]), target)
    assert by_column.tables["pdays"].index.tolist() == list(pdays.index)
    assert by_column.tables["pdays"].index[0] == -1
    # The specification stores the edges, not the method, so the file keeps format version 1.
    assert spec.format_version == 1 and spec.to_dict()["format_version"] == 1
    loaded = BinningSpec.from_json(spec.to_json())
    assert loaded == spec
    assert_frame_equal(loaded.woe_transform(frame), spec.woe_transform(frame))


def test_optimal_method_matches_optimal_edges(bank):
    development, monitoring = bank
    frame, target = development[["age", "balance", "pdays"]], development["target"]
    spec = fit_spec(
        frame,
        target,
        method="optimal",
        bins={"balance": 4},
        special={"pdays": [-1]},
        options={
            "age": {"trend": "u_shaped"},
            "balance": {"min_bin_events": 20, "min_bin_share": 0.1, "initial_bins": 50},
        },
    )
    expected = {
        "age": optimal_edges(frame["age"], target, trend="u_shaped"),
        "balance": optimal_edges(
            frame["balance"],
            target,
            max_bins=4,
            min_bin_events=20,
            min_bin_share=0.1,
            initial_bins=50,
        ),
        "pdays": optimal_edges(frame["pdays"], target, special=[-1]),
    }
    np.testing.assert_array_equal(expected["age"], [-INF, 29, 38, 42, 56, INF])
    for column, edges in expected.items():
        np.testing.assert_array_equal(spec.edges[column], edges)
        special = [-1] if column == "pdays" else None
        table = woe_table(cut(frame[column], edges, special=special), target)
        assert spec.tables[column].index.tolist() == list(table.index)
        np.testing.assert_array_equal(spec.tables[column].to_numpy(), table.to_numpy())
    assert woe_trend(spec.tables["age"]) == "u_shaped"
    balance = spec.tables["balance"]
    assert len(balance) <= 4 and balance["total_share"].min() >= 0.1
    assert balance["event"].min() >= 20 and balance["non_event"].min() >= 20
    # Every bin has both classes, so the smoothing of the specification changes no WOE.
    smoothed = fit_spec(frame, target, method="optimal", special={"pdays": [-1]}, smoothing=5.0)
    for column in ("age", "balance"):
        table = smoothed.tables[column]
        assert (table[["event", "non_event"]] > 0).all(axis=None)
        np.testing.assert_allclose(
            table["woe"], woe_table(smoothed.cut(frame)[column], target)["woe"], rtol=1e-15
        )
    assert spec.format_version == 1
    loaded = BinningSpec.from_json(spec.to_json())
    assert loaded == spec
    assert_frame_equal(loaded.woe_transform(monitoring), spec.woe_transform(monitoring))


def test_monotonic_binning_uses_the_spec_smoothing(bank):
    development, _ = bank
    target = development["target"]
    for smoothing in (0.5, 5.0):
        spec = fit_spec(
            development[["duration"]],
            target,
            method="monotonic",
            bins={"duration": None},
            smoothing=smoothing,
        )
        edges = monotonic_edges(development["duration"], target, max_bins=None, smoothing=smoothing)
        np.testing.assert_array_equal(spec.edges["duration"], edges)
        woe = spec.tables["duration"]["woe"].to_numpy()
        assert (np.diff(woe) > 0).all() or (np.diff(woe) < 0).all()


def test_explicit_edges_are_used_as_given():
    spec = _fit(bins={"x": [-INF, 0, 3.5, INF]})
    np.testing.assert_array_equal(spec.edges["x"], [-INF, 0, 3.5, INF])
    # No fitted value lies in (-inf, 0], so the table leaves that interval out.
    assert spec.tables["x"].index.tolist()[:3] == [-1, pd.Interval(0, 3.5), pd.Interval(3.5, INF)]
    assert spec.cut(FRAME)["x"].cat.categories.tolist()[1] == pd.Interval(-INF, 0.0)


def test_tied_quantiles_warn_with_the_column_name(bank):
    development, _ = bank
    columns = ["age", "pdays"]
    with pytest.warns(
        UserWarning,
        match="column 'pdays': tied edges leave 1 of the 5 requested bins; the value -1 makes "
        "up 82%",
    ):
        spec = fit_spec(development[columns], development["target"])
    np.testing.assert_array_equal(spec.edges["pdays"], [-INF, INF])
    # With the code set aside, the remaining values have distinct quintiles.
    spec = fit_spec(development[columns], development["target"], special={"pdays": [-1]})
    np.testing.assert_array_equal(
        spec.edges["pdays"], bin_edges(development["pdays"], bins=5, special=[-1])
    )
    assert len(spec.edges["pdays"]) == 6


def test_column_without_values_to_fit_gets_one_interval():
    frame = pd.DataFrame(
        {
            "empty": np.full(10, np.nan),
            "coded": np.full(10, -1.0),
            "constant": np.full(10, 7.0),
            "labels": pd.Series([None] * 10, dtype=object),
        }
    )
    with pytest.warns(UserWarning) as caught:
        spec = fit_spec(frame, TARGET, method={"constant": "tree"}, special={"coded": [-1]})
    messages = [str(warning.message) for warning in caught]
    assert messages == [
        "column 'empty' has no values to fit apart from missing, special and zero-weight values; "
        "its edges are [-inf, inf]",
        "column 'coded' has no values to fit apart from missing, special and zero-weight values; "
        "its edges are [-inf, inf]",
    ]
    assert all(warning.filename == __file__ for warning in caught)
    for column in ("empty", "coded", "constant"):
        np.testing.assert_array_equal(spec.edges[column], [-INF, INF])
    # One group with every observation: shares 1 and 1, so the WOE is 0.
    for column, label in (("empty", np.nan), ("labels", np.nan), ("coded", -1)):
        table = spec.tables[column]
        assert len(table) == 1 and table["total"].iloc[0] == 10
        assert table.index[0] == label or (pd.isna(label) and pd.isna(table.index[0]))
        assert table["woe"].iloc[0] == 0.0
    assert spec.tables["constant"].index.tolist() == [pd.Interval(-INF, INF)]
    with pytest.raises(ValueError, match="column 'empty': 1 group"):
        spec.woe_transform(frame.assign(empty=3.0))


@pytest.mark.parametrize("method", ["tree", "ks", "optimal"])
def test_integer_weights_match_repeated_rows(method):
    weights = np.array([1, 2, 1, 3, 1, 1, 2, 1, 1, 2])
    weighted = _fit(method=method, weights=weights)
    repeated = fit_spec(
        FRAME.loc[FRAME.index.repeat(weights)],
        TARGET.loc[TARGET.index.repeat(weights)].rename(None),
        bins=2,
        special={"x": [-1]},
        method=method,
    )
    np.testing.assert_array_equal(weighted.edges["x"], repeated.edges["x"])
    for column in ("x", "c"):
        assert weighted.tables[column].index.equals(repeated.tables[column].index)
        assert weighted.tables[column]["non_event"].dtype == np.float64
        np.testing.assert_array_equal(
            weighted.tables[column].to_numpy(), repeated.tables[column].to_numpy()
        )
    # c: a has weights 1, 2, 1, 1 with labels 0, 1, 1, 0; b has 1, 3, 1, 2 with 0, 0, 1, 0.
    np.testing.assert_array_equal(weighted.tables["c"]["non_event"], [2, 6, 0, 0])
    np.testing.assert_array_equal(weighted.tables["c"]["event"], [3, 1, 2, 1])
    loaded = BinningSpec.from_json(weighted.to_json())
    assert loaded == weighted
    assert loaded.tables["c"]["event"].dtype == np.float64


def test_zero_weights_and_weight_validation():
    weights = np.ones(10)
    weights[[0, 1, 2]] = 0
    spec = _fit(weights=weights, bins={"x": [-INF, 3.5, INF]})
    # The lower interval has weight zero, so it is unseen.
    assert pd.Interval(-INF, 3.5) not in spec.tables["x"].index.tolist()
    with pytest.raises(
        ValueError, match=r"^weights must give both target classes a positive total, got 0.0 for 0"
    ):
        _fit(weights=TARGET.to_numpy())
    with pytest.raises(ValueError, match="frame and weights must have identical indices"):
        _fit(weights=pd.Series(1.0, index=range(1, 11)))
    with pytest.raises(ValueError, match="weights must have one weight per value of frame"):
        _fit(weights=[1.0, 2.0])


@pytest.mark.parametrize(
    "values,special",
    [
        (pd.array([1, 2, 3, 4, 5, 6, -1, -1, None, None], dtype="Int64"), [-1]),
        (pd.array([1.5, 2, 3, 4, 5, 6, -1, -1, None, None], dtype="Float64"), [-1]),
        (np.array([1, 2, 3, 4, 5, 6, -1, -1, np.nan, np.nan]), [-1.0]),
    ],
)
def test_nullable_numeric_dtypes(values, special):
    frame = FRAME.assign(x=values)
    spec = fit_spec(frame, TARGET, bins=2, special={"x": special})
    np.testing.assert_array_equal(spec.tables["x"]["total"], [2, 3, 3, 2])
    loaded = BinningSpec.from_json(spec.to_json())
    assert_frame_equal(loaded.woe_transform(frame), spec.woe_transform(frame))
    np.testing.assert_allclose(spec.woe_transform(frame)["x"].iloc[[0, 6, 8]], np.log([0.5, 1, 1]))


@pytest.mark.parametrize("dtype", ["string", "category", "boolean"])
def test_nullable_categorical_dtypes(dtype):
    labels = ["a", "b", None, "a"] if dtype != "boolean" else [True, False, None, True]
    frame = pd.DataFrame({"g": pd.array(labels, dtype=dtype)})
    spec = fit_spec(frame, [1, 0, 1, 0])
    assert spec.kinds["g"] == "categorical"
    first, second = labels[0], labels[1]
    assert spec.tables["g"].index.tolist()[:2] == [first, second]
    assert type(spec.tables["g"].index[0]) is type(first)
    loaded = BinningSpec.from_json(spec.to_json())
    assert loaded == spec
    encoded = loaded.woe_transform(frame)["g"]
    # Counts (non-event, event): a (1, 1), b (1, 0), missing (0, 1). With the zero cells
    # smoothed to 0.5, both classes have shares 0.4, 0.4, 0.2 in some order.
    np.testing.assert_allclose(encoded, np.log([1.0, 0.5, 2.0, 1.0]))


def test_bank_round_trip_reproduces_groups_and_woe(bank, bank_spec):
    _, monitoring = bank
    text = bank_spec.to_json()
    loaded = BinningSpec.from_json(text)
    assert loaded == bank_spec
    assert loaded.to_json() == text
    assert loaded.columns.equals(bank_spec.columns)
    assert dict(loaded.kinds) == dict(bank_spec.kinds)
    for column in bank_spec.columns:
        assert_frame_equal(loaded.tables[column], bank_spec.tables[column])
    for column in bank_spec.edges:
        np.testing.assert_array_equal(loaded.edges[column], bank_spec.edges[column])
    assert_frame_equal(loaded.cut(monitoring), bank_spec.cut(monitoring))
    encoded = loaded.woe_transform(monitoring)
    assert_frame_equal(encoded, bank_spec.woe_transform(monitoring))
    # The same values as the steps applied to one column alone.
    development, _ = bank
    edges = bank_spec.edges["pdays"]
    table = woe_table(cut(development["pdays"], edges, special=[-1]), development["target"])
    pdays = woe_transform(cut(monitoring["pdays"], edges, special=[-1]), table)
    np.testing.assert_array_equal(encoded["pdays"], pdays)
    assert encoded.index.equals(monitoring.index)
    assert encoded.columns.tolist() == bank_spec.columns.tolist()


def test_json_keeps_label_types_apart():
    frame = pd.DataFrame(
        {
            "flag": [True, False, True, False],
            "code": pd.Categorical([1, 2, 1, 2]),
            "rate": pd.Categorical([1.0, 2.5, 1.0, 2.5]),
            "text": ["1", "x", "1", "x"],
            "mixed": pd.Series([1, "1", 1, "1"], dtype=object),
        }
    )
    spec = fit_spec(frame, [1, 0, 0, 1])
    loaded = BinningSpec.from_json(spec.to_json())
    expected = {
        "flag": [True, False],
        "code": [1, 2],
        "rate": [1.0, 2.5],
        "text": ["1", "x"],
        "mixed": [1, "1"],
    }
    for column, labels in expected.items():
        for table in (spec.tables[column], loaded.tables[column]):
            assert table.index.tolist() == labels
            assert [type(label) for label in table.index] == [type(label) for label in labels]
    variables = {entry["name"]: entry for entry in json.loads(spec.to_json())["variables"]}
    assert [row["bin"] for row in variables["flag"]["table"]] == [True, False]
    assert '"bin": true' in spec.to_json() and '"bin": 1.0' in spec.to_json()
    assert '"bin": "1"' in spec.to_json() and '"bin": 1,' in spec.to_json()
    # True, 1 and 1.0 compare equal, so the JSON text decides equality.
    flipped = spec.to_dict()
    flipped["variables"][0]["table"][0]["bin"] = 1
    assert BinningSpec.from_dict(flipped) != spec


def test_json_encodes_infinities_and_the_missing_group():
    spec = _fit()
    data = json.loads(spec.to_json())
    x = data["variables"][0]
    assert x["edges"] == [{"float": "-inf"}, 3.5, {"float": "inf"}]
    assert x["special"] == [-1]
    assert [row["bin"] for row in x["table"]] == [
        -1,
        {"interval": [{"float": "-inf"}, 3.5], "closed": "right"},
        {"interval": [3.5, {"float": "inf"}], "closed": "right"},
        None,
    ]
    assert data["variables"][1]["table"][3]["bin"] is None
    assert "Infinity" not in spec.to_json() and "NaN" not in spec.to_json()
    loaded = BinningSpec.from_json(spec.to_json())
    assert pd.isna(loaded.tables["c"].index[3])
    np.testing.assert_array_equal(loaded.woe_transform(FRAME), spec.woe_transform(FRAME))


def test_json_is_deterministic():
    first, second = _fit(), _fit()
    assert first.to_json() == second.to_json()
    assert first == second and hash(first) == hash(second)
    data = first.to_dict()
    assert list(data) == ["format", "format_version", "kivi_version", "smoothing", "variables"]
    assert list(data["variables"][0]) == ["name", "kind", "edges", "special", "unseen", "table"]
    assert list(data["variables"][1]) == ["name", "kind", "unseen", "table"]
    assert list(data["variables"][0]["table"][0]) == ["bin"] + list(first.tables["x"].columns)
    assert first.to_json(indent=2) == json.dumps(data, indent=2, ensure_ascii=False)
    assert json.loads(first.to_json(indent=2)) == data
    assert first != _fit(smoothing=1.0)
    assert first.__eq__("spec") is NotImplemented


def test_non_ascii_labels_round_trip():
    frame = pd.DataFrame({"婚姻": ["已婚", "未婚", "已婚", "离异"], "x": [1, 2, 3, 4]})
    spec = fit_spec(frame, [1, 0, 0, 1], bins=2)
    text = spec.to_json()
    assert '"已婚"' in text and '"婚姻"' in text
    for source in (text, text.encode("utf-8")):
        loaded = BinningSpec.from_json(source)
        assert loaded == spec
        assert loaded.tables["婚姻"].index.tolist() == ["已婚", "未婚", "离异"]
    assert_frame_equal(BinningSpec.from_json(text).woe_transform(frame), spec.woe_transform(frame))


@pytest.mark.parametrize("closed", ["right", "left"])
def test_interval_labels_round_trip(closed):
    age = pd.Series([22, 37, 45, 61, 33, 58])
    bands = pd.cut(age, [0, 30, 60, 100], right=closed == "right")
    spec = fit_spec(pd.DataFrame({"band": bands}), [1, 0, 0, 1, 1, 0])
    assert spec.kinds["band"] == "categorical"
    intervals = [
        pd.Interval(0, 30, closed),
        pd.Interval(30, 60, closed),
        pd.Interval(60, 100, closed),
    ]
    loaded = BinningSpec.from_json(spec.to_json())
    assert loaded.tables["band"].index.tolist() == intervals
    assert all(isinstance(label.left, int) for label in loaded.tables["band"].index)
    row = json.loads(spec.to_json())["variables"][0]["table"][0]
    assert row["bin"] == {"interval": [0, 30], "closed": closed}
    new = pd.cut(pd.Series([25, 70]), [0, 30, 60, 100], right=closed == "right")
    encoded = loaded.woe_transform(pd.DataFrame({"band": new}))
    assert_frame_equal(encoded, spec.woe_transform(pd.DataFrame({"band": new})))
    # Counts (non-event, event): (0, 1), (3, 1), (0, 1). Non-event shares after smoothing
    # 0.5 / 4, 3 / 4, 0.5 / 4 and event shares 1 / 3 each, so the outer bands have ln(8 / 3).
    np.testing.assert_allclose(encoded["band"], np.log([8 / 3, 8 / 3]))
    np.testing.assert_allclose(loaded.tables["band"]["woe"], np.log([8 / 3, 4 / 9, 8 / 3]))


def test_newer_format_version_is_rejected():
    data = _fit().to_dict()
    data["format_version"] = 4
    with pytest.raises(ValueError, match="format_version 4 is newer than 3, the newest that kivi"):
        BinningSpec.from_dict(data)
    with pytest.raises(ValueError, match="upgrade kivi"):
        BinningSpec.from_json(json.dumps(data))


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_json_constants_are_rejected(token):
    text = _fit().to_json().replace("3.5", token, 1)
    with pytest.raises(ValueError, match=f"JSON must not contain {token}"):
        BinningSpec.from_json(text)


def _edit(path, value):
    """Return a function that sets a nested entry of the dict of a fitted spec."""

    def edit(data):
        target = data
        for key in path[:-1]:
            target = target[key]
        if value is _DELETE:
            del target[path[-1]]
        else:
            target[path[-1]] = value
        return data

    return edit


_DELETE = object()


@pytest.mark.parametrize(
    "edit,message",
    [
        (lambda data: [data], "data must be a mapping, got list"),
        (_edit(["format"], "other"), "format must be 'kivi.BinningSpec', got 'other'"),
        (_edit(["format_version"], 0), "format_version must be a positive integer, got 0"),
        (_edit(["format_version"], True), "format_version must be a positive integer, got True"),
        (_edit(["format_version"], "1"), "format_version must be a positive integer, got '1'"),
        (_edit(["extra"], 1), r"the specification has unknown keys \['extra'\]"),
        (_edit(["smoothing"], _DELETE), r"the specification lacks \['smoothing'\]"),
        (_edit(["smoothing"], 0), "smoothing must be finite and positive, got 0"),
        (_edit(["kivi_version"], 5), "kivi_version must be a string, got 5"),
        (_edit(["kivi_version"], None), "kivi_version must be a string, got None"),
        (_edit(["variables"], {}), "variables must be a list, got dict"),
        (_edit(["variables"], []), "variables must have an entry for at least one column"),
        (_edit(["variables", 0], 1), "each variable must be a mapping, got int"),
        (_edit(["variables", 0, "name"], 1), "each variable must have a string name, got 1"),
        (_edit(["variables", 1, "name"], "x"), "variables must not repeat a name, got 'x' twice"),
        (_edit(["variables", 0, "kind"], "date"), "kind of column 'x' must be one of"),
        (_edit(["variables", 0, "edges"], _DELETE), r"column 'x' of the specification lacks"),
        (_edit(["variables", 1, "edges"], []), r"column 'c' of the specification has unknown"),
        (_edit(["variables", 0, "edges"], [3.5]), "edges of column 'x' must increase from -inf"),
        (_edit(["variables", 0, "edges"], "inf"), "edges of column 'x' must be a list, got str"),
        (_edit(["variables", 0, "edges", 0], {"float": "nan"}), "edges of column 'x' has an"),
        (_edit(["variables", 0, "special"], [None]), "special codes of column 'x' must be"),
        (_edit(["variables", 0, "unseen"], "zero"), "unseen of column 'x' must be 'raise' or"),
        (_edit(["variables", 0, "table"], []), "table of column 'x' must be a non-empty list"),
        (_edit(["variables", 0, "table", 0, "woe"], _DELETE), "must have the same keys"),
        (_edit(["variables", 0, "table", 0, "woe"], "0"), "must hold numbers, got woe='0'"),
        (_edit(["variables", 0, "table", 0, "woe"], True), "must hold numbers, got woe=True"),
        (_edit(["variables", 0, "table", 0, "bin"], {"x": 1}), "has an invalid value"),
        (_edit(["variables", 0, "table", 0, "bin"], -2), r"neither special codes nor .*\[-2\]"),
        (
            _edit(["variables", 0, "table", 1, "bin"], {"interval": [0, 3.5], "closed": "right"}),
            r"table of column 'x' has the interval .*\[0, 3.5\].*, which does not run between "
            "two adjacent edges",
        ),
        (
            _edit(
                ["variables", 0, "table", 2, "bin"], {"interval": [3.5, 1e300], "closed": "right"}
            ),
            "which does not run between two adjacent edges",
        ),
        (
            _edit(
                ["variables", 0, "table", 2, "bin"],
                {"interval": [3.5, {"float": "inf"}], "closed": "left"},
            ),
            "which does not run between two adjacent edges",
        ),
        (
            _edit(["variables", 0, "table", 2, "bin"], {"interval": [5, 1], "closed": "right"}),
            r"table of column 'x' has an invalid value \{'interval': \[5, 1\]",
        ),
        (
            _edit(["variables", 0, "table", 2, "bin"], {"interval": [None, 1], "closed": "right"}),
            r"table of column 'x' has an invalid value \{'interval': \[None, 1\]",
        ),
        (_edit(["variables", 0, "special"], ["-1"]), "special codes of column 'x' must be non-"),
        (_edit(["variables", 0, "special"], [True]), "special codes of column 'x' must be non-"),
        (_edit(["variables", 1, "table", 1, "bin"], "a"), "table of column 'c' must have one row"),
        (
            _edit(["variables", 1, "table"], [{"bin": "a", "event": 1}]),
            "table of column 'c' must have a woe column",
        ),
    ],
)
def test_from_dict_rejects_invalid_data(edit, message):
    with pytest.raises(ValueError, match=message):
        BinningSpec.from_dict(edit(_fit().to_dict()))


def test_spec_is_immutable():
    spec = _fit()
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.smoothing = 1.0
    with pytest.raises(TypeError):
        spec.kinds["x"] = "categorical"
    with pytest.raises(TypeError):
        spec.unseen["x"] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        spec.edges["x"][1] = 0.0
    # Each access returns a copy, so a copy made writable changes nothing.
    text = spec.to_json()
    edges = spec.edges["x"]
    edges.flags.writeable = True
    edges[1] = 1e9
    np.testing.assert_array_equal(spec.edges["x"], [-INF, 3.5, INF])
    assert spec.edges["x"] is not spec.edges["x"]
    assert spec.cut(FRAME)["x"].cat.categories.tolist()[1] == pd.Interval(-INF, 3.5)
    assert spec.to_dict() == json.loads(text)
    assert BinningSpec.from_json(spec.to_json()) == spec
    table = spec.tables["x"]
    table.loc[:, "woe"] = 99.0
    assert (spec.tables["x"]["woe"] != 99.0).all()
    assert spec.tables["x"] is not spec.tables["x"]
    assert len(spec.tables) == 2 and list(spec.tables) == ["x", "c"]
    # The constructor copies its inputs.
    tables = {"x": _fit().tables["x"], "c": _fit().tables["c"]}
    edges = {"x": np.array([-INF, 3.5, INF])}
    built = BinningSpec(
        kinds={"x": "numeric", "c": "categorical"},
        edges=edges,
        special={"x": [-1]},
        tables=tables,
        unseen={"x": "raise", "c": "raise"},
    )
    tables["x"].loc[:, "woe"] = 0.0
    edges["x"][1] = 0.0
    assert built == spec


def test_fit_does_not_mutate_its_inputs():
    frame, target = FRAME.copy(), TARGET.copy()
    special, bins = {"x": [-1]}, {"x": [-INF, 3.5, INF]}
    weights = np.ones(10)
    spec = fit_spec(frame, target, bins=bins, special=special, weights=weights)
    spec.woe_transform(frame)
    assert_frame_equal(frame, FRAME)
    pd.testing.assert_series_equal(target, TARGET)
    assert special == {"x": [-1]} and bins == {"x": [-INF, 3.5, INF]}
    np.testing.assert_array_equal(weights, np.ones(10))


def test_select_keeps_the_chosen_columns():
    spec = _fit(unseen={"c": 0.0})
    selected = spec.select(["c"])
    assert selected.columns.tolist() == ["c"]
    assert dict(selected.edges) == {} and dict(selected.unseen) == {"c": 0.0}
    assert_frame_equal(selected.tables["c"], spec.tables["c"])
    assert_frame_equal(selected.woe_transform(FRAME), spec.woe_transform(FRAME)[["c"]])
    assert spec.select(pd.Index(["c", "x"])).columns.tolist() == ["c", "x"]
    with pytest.raises(ValueError, match=r"columns must be in the specification, got \['z'\]"):
        spec.select(["z"])
    with pytest.raises(ValueError, match="columns must be a sequence of column names, got str"):
        spec.select("c")
    with pytest.raises(ValueError, match="columns must name at least one column"):
        spec.select([])
    with pytest.raises(ValueError, match=r"columns must not repeat a column, got \['c'\]"):
        spec.select(["c", "c"])


def test_replace_changes_the_unseen_policy():
    spec = _fit()
    lenient = dataclasses.replace(spec, unseen={**spec.unseen, "c": 0.0})
    assert lenient.unseen["c"] == 0.0 and spec.unseen["c"] == "raise"
    assert lenient.woe_transform(FRAME.assign(c="new"))["c"].tolist() == [0.0] * 10
    with pytest.raises(
        ValueError, match=r"unseen must have one entry per column, but has no entry"
    ):
        dataclasses.replace(spec, unseen={"c": 0.0})


def test_pickle_and_copy_round_trip():
    spec = _fit()
    for restored in (pickle.loads(pickle.dumps(spec)), copy.deepcopy(spec), copy.copy(spec)):
        assert restored == spec
        assert_frame_equal(restored.woe_transform(FRAME), spec.woe_transform(FRAME))


def test_repr_names_the_columns():
    assert repr(_fit()) == "BinningSpec(columns=['x', 'c'])"


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"frame": FRAME.to_dict()}, "frame must be a pandas DataFrame, got dict"),
        ({"frame": FRAME[[]]}, "frame must have at least one column to fit"),
        ({"frame": FRAME.set_axis([0, 1], axis=1)}, "column names must be strings, got 0"),
        ({"frame": FRAME.set_axis(["x", "x"], axis=1)}, r"more than one column named \['x'\]"),
        ({"columns": "x"}, "columns must be a sequence of column names, got str"),
        ({"columns": ["z"]}, r"columns must be columns of frame, got \['z'\]"),
        ({"columns": ["x", "x"]}, r"columns must not repeat a column, got \['x'\]"),
        ({"columns": [0]}, "column names must be strings, got 0"),
        ({"target": TARGET[:3]}, "frame and target must have identical indices"),
        ({"target": TARGET.to_numpy()[:3]}, "frame and target must have the same length, got 10"),
        ({"target": TARGET * 0}, "target must contain both 0 and 1, got only 0"),
        ({"target": TARGET.where(TARGET > 0)}, "target must contain only 0 and 1, got nan"),
        ({"target": TARGET.rename("x")}, "columns include the target 'x'"),
        ({"method": "kmeans"}, "method must be one of 'quantile', 'uniform', 'chimerge', 'tree'"),
        ({"method": {"x": "kmeans"}}, "method of column 'x' must be one of"),
        ({"method": {"c": "tree"}}, r"method names categorical columns, .*: \['c'\]"),
        ({"method": {"z": "tree"}}, r"method names columns that are not fitted: \['z'\]"),
        ({"bins": 0}, "bins of column 'x' must be a positive integer or edges, got 0"),
        ({"bins": True}, "bins of column 'x' must be a positive integer or edges, got True"),
        ({"bins": None}, "bins of column 'x' must be a positive integer or edges, got None"),
        ({"bins": [-INF, INF]}, "bins must be an integer or a dict by column"),
        ({"bins": {"x": [0, 1, INF]}}, "edges of column 'x' must increase from -inf to inf"),
        ({"bins": {"x": [-INF, 3, 2, INF]}}, "edges of column 'x' must increase from -inf"),
        ({"bins": {"x": [-INF, INF, INF]}}, "edges of column 'x' must increase from -inf"),
        ({"bins": {"x": ["a", "b"]}}, "edges of column 'x' must be numbers"),
        (
            {"bins": {"x": [-INF, INF]}, "method": {"x": "tree"}},
            "method must not name column 'x', whose edges bins gives",
        ),
        (
            {"bins": {"x": [-INF, INF]}, "options": {"x": {"alpha": 1}}},
            "options of column 'x' must be empty when bins gives its edges",
        ),
        ({"bins": {"c": 3}}, r"bins names categorical columns"),
        ({"special": [-1]}, "special must be a dict by column, got list"),
        (
            {"special": {"x": [np.nan]}},
            "special of column 'x' must be non-missing numbers, got nan",
        ),
        ({"special": {"x": ["-1"]}}, "special of column 'x' must be non-missing numbers, got '-1'"),
        ({"special": {"x": [True]}}, "special of column 'x' must be non-missing numbers, got True"),
        ({"special": {"x": [-1, None]}}, "special of column 'x' must be non-missing numbers"),
        ({"special": {"x": -1}}, "special of column 'x' must be one-dimensional"),
        ({"special": {"x": "-1"}}, "special of column 'x' must be a list of codes"),
        (
            {"options": {"x": {"alpha": 1}}},
            r"bin_edges other than .* \(no options\), got \['alpha'",
        ),
        (
            {"method": "tree", "options": {"x": {"alpha": 1}}},
            r"tree_edges other than .* \(criterion, min_bin_share\), got \['alpha'\]",
        ),
        ({"method": "tree", "options": {"x": {"max_bins": 1}}}, r"got \['max_bins'\]"),
        (
            {"method": "ks", "options": {"x": {"criterion": "gini"}}},
            r"ks_edges other than .* \(min_bin_share\), got \['criterion'\]",
        ),
        (
            {"method": "ks", "options": {"x": {"min_bin_share": 0.6}}},
            "column 'x': min_bin_share must be between 0 and 0.5, got 0.6",
        ),
        ({"method": "monotonic", "options": {"x": {"smoothing": 1}}}, r"got \['smoothing'\]"),
        ({"method": "kmeans"}, "'ks', 'monotonic', 'optimal', got 'kmeans'"),
        (
            {"method": "optimal", "options": {"x": {"smoothing": 1}}},
            r"optimal_edges other than .* \(initial_bins, min_bin_events, min_bin_share, trend\), "
            r"got \['smoothing'\]",
        ),
        (
            {"method": "optimal", "options": {"x": {"trend": "up"}}},
            "column 'x': trend must be one of 'auto', 'increasing', .*, got 'up'",
        ),
        (
            {"method": "optimal", "options": {"x": {"min_bin_events": 5}}},
            "column 'x': min_bin_events must not exceed the events of the fitted values, got 5 "
            "and 4 events",
        ),
        (
            {"method": "chimerge", "options": {"x": {"min_bin_share": 0.6}}},
            "column 'x': min_bin_share must be between 0 and 0.5, got 0.6",
        ),
        ({"method": "tree", "options": {"x": 1}}, "options of column 'x' must be a dict, got int"),
        ({"options": [1]}, "options must be a dict by column, got list"),
        ({"unseen": np.nan}, "unseen must be 'raise' or a finite number, got nan"),
        ({"unseen": "zero"}, "unseen must be 'raise' or a finite number, got 'zero'"),
        ({"unseen": {"c": True}}, "unseen of column 'c' must be 'raise' or a finite number"),
        ({"smoothing": 0}, "smoothing must be finite and positive, got 0"),
        ({"smoothing": True}, "smoothing must be finite and positive, got True"),
        ({"method": "tree", "options": {"x": {"criterion": "x"}}}, "column 'x': criterion must"),
        # Every row with an observed x is an event; only the missing rows are not.
        (
            {"method": "chimerge", "target": TARGET.where(FRAME["x"].isna(), 1)},
            "column 'x': target",
        ),
    ],
)
def test_invalid_fit_arguments(kwargs, message):
    arguments = {"frame": FRAME, "target": TARGET, "bins": 2, **kwargs}
    with pytest.raises(ValueError, match=message):
        fit_spec(arguments.pop("frame"), arguments.pop("target"), **arguments)


def test_columns_that_cannot_be_binned_name_the_column():
    with pytest.raises(ValueError, match="column 'x' has infinite values that are not special"):
        fit_spec(FRAME.assign(x=INF), TARGET)
    dates = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-02-01"] * 2)})
    with pytest.raises(
        ValueError,
        match="column 'when': labels must be strings, integers, floats, booleans or intervals, "
        "got Timestamp",
    ):
        fit_spec(dates, [0, 1, 1, 0])


def test_cut_and_transform_check_the_frame():
    spec = _fit()
    with pytest.raises(ValueError, match="frame must be a pandas DataFrame, got dict"):
        spec.cut({"x": [1]})
    with pytest.raises(ValueError, match=r"frame lacks columns of the specification: \['x'\]"):
        spec.woe_transform(FRAME[["c"]])
    with pytest.raises(ValueError, match=r"frame has more than one column named \['c'\]"):
        spec.cut(pd.concat([FRAME, FRAME[["c"]]], axis=1))
    with pytest.raises(ValueError, match="column 'x' was fitted as numeric but has dtype"):
        spec.woe_transform(FRAME.assign(x="high"))


def test_duplicate_index_is_kept():
    frame = FRAME.set_axis([0] * 10)
    spec = fit_spec(frame, TARGET.to_numpy(), bins=2, special={"x": [-1]})
    encoded = spec.woe_transform(frame)
    assert encoded.index.tolist() == [0] * 10
    np.testing.assert_array_equal(encoded.to_numpy(), _fit().woe_transform(FRAME).to_numpy())


def test_kivi_version_is_recorded_and_kept(monkeypatch):
    spec = _fit()
    data = spec.to_dict()
    data["kivi_version"] = "0.0.1"
    assert BinningSpec.from_dict(data).kivi_version == "0.0.1"
    monkeypatch.setattr(kivi, "__version__", "9.9.9")
    assert _fit().kivi_version == "9.9.9"


def _fields(**changes):
    spec = _fit()
    fields = {
        "kinds": dict(spec.kinds),
        "edges": dict(spec.edges),
        "special": dict(spec.special),
        "tables": dict(spec.tables),
        "unseen": dict(spec.unseen),
    }
    return {**fields, **changes}


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"kinds": {}}, "kinds must be a non-empty mapping"),
        ({"kinds": {0: "numeric", "c": "categorical"}}, "column names must be strings, got 0"),
        ({"kinds": {"x": "date", "c": "categorical"}}, "kind of column 'x' must be one of"),
        ({"edges": [[-INF, INF]]}, "edges must be a mapping, got list"),
        (
            {"edges": {"x": [-INF, INF], "c": [-INF, INF]}},
            r"edges must have one entry per numeric column, but has an entry for \['c'\], which "
            "are not numeric columns",
        ),
        ({"special": {}}, r"special must have an entry for each numeric column, but has no entry"),
        ({"special": [(-1,)]}, "special must be a mapping, got list"),
        (
            {"special": {"x": (-1,), "z": ()}},
            r"special must have entries for columns of the specification only, but has an entry "
            r"for \['z'\]",
        ),
        (
            {"special": {"x": (-1,), "c": [True]}},
            "special codes of column 'c' must be non-missing labels other than booleans, got True",
        ),
        (
            {"special": {"x": (-1,), "c": "a"}},
            "special codes of column 'c' must be a list of codes, got 'a'",
        ),
        ({"missing": ["x"]}, "missing must be a mapping, got list"),
        (
            {"missing": {"z": 1}},
            r"missing must have entries for columns of the specification only, but has an entry "
            r"for \['z'\]",
        ),
        ({"missing": {"x": None}}, "missing of column 'x' must not be missing; give a value"),
        ({"missing": {"x": "a"}}, "missing of column 'x' must be a number, got 'a'"),
        ({"missing": {"x": INF}}, "missing of column 'x' must be finite or a special code"),
        ({"missing": {"c": "z"}}, "missing of column 'c' must be a label of its table, got 'z'"),
        (
            {"missing": {"c": "a"}},
            "table of column 'c' has a group of missing values, but missing puts them in the "
            "group 'a'",
        ),
        (
            {"missing": {"x": 2}},
            r"table of column 'x' has a group of missing values, but missing puts them in the "
            r"group Interval\(-inf, 3.5",
        ),
        (
            {"tables": {"x": _fit().tables["x"], "c": [1]}},
            "table of column 'c' must be a DataFrame",
        ),
        (
            {
                "tables": {
                    "x": _fit().tables["x"],
                    "c": _fit().tables["c"].rename(columns={"iv": 1}),
                }
            },
            "table of column 'c' must have string column names other than 'bin'",
        ),
        (
            {"tables": {"x": _fit().tables["x"], "c": _fit().tables["c"].assign(woe=INF)}},
            "table of column 'c' must hold finite numbers, but column 'woe' does not",
        ),
        (
            {"tables": {"x": _fit().tables["x"], "c": _fit().tables["c"].assign(event="1")}},
            "table of column 'c' must hold finite numbers, but column 'event' does not",
        ),
        (
            {
                "tables": {
                    "x": _fit().tables["x"],
                    "c": pd.DataFrame(
                        {"woe": [0.0]},
                        index=[pd.Interval(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"))],
                    ),
                }
            },
            "labels of the table of column 'c' must be strings, integers, floats, booleans or "
            "intervals, got Timestamp",
        ),
        ({"smoothing": -1.0}, "smoothing must be finite and positive, got -1.0"),
        ({"kivi_version": 5}, "kivi_version must be a string, got 5"),
    ],
)
def test_constructor_validates_its_fields(changes, message):
    with pytest.raises(ValueError, match=message):
        BinningSpec(**_fields(**changes))


def test_constructor_accepts_a_series_of_woe_values_as_table():
    tables = {"x": _fit().tables["x"], "c": _fit().tables["c"]["woe"].to_frame()}
    spec = BinningSpec(**_fields(tables=tables))
    assert spec.tables["c"].columns.tolist() == ["woe"]
    np.testing.assert_allclose(spec.woe_transform(FRAME)["c"], _fit().woe_transform(FRAME)["c"])
    assert repr(spec.tables) == "<tables of ['x', 'c']>"
    data = spec.to_dict()
    data["variables"][1]["table"] = [1]
    with pytest.raises(ValueError, match="must have a mapping with a bin for each group"):
        BinningSpec.from_dict(data)


def test_numeric_columns_with_strings_are_rejected(bank, bank_spec):
    _, monitoring = bank
    for pdays in (monitoring["pdays"].astype(str), monitoring["pdays"].astype("string")):
        for method in (bank_spec.cut, bank_spec.woe_transform):
            with pytest.raises(
                ValueError,
                match="column 'pdays' was fitted as numeric but has dtype .*; convert it with "
                "pandas.to_numeric so that its special codes are matched",
            ):
                method(monitoring.assign(pdays=pdays))
    # A column that is entirely missing has nothing to misread.
    spec = _fit(unseen={"x": 0.0})
    empty = FRAME.assign(x=pd.Series([None] * 10, dtype=object))
    assert spec.cut(empty)["x"].isna().all()
    np.testing.assert_array_equal(spec.woe_transform(empty)["x"], np.zeros(10))
    # As numbers, the code -1 still gets its own WOE.
    numbers = monitoring.assign(pdays=pd.to_numeric(monitoring["pdays"].astype(str)))
    assert_frame_equal(bank_spec.woe_transform(numbers), bank_spec.woe_transform(monitoring))


@pytest.mark.parametrize("value", [-INF, INF])
def test_infinite_values_must_be_special_codes(value):
    frame = FRAME.assign(x=[value, value, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan, 9.0])
    for bins in ({"x": [-INF, 4, INF]}, 2):
        with pytest.raises(
            ValueError,
            match="column 'x' has infinite values that are not special codes; pass infinite codes",
        ):
            fit_spec(frame, TARGET, bins=bins)
    spec = fit_spec(frame, TARGET, bins={"x": [-INF, 4, INF]}, special={"x": [value]})
    table = spec.tables["x"]
    assert table.index[0] == value
    # Two infinite codes, three values up to 4 and four above, one missing value.
    np.testing.assert_array_equal(table["total"], [2, 3, 4, 1])
    encoded = spec.woe_transform(frame)["x"]
    np.testing.assert_array_equal(encoded[:2], np.repeat(table["woe"].iloc[0], 2))
    assert BinningSpec.from_json(spec.to_json()) == spec


def test_json_writes_numeric_intervals_by_their_exact_edges(bank, bank_spec):
    _, monitoring = bank
    edges = bank_spec.edges["balance"]
    assert edges[2] == 125.70000000000016
    labels = bank_spec.tables["balance"].index
    # pandas.cut rounds the label for display; the file keeps the exact edge.
    assert labels[1] == pd.Interval(68.75, 125.7)
    balance = next(v for v in bank_spec.to_dict()["variables"] if v["name"] == "balance")
    assert balance["table"][1]["bin"] == {
        "interval": [68.75, 125.70000000000016],
        "closed": "right",
    }
    for row, left, right in zip(balance["table"], edges[:-1], edges[1:], strict=True):
        assert row["bin"]["interval"] == [_json_number(left), _json_number(right)]
    loaded = BinningSpec.from_json(bank_spec.to_json())
    assert loaded.tables["balance"].index.tolist() == labels.tolist()
    assert_frame_equal(loaded.woe_transform(monitoring), bank_spec.woe_transform(monitoring))


def _json_number(value):
    return {"float": "inf" if value > 0 else "-inf"} if np.isinf(value) else float(value)


def test_json_maps_rows_to_edges_when_intervals_are_empty():
    spec = _fit(bins={"x": [-INF, 0, 3.5, INF]})
    rows = json.loads(spec.to_json())["variables"][0]["table"]
    # (-inf, 0] has no development observations and so no row.
    assert [row["bin"] for row in rows] == [
        -1,
        {"interval": [0.0, 3.5], "closed": "right"},
        {"interval": [3.5, {"float": "inf"}], "closed": "right"},
        None,
    ]
    loaded = BinningSpec.from_json(spec.to_json())
    assert loaded == spec
    assert loaded.tables["x"].index.tolist()[1] == pd.Interval(0, 3.5)


def test_object_columns_of_numbers_warn():
    frame = pd.DataFrame(
        {
            "rate": pd.Series([0.1, 0.2, 0.1, 0.3], dtype=object),
            "code": pd.Series([1, 2, None, 2], dtype=object),
            "text": ["a", "b", "a", "b"],
            "mixed": pd.Series([1, "1", 1, "1"], dtype=object),
        }
    )
    with pytest.warns(UserWarning) as caught:
        spec = fit_spec(frame, [1, 0, 0, 1])
    assert [str(warning.message) for warning in caught] == [
        f"column {name!r} has dtype object but holds only numbers, so each distinct value is a "
        "group; convert it with pandas.to_numeric to bin it, or to the category dtype to keep the "
        "labels"
        for name in ("rate", "code")
    ]
    assert all(warning.filename == __file__ for warning in caught)
    assert set(spec.kinds.values()) == {"categorical"}
    assert spec.tables["rate"].index.tolist() == [0.1, 0.2, 0.3]
    # The category dtype keeps numbers as labels without a warning.
    spec = fit_spec(frame.astype({"rate": "category"})[["rate"]], [1, 0, 0, 1])
    assert spec.kinds["rate"] == "categorical"


def test_mappings_compare_and_convert():
    spec, other = _fit(), _fit(smoothing=1.0)
    assert spec.tables == _fit().tables
    assert spec.tables != other.tables
    assert spec.tables == {"x": _fit().tables["x"], "c": _fit().tables["c"]}
    assert spec.tables != {"x": _fit().tables["x"]}
    assert spec.edges == {"x": [-INF, 3.5, INF]}
    assert spec.edges != {"x": [-INF, 3.0, INF]}
    assert spec.edges != {"x": ["a"]}
    assert spec.kinds == {"x": "numeric", "c": "categorical"}
    assert spec.special == {"x": (-1,)}
    assert spec.unseen == {"x": "raise", "c": "raise"}
    assert spec.kinds != ["x", "c"]
    assert repr(spec.kinds) == "{'x': 'numeric', 'c': 'categorical'}"
    assert repr(spec.tables) == "<tables of ['x', 'c']>"
    with pytest.raises(TypeError):
        hash(spec.kinds)
    fields = dataclasses.asdict(spec)
    assert list(fields) == [
        "kinds",
        "edges",
        "special",
        "tables",
        "unseen",
        "smoothing",
        "kivi_version",
        "groups",
        "missing",
    ]
    assert fields["kinds"] == spec.kinds and fields["tables"] == spec.tables


def test_json_text_is_computed_once():
    spec = _fit()
    assert spec.to_json() is spec.to_json()
    assert spec.to_json(indent=2) is not spec.to_json(indent=2)
    assert hash(spec) == hash(spec.to_json())
    replaced = dataclasses.replace(spec, kivi_version="0.0.1")
    assert replaced != spec and '"kivi_version": "0.0.1"' in replaced.to_json()
    assert dataclasses.replace(replaced, kivi_version=spec.kivi_version) == spec


@pytest.mark.parametrize("text", [Path("spec.json"), 1, None, {"format": "kivi.BinningSpec"}])
def test_from_json_needs_text(text):
    with pytest.raises(
        ValueError, match=f"text must be JSON text as a str or bytes, got {type(text).__name__}"
    ):
        BinningSpec.from_json(text)
    assert BinningSpec.from_json(bytearray(_fit().to_json(), "utf-8")) == _fit()


SUMMARY_COLUMNS = [
    "kind",
    "bins",
    "iv",
    "trend",
    "min_bin_share",
    "min_bin_events",
    "missing_share",
    "special_share",
]


def test_summary_matches_hand_calculation():
    # x: (-inf, 3.5] holds 1, 2, 3 with (non-event, event) (2, 1), (3.5, inf] holds 4, 5, 6
    # with (1, 2), the code -1 has (1, 1) and the missing values (1, 1); every share is 0.1
    # per row. c: a (2, 2), b (3, 1), c (0, 1) and missing (0, 1).
    summary = _fit().summary()
    assert summary.columns.tolist() == SUMMARY_COLUMNS
    assert summary.index.tolist() == ["x", "c"] and summary.index.name == "variable"
    assert summary["kind"].tolist() == ["numeric", "categorical"]
    assert summary["bins"].tolist() == [4, 4] and summary["bins"].dtype == np.int64
    assert summary["trend"].tolist() == ["increasing", None]
    # The WOE of x is -ln 2 and ln 2 in the intervals and 0 in the other two groups.
    assert summary.loc["x", "iv"] == pytest.approx(0.4 * np.log(2), rel=1e-12)
    np.testing.assert_allclose(
        summary[["min_bin_share", "min_bin_events", "missing_share", "special_share"]],
        [[0.3, 1, 0.2, 0.2], [0.1, 0, 0.1, np.nan]],
        rtol=1e-12,
    )
    for column in ["iv", *SUMMARY_COLUMNS[4:]]:
        assert summary[column].dtype == np.float64


def test_summary_leaves_missing_and_special_groups_out_of_the_smallest_bin():
    # Both intervals have (2, 2); the code -1 and the missing value each have one non-event.
    frame = pd.DataFrame({"x": [1.0, 2, 3, 4, 5, 6, 7, 8, -1, np.nan]})
    spec = fit_spec(frame, [0, 1, 0, 1, 0, 1, 0, 1, 0, 0], bins=2, special={"x": [-1]})
    assert spec.tables["x"]["event"].tolist() == [0, 2, 2, 0]
    summary = spec.summary()
    np.testing.assert_allclose(
        summary.loc["x", SUMMARY_COLUMNS[4:]].astype(float), [0.4, 2, 0.1, 0.1]
    )


def test_summary_iv_and_trend_are_those_of_the_tables(bank_spec):
    summary = bank_spec.summary()
    assert summary.index.tolist() == bank_spec.columns.tolist()
    iv = pd.Series({column: table["iv"].sum() for column, table in bank_spec.tables.items()})
    np.testing.assert_array_equal(summary["iv"], iv)
    assert summary["bins"].tolist() == [len(table) for table in bank_spec.tables.values()]
    for column, kind in bank_spec.kinds.items():
        table = bank_spec.tables[column]
        expected = woe_trend(table) if kind == "numeric" else None
        assert summary.loc[column, "trend"] == expected
    assert summary.loc["pdays", "special_share"] == bank_spec.tables["pdays"].loc[-1, "total_share"]
    assert (summary["missing_share"] == 0).all()
    categorical = summary["kind"] == "categorical"
    assert summary.loc[categorical, "special_share"].isna().all()
    assert (summary.loc[~categorical, "special_share"] >= 0).all()


def test_summary_leaves_the_special_codes_of_categorical_columns_out(bank):
    development, _ = bank
    spec = fit_spec(
        development,
        development["target"],
        columns=["job"],
        method={"job": "chimerge"},
        special={"job": ["unknown"]},
        options={"job": {"alpha": None}},
    )
    table = spec.tables["job"]
    summary = spec.summary()
    # The code "unknown" has 25 rows with 4 events; the smallest fitted group has 209 rows.
    assert table.loc["unknown", ["total", "event"]].tolist() == [25, 4]
    assert table["total"].drop("unknown").min() == 209
    assert summary.loc["job", "min_bin_share"] == 209 / 3000
    assert summary.loc["job", "min_bin_events"] == min(
        table[["event", "non_event"]].drop("unknown").min(axis=1)
    )
    assert summary.loc["job", "special_share"] == 25 / 3000


def test_summary_of_the_bank_categories_with_unknown_as_a_special_code():
    # The example of section 1 of the 1.12 plan, on the whole bank data.
    data = load_bank()
    columns = ["job", "education", "contact"]
    spec = fit_spec(
        data,
        data["target"],
        columns=columns,
        method=dict.fromkeys(columns, "rare"),
        special=dict.fromkeys(columns, ["unknown"]),
    )
    summary = spec.summary()
    # job: "unknown" has 38 of the 4521 rows and 7 events. Without it, the smallest group is
    # "retired" with 230 rows, and "services" has the fewest events, 38.
    job = spec.tables["job"]
    assert job.loc["unknown", ["total", "event"]].tolist() == [38, 7]
    assert job.loc["retired", "total"] == 230 and job.loc["services", "event"] == 38
    assert summary.loc["job", "min_bin_share"] == 230 / 4521
    assert round(summary.loc["job", "min_bin_share"], 4) == 0.0509
    assert summary.loc["job", "min_bin_events"] == 38
    assert summary.loc["job", "special_share"] == 38 / 4521
    # contact: "unknown" holds 1324 rows, 29.3% of the data.
    assert summary.loc["contact", "special_share"] == 1324 / 4521
    assert round(summary.loc["contact", "special_share"], 3) == 0.293
    assert summary.loc["education", "special_share"] == (
        spec.tables["education"].loc["unknown", "total"] / 4521
    )
    # kivi 1.11 fitted the same groups but did not record the codes, as in this specification,
    # whose "unknown" groups count as ordinary ones.
    unrecorded = dataclasses.replace(spec, special={})
    assert unrecorded.format_version == 2
    assert unrecorded.summary()["special_share"].isna().all()
    assert unrecorded.summary().loc["job", "min_bin_share"] == 38 / 4521
    assert round(unrecorded.summary().loc["job", "min_bin_share"], 4) == 0.0084
    assert unrecorded.summary().loc["job", "min_bin_events"] == 7


def test_summary_without_bins_apart_from_missing_and_special_values():
    frame = pd.DataFrame({"x": [-1.0, -1.0, np.nan, -1.0], "c": [None] * 4})
    with pytest.warns(UserWarning, match="column 'x' has no values to fit"):
        spec = fit_spec(frame, [0, 1, 1, 0], special={"x": [-1]})
    summary = spec.summary()
    assert summary["bins"].tolist() == [2, 1]
    assert summary["trend"].tolist() == [None, None]
    assert summary[["min_bin_share", "min_bin_events"]].isna().all().all()
    np.testing.assert_allclose(summary["missing_share"], [0.25, 1])
    np.testing.assert_allclose(summary["special_share"], [0.75, np.nan])


def test_summary_reads_the_intervals_in_the_order_of_the_edges():
    spec = _fit()
    reordered = spec.tables["x"].iloc[[3, 2, 0, 1]]
    edited = dataclasses.replace(spec, tables={**spec.tables, "x": reordered})
    assert woe_trend(edited.tables["x"]) == "decreasing"
    assert_frame_equal(edited.summary(), spec.summary())


def test_summary_counts_weights():
    weights = pd.Series([1, 2, 0, 3, 1, 1, 2, 1, 1, 2])
    rows = FRAME.index.repeat(weights)
    weighted = _fit(weights=weights).summary()
    repeated = fit_spec(
        FRAME.loc[rows].reset_index(drop=True),
        TARGET.loc[rows].reset_index(drop=True),
        bins=2,
        special={"x": [-1]},
    ).summary()
    assert_frame_equal(weighted, repeated, check_exact=False, rtol=1e-12)
    # The weights sum to 14. x has the edge 4: (4, inf] holds 5 and 6, two events of weight 1;
    # the code -1 has the weights 2 and 1 and the missing values 1 and 2.
    np.testing.assert_allclose(
        weighted.loc["x", SUMMARY_COLUMNS[4:]].astype(float), [2 / 14, 0, 3 / 14, 3 / 14]
    )


def test_summary_needs_the_columns_of_woe_table():
    tables = {"x": _fit().tables["x"], "c": _fit().tables["c"][["woe", "total_share"]]}
    spec = BinningSpec(**_fields(tables=tables))
    with pytest.raises(
        ValueError,
        match=r"table of column 'c' lacks the woe_table columns \['non_event', 'event', 'iv'\], "
        "which summary reads",
    ):
        spec.summary()


def test_summary_gives_float_information_values_for_tables_set_by_hand():
    tables = {name: table.assign(iv=1) for name, table in _fit().tables.items()}
    summary = BinningSpec(**_fields(tables=tables)).summary()
    assert summary["iv"].dtype == np.float64
    assert summary["iv"].tolist() == [4.0, 4.0]


def test_summary_leaves_the_specification_unchanged():
    spec = _fit()
    text = spec.to_json()
    summary = spec.summary()
    summary.loc["x", "iv"] = 0.0
    assert spec.to_json() == text and spec.summary().loc["x", "iv"] > 0


# The first fit of the refit tests, and the new settings of the column fitted again.
REFIT_BASE = {
    "columns": ["age", "balance", "pdays", "job", "housing"],
    "method": {"balance": "monotonic", "pdays": "tree", "job": "chimerge"},
    "bins": {"balance": 4},
    "special": {"pdays": [-1], "job": ["unknown"], "housing": ["unknown"]},
    "missing": {"balance": 0, "job": "unknown"},
    "options": {"job": {"alpha": None}},
}


def _refit_settings(column, development, weights):
    """Arguments of a single fit with the new settings of `column`, and of its refit."""
    full = {key: copy.deepcopy(value) for key, value in REFIT_BASE.items()}
    if column == "age":
        full["bins"]["age"] = [-INF, 30, 45, 60, INF]
    elif column == "balance":
        full["method"]["balance"], full["bins"]["balance"] = "optimal", 3
    else:
        first = fit_spec(development, development["target"], weights=weights, **REFIT_BASE)
        grouping = first.groups["job"]
        # The housemaids join the group of blue-collar workers.
        full["groups"] = {"job": {**grouping, "housemaid": "blue-collar"}}
        del full["method"]["job"], full["options"]["job"]
    refit = {"columns": [column]}
    for key, value in full.items():
        if key != "columns" and column in value:
            refit[key] = {column: value[column]}
    return full, refit


@pytest.mark.parametrize("column", ["age", "balance", "job"])
@pytest.mark.parametrize("weighted", [False, True])
def test_a_refitted_column_equals_a_single_fit(bank, column, weighted):
    development, _ = bank
    # Missing values of balance and job, which missing puts in the groups of 0 and "unknown".
    development = development.assign(
        balance=development["balance"].mask(development.index % 40 == 0),
        job=development["job"].mask(development.index % 30 == 1),
    )
    target = development["target"]
    weights = np.random.default_rng(7).integers(0, 4, len(development)) if weighted else None
    full, refit = _refit_settings(column, development, weights)
    spec = fit_spec(development, target, weights=weights, **REFIT_BASE)
    replaced = spec.replace_columns(fit_spec(development, target, weights=weights, **refit))
    expected = fit_spec(development, target, weights=weights, **full)
    assert replaced.columns.tolist() == REFIT_BASE["columns"]
    position = REFIT_BASE["columns"].index(column)
    assert replaced.to_dict()["variables"][position] != spec.to_dict()["variables"][position]
    data, expected_data = replaced.to_dict(), expected.to_dict()
    del data["kivi_version"], expected_data["kivi_version"]
    assert data == expected_data
    assert data["format_version"] == 3
    # The missing values joined other groups, so neither table has a missing group.
    for name in ("balance", "job"):
        assert not pd.isna(replaced.tables[name].index).any()


def test_replace_columns_keeps_the_other_columns_in_place():
    spec = _fit(unseen={"c": 0.0})
    other = fit_spec(
        FRAME, TARGET, columns=["x"], bins={"x": [-INF, 2.5, INF]}, special={"x": [-1]}
    )
    replaced = spec.replace_columns(other)
    assert replaced.columns.tolist() == ["x", "c"]
    np.testing.assert_array_equal(replaced.edges["x"], [-INF, 2.5, INF])
    assert_frame_equal(replaced.tables["x"], other.tables["x"])
    assert_frame_equal(replaced.tables["c"], spec.tables["c"])
    assert dict(replaced.unseen) == {"x": "raise", "c": 0.0}
    assert BinningSpec.from_json(replaced.to_json()) == replaced
    # Replacing a column with itself gives the same specification.
    assert spec.replace_columns(spec.select(["c"])) == spec
    assert spec.replace_columns(spec) == spec


def test_replace_columns_may_change_the_kind_of_a_column():
    spec = _fit()
    codes = FRAME.assign(x=FRAME["x"].astype("category"))
    other = fit_spec(codes, TARGET, columns=["x"], unseen=0.0)
    replaced = spec.replace_columns(other)
    assert dict(replaced.kinds) == {"x": "categorical", "c": "categorical"}
    assert dict(replaced.edges) == {} and dict(replaced.special) == {}
    assert_frame_equal(
        replaced.woe_transform(codes),
        other.woe_transform(codes).join(spec.woe_transform(FRAME)[["c"]]),
    )


def test_replace_columns_takes_the_version_of_the_other_specification():
    spec = _fit()
    other = dataclasses.replace(fit_spec(FRAME, TARGET, columns=["c"]), kivi_version="0.7.0")
    assert spec.kivi_version == kivi.__version__ != "0.7.0"
    assert spec.replace_columns(other).kivi_version == "0.7.0"
    assert other.replace_columns(other).kivi_version == "0.7.0"


def test_replace_columns_follows_the_format_version_of_the_groupings():
    plain = _fit()
    grouped = fit_spec(
        FRAME, TARGET, columns=["c"], method={"c": "rare"}, options={"c": {"min_share": 0.2}}
    )
    assert plain.format_version == 1
    with_groups = plain.replace_columns(grouped)
    assert with_groups.format_version == 2
    assert with_groups.groups["c"] == {"a": "a", "b": "b", "c": "other"}
    assert with_groups.replace_columns(plain.select(["c"])) == plain


@pytest.mark.parametrize(
    "other,message",
    [
        (lambda: _fit().to_dict(), "other must be a BinningSpec, got dict"),
        (
            lambda: fit_spec(FRAME.assign(z=FRAME["x"]), TARGET, columns=["z", "c"]),
            r"other must have only columns of the specification, got \['z'\]",
        ),
        (
            lambda: fit_spec(FRAME, TARGET, columns=["c"], smoothing=1),
            r"other must have the smoothing of the specification, 0\.5, got 1\.0; fit it with "
            "the same smoothing",
        ),
    ],
)
def test_replace_columns_rejects_other_specifications(other, message):
    spec = _fit()
    with pytest.raises(ValueError, match=message):
        spec.replace_columns(other())


# Format 3 (kivi 1.12): special codes of categorical columns and the group of missing values.


def test_special_codes_of_an_ungrouped_column_are_recorded_and_change_no_group():
    spec = _fit(special={"x": [-1], "c": ["c", "z"]})
    plain = _fit()
    assert dict(spec.special) == {"x": (-1,), "c": ("c", "z")}
    assert_frame_equal(spec.tables["c"], plain.tables["c"])
    assert_frame_equal(spec.cut(FRAME), plain.cut(FRAME))
    assert_frame_equal(spec.woe_transform(FRAME), plain.woe_transform(FRAME))
    assert spec.format_version == 3 and plain.format_version == 1
    entry = spec.to_dict()["variables"][1]
    assert list(entry) == ["name", "kind", "special", "unseen", "table"]
    assert entry["special"] == ["c", "z"]
    # c: the code c (0, 1) has the share 0.1, a (2, 2) and b (3, 1) 0.4 each, and the missing
    # value (0, 1) 0.1. The code that the sample lacks has no row.
    np.testing.assert_allclose(
        spec.summary().loc["c", SUMMARY_COLUMNS[4:]].astype(float), [0.4, 1, 0.1, 0.1]
    )
    absent = _fit(special={"x": [-1], "c": ["z"]})
    np.testing.assert_allclose(
        absent.summary().loc["c", SUMMARY_COLUMNS[4:]].astype(float), [0.1, 0, 0.1, 0]
    )


def test_categorical_columns_without_codes_keep_the_special_of_earlier_releases():
    spec = _fit(special={"x": [-1], "c": []})
    assert dict(spec.special) == {"x": (-1,)} and spec.format_version == 1
    assert spec == _fit()
    # The constructor drops an empty entry of a categorical column too.
    assert BinningSpec(**_fields(special={"x": (-1,), "c": ()})) == _fit()


def test_special_codes_of_an_ungrouped_column_must_not_match_booleans():
    frame = FRAME.assign(c=[True, False] * 5)
    with pytest.raises(
        ValueError,
        match="^column 'c': special must not match booleans, got 1, which equals the value True$",
    ):
        fit_spec(frame, TARGET, columns=["c"], special={"c": [1]})
    assert fit_spec(frame, TARGET, columns=["c"], special={"c": ["unknown"]}).special == {
        "c": ("unknown",)
    }


def test_missing_values_join_the_group_of_a_number():
    spec = _fit(missing={"x": 2})
    plain = _fit()
    # The edges are fitted without the missing values, as without missing.
    np.testing.assert_array_equal(spec.edges["x"], plain.edges["x"])
    # The table is that of the column with its missing values replaced by 2: (-inf, 3.5] holds
    # (2, 1) and the two missing values (1, 1).
    expected = woe_table(cut(FRAME["x"].fillna(2), plain.edges["x"], special=[-1]), TARGET)
    table = spec.tables["x"]
    assert table.columns.equals(expected.columns)
    np.testing.assert_array_equal(table.to_numpy(), expected.to_numpy())
    assert table.index.tolist() == [-1, pd.Interval(-INF, 3.5), pd.Interval(3.5, INF)]
    assert table[["non_event", "event"]].to_numpy().tolist() == [[1, 1], [3, 2], [1, 2]]
    np.testing.assert_allclose(table["woe"], [0, np.log(2 / 3), np.log(2)], rtol=1e-12, atol=0)
    assert_frame_equal(spec.tables["c"], plain.tables["c"])
    # cut and woe_transform put the missing values in the same group.
    groups = spec.cut(FRAME)["x"]
    assert groups.cat.categories.equals(plain.cut(FRAME)["x"].cat.categories)
    assert groups.iloc[8] == groups.iloc[9] == pd.Interval(-INF, 3.5)
    assert groups.drop([8, 9]).equals(plain.cut(FRAME)["x"].drop([8, 9]))
    encoded = spec.woe_transform(FRAME)["x"]
    assert encoded.iloc[8] == encoded.iloc[9] == table["woe"].iloc[1] == encoded.iloc[0]
    # The column has no missing group, and the missing values count in their group's min_*.
    np.testing.assert_allclose(
        spec.summary().loc["x", SUMMARY_COLUMNS[4:]].astype(float), [0.3, 1, 0, 0.2]
    )
    assert spec.summary().loc["x", "bins"] == 3


def test_missing_values_may_join_a_special_code():
    spec = _fit(missing={"x": -1})
    # The code -1 has (1, 1), and so do the missing values.
    assert spec.tables["x"].loc[-1, ["non_event", "event"]].tolist() == [2, 2]
    assert spec.cut(FRAME)["x"].iloc[8] == -1
    np.testing.assert_allclose(
        spec.summary().loc["x", SUMMARY_COLUMNS[4:]].astype(float), [0.3, 1, 0, 0.4]
    )
    infinite = fit_spec(
        FRAME.assign(x=FRAME["x"].replace(-1.0, -INF)),
        TARGET,
        bins=2,
        special={"x": [-INF]},
        missing={"x": -INF},
    )
    assert infinite.tables["x"].loc[-INF, "total"] == 4


def test_missing_values_of_later_samples_join_the_group_when_development_had_none():
    frame = FRAME.dropna()
    target = TARGET[frame.index]
    spec = fit_spec(frame, target, bins=2, special={"x": [-1]}, missing={"x": 5, "c": "a"})
    plain = fit_spec(frame, target, bins=2, special={"x": [-1]})
    for column in ("x", "c"):
        assert_frame_equal(spec.tables[column], plain.tables[column])
    new = pd.DataFrame({"x": [np.nan, 1.0], "c": [None, "b"]})
    with pytest.raises(ValueError, match="column 'x': 1 group"):
        plain.woe_transform(new)
    assert spec.cut(new).iloc[0].tolist() == [pd.Interval(3.5, INF), "a"]
    filled = pd.DataFrame({"x": [5.0, 1.0], "c": ["a", "b"]})
    assert_frame_equal(spec.woe_transform(new), spec.woe_transform(filled))


def test_the_table_of_an_ungrouped_column_is_that_of_the_filled_labels():
    values = pd.Series([None, "a", "b", "a", "b", None])
    target = [1, 0, 0, 1, 1, 0]
    spec = fit_spec(pd.DataFrame({"c": values}), target, missing={"c": "b"})
    expected = woe_table(values.fillna("b"), target)
    # The labels are in the order of the filled column, which first has "b".
    assert spec.tables["c"].index.tolist() == ["b", "a"]
    np.testing.assert_array_equal(spec.tables["c"].to_numpy(), expected.to_numpy())


def test_missing_values_of_an_ungrouped_column_take_the_label_in_any_dtype():
    spec = fit_spec(FRAME[["c"]], TARGET, missing={"c": "b"})
    plain = fit_spec(FRAME[["c"]], TARGET)
    woe = spec.tables["c"]["woe"]
    for dtype in ("object", "string", "category"):
        new = pd.DataFrame({"c": pd.Series(["a", None], dtype=dtype)})
        groups = spec.cut(new)["c"]
        assert groups.tolist() == ["a", "b"]
        assert spec.woe_transform(new)["c"].tolist() == [woe["a"], woe["b"]]
        if dtype != "category":
            # The dtype that cut gives the column without missing.
            assert groups.dtype == plain.cut(new)["c"].dtype
    # A column without values is read as float64, which cannot hold the label.
    empty = pd.DataFrame({"c": [np.nan, np.nan]})
    assert empty["c"].dtype == np.float64
    assert spec.cut(empty)["c"].tolist() == ["b", "b"]
    assert spec.woe_transform(empty)["c"].tolist() == [woe["b"], woe["b"]]
    # A categorical sample whose categories lack the label gets it as a new category.
    groups = spec.cut(pd.DataFrame({"c": pd.Categorical(["a", None], categories=["a"])}))["c"]
    assert groups.cat.categories.tolist() == ["a", "b"] and groups.tolist() == ["a", "b"]
    # Rows without missing values are left as they are.
    assert spec.cut(pd.DataFrame({"c": ["a"]}))["c"].tolist() == ["a"]
    # A label that does not fit the dtype makes the column object labels.
    mixed = fit_spec(pd.DataFrame({"c": ["a", 1, None, "a"]}), [0, 1, 1, 0], missing={"c": 1})
    groups = mixed.cut(pd.DataFrame({"c": pd.Series(["a", None], dtype="string")}))["c"]
    assert groups.dtype == object and groups.tolist() == ["a", 1]


def test_missing_values_take_the_label_of_the_table():
    # True == 1, so 1 names the group True, and the table, its JSON and cut keep True.
    frame = pd.DataFrame({"b": [None, True, False, True, False, None] * 20})
    spec = fit_spec(frame, [0, 1] * 60, missing={"b": 1})
    assert [type(label) for label in spec.tables["b"].index] == [bool, bool]
    assert spec.tables["b"].index.tolist() == [True, False]
    assert json.loads(spec.to_json())["variables"][0]["table"][0]["bin"] is True
    groups = spec.cut(pd.DataFrame({"b": [None, False]}))["b"].tolist()
    assert groups == [True, False]
    assert all(isinstance(label, (bool, np.bool_)) for label in groups)
    assert spec.missing["b"] == 1 and type(spec.missing["b"]) is int
    # A float value names a group with an integer label.
    mixed = pd.DataFrame({"c": ["a", 1, None, 2] * 5})
    spec = fit_spec(mixed, [0, 1, 1, 0] * 5, missing={"c": 1.0})
    assert [type(label) for label in spec.tables["c"].index] == [str, int, int]
    groups = spec.cut(pd.DataFrame({"c": [None, "a"]}))["c"].tolist()
    assert groups == [1, "a"] and type(groups[0]) is int


def test_the_merged_table_uses_the_smoothing():
    spec = _fit(missing={"c": "c"}, smoothing=1.0)
    expected = woe_table(FRAME["c"].fillna("c"), TARGET, smoothing=1.0)
    np.testing.assert_array_equal(spec.tables["c"].to_numpy(), expected.to_numpy())
    # c holds (0, 2): its zero non-event count becomes 1, so the non-event shares are
    # 2 / 6, 3 / 6 and 1 / 6, and the event shares 2 / 5, 1 / 5 and 2 / 5.
    assert spec.tables["c"].loc["c", "woe"] == pytest.approx(np.log(12 / 5), rel=1e-12)


def test_missing_values_round_trip_with_infinite_and_interval_values():
    infinite = fit_spec(
        FRAME.assign(x=FRAME["x"].replace(-1.0, -INF)),
        TARGET,
        bins=2,
        special={"x": [-INF]},
        missing={"x": -INF},
    )
    assert infinite.to_dict()["variables"][0]["missing"] == {"float": "-inf"}
    loaded = BinningSpec.from_json(infinite.to_json())
    assert loaded == infinite and loaded.missing["x"] == -INF
    bands = pd.cut(pd.Series([22, 37, 45, 61, 33, 58, None]), [0, 30, 60, 100])
    spec = fit_spec(
        pd.DataFrame({"band": bands}), [1, 0, 0, 1, 1, 0, 1], missing={"band": pd.Interval(30, 60)}
    )
    entry = spec.to_dict()["variables"][0]
    assert entry["missing"] == {"interval": [30, 60], "closed": "right"}
    loaded = BinningSpec.from_json(spec.to_json())
    assert loaded == spec and loaded.missing["band"] == pd.Interval(30, 60)
    new = pd.DataFrame({"band": pd.cut(pd.Series([None, 40]), [0, 30, 60, 100])})
    assert loaded.cut(new)["band"].tolist() == [pd.Interval(30, 60), pd.Interval(30, 60)]
    assert_frame_equal(loaded.woe_transform(new), spec.woe_transform(new))


def test_the_constructor_rejects_special_codes_that_match_booleans():
    frame = FRAME.assign(c=[True, False] * 5)
    message = "^column 'c': special must not match booleans, got 1, which equals the value True$"
    spec = fit_spec(frame, TARGET, columns=["c"])
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(spec, special={"c": [1]})
    data = spec.to_dict()
    data["format_version"] = 3
    data["variables"][0]["special"] = [1]
    with pytest.raises(ValueError, match=message):
        BinningSpec.from_dict(data)
    # A grouped column is checked against the categories of its grouping.
    grouped = fit_spec(frame, TARGET, columns=["c"], groups={"c": {True: "yes", False: "no"}})
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(grouped, special={"c": [1]})
    data = grouped.to_dict()
    data["format_version"] = 3
    data["variables"][0]["special"] = [1]
    with pytest.raises(ValueError, match=message):
        BinningSpec.from_dict(data)


def test_missing_with_integer_weights_repeats_rows():
    weights = pd.Series([1, 2, 0, 3, 1, 1, 2, 1, 1, 2])
    rows = FRAME.index.repeat(weights)
    arguments = {"bins": 2, "special": {"x": [-1], "c": ["c"]}, "missing": {"x": 2, "c": "b"}}
    weighted = fit_spec(FRAME, TARGET, weights=weights, **arguments)
    repeated = fit_spec(
        FRAME.loc[rows].reset_index(drop=True), TARGET.loc[rows].reset_index(drop=True), **arguments
    )
    np.testing.assert_array_equal(weighted.edges["x"], repeated.edges["x"])
    for column in ("x", "c"):
        # Weighted counts are floats.
        assert_frame_equal(
            weighted.tables[column],
            repeated.tables[column],
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
        )
    assert_frame_equal(weighted.summary(), repeated.summary(), check_exact=False, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"missing": ["x"]}, "^missing must be a dict by column, got list$"),
        ({"missing": {"z": 1}}, r"^missing names columns that are not fitted: \['z'\]$"),
        (
            {"missing": {"x": np.nan}},
            "^missing of column 'x' must not be missing; give a value of the group that takes "
            "the missing values, got nan$",
        ),
        ({"missing": {"c": None}}, "^missing of column 'c' must not be missing; .*, got None$"),
        ({"missing": {"x": "1"}}, "^missing of column 'x' must be a number, got '1'$"),
        ({"missing": {"x": True}}, "^missing of column 'x' must be a number, got True$"),
        (
            {"missing": {"x": -INF}},
            "^missing of column 'x' must be finite or a special code of the column, got -inf$",
        ),
        (
            {"missing": {"c": pd.Timestamp("2024-01-01")}},
            "^missing of column 'c' must be strings, integers, floats, booleans or intervals",
        ),
        ({"missing": {"c": "z"}}, "^missing of column 'c' must be a label of its table, got 'z'$"),
        # Only zero-weight rows have the label "c".
        (
            {"missing": {"c": "c"}, "weights": [1, 1, 1, 1, 1, 1, 0, 1, 1, 1]},
            "^missing of column 'c' must be a label of its table, got 'c'$",
        ),
        (
            {"missing": {"x": -5}, "bins": {"x": [-INF, 0, 10, INF]}},
            r"^missing of column 'x' is -5, whose group Interval\(-inf, 0.0, closed='right'\) is "
            "not in the table of the column$",
        ),
    ],
)
def test_invalid_missing(kwargs, message):
    arguments = {"bins": 2, "special": {"x": [-1]}, **kwargs}
    with pytest.raises(ValueError, match=message):
        fit_spec(FRAME, TARGET, **arguments)


def test_missing_none_gives_the_specification_of_earlier_releases(bank, bank_spec):
    development, _ = bank
    assert dict(bank_spec.missing) == {}
    assert bank_spec.format_version == 1
    data = bank_spec.to_dict()
    assert all("missing" not in entry for entry in data["variables"])
    again = fit_spec(
        development.drop(columns="target"),
        development["target"],
        method={
            "balance": "monotonic",
            "duration": "chimerge",
            "pdays": "tree",
            "campaign": "tree",
            "previous": "tree",
            "day": "uniform",
        },
        bins={"age": [-INF, 25, 35, 45, 55, 65, INF]},
        special={"pdays": [-1]},
        options={"duration": {"alpha": None}},
        missing=None,
    )
    assert again == bank_spec


def _format_3():
    return _fit(special={"x": [-1], "c": ["c"]}, missing={"x": 2, "c": "b"}, unseen={"c": 0.0})


def test_format_3_reads_the_special_codes_of_a_categorical_column():
    data = _fit().to_dict()
    data["variables"][1]["special"] = ["c"]
    data["format_version"] = 3
    assert BinningSpec.from_dict(data) == _fit(special={"x": [-1], "c": ["c"]})


def test_format_3_round_trips_through_json():
    spec = _format_3()
    data = spec.to_dict()
    assert data["format_version"] == 3
    numeric, categorical = data["variables"]
    assert list(numeric) == ["name", "kind", "edges", "special", "missing", "unseen", "table"]
    assert list(categorical) == ["name", "kind", "special", "missing", "unseen", "table"]
    assert numeric["missing"] == 2 and categorical["missing"] == "b"
    assert categorical["special"] == ["c"]
    text = spec.to_json(indent=2)
    loaded = BinningSpec.from_json(text)
    assert loaded == spec and loaded.to_json(indent=2) == text
    assert dict(loaded.missing) == {"x": 2, "c": "b"} and type(loaded.missing["x"]) is int
    assert dict(loaded.special) == {"x": (-1,), "c": ("c",)}
    assert_frame_equal(loaded.summary(), spec.summary())
    new = pd.DataFrame({"x": [np.nan, 4.0, -1.0], "c": [None, "d", "c"]})
    assert_frame_equal(loaded.cut(new), spec.cut(new))
    assert_frame_equal(loaded.woe_transform(new), spec.woe_transform(new))
    assert_frame_equal(loaded.woe_transform(FRAME), spec.woe_transform(FRAME))
    assert pickle.loads(pickle.dumps(spec)) == spec and copy.deepcopy(spec) == spec
    # A float value keeps its type.
    floated = _fit(missing={"x": 2.0})
    assert floated.to_dict()["variables"][0]["missing"] == 2.0
    assert type(BinningSpec.from_json(floated.to_json()).missing["x"]) is float


@pytest.mark.parametrize("key,value", [("special", ["c"]), ("missing", "b")])
def test_earlier_format_versions_cannot_hold_the_keys_of_format_3(key, value):
    data = _fit().to_dict()
    data["variables"][1][key] = value
    for version in (1, 2):
        data["format_version"] = version
        with pytest.raises(
            ValueError, match=rf"^column 'c' of the specification has unknown keys \['{key}'\]$"
        ):
            BinningSpec.from_dict(data)
    data = _fit().to_dict()
    data["variables"][0]["missing"] = 2
    data["format_version"] = 2
    with pytest.raises(ValueError, match=r"column 'x' of the specification has unknown keys"):
        BinningSpec.from_dict(data)


@pytest.mark.parametrize(
    "edit,message",
    [
        (_edit(["variables", 0, "missing"], None), "^missing of column 'x' must not be missing"),
        (
            _edit(["variables", 0, "missing"], {"x": 1}),
            r"^missing of column 'x' has an invalid value \{'x': 1\}$",
        ),
        (_edit(["variables", 0, "missing"], "2"), "^missing of column 'x' must be a number"),
        (
            _edit(["variables", 1, "missing"], "z"),
            "^missing of column 'c' must be a label of its table, got 'z'$",
        ),
        (
            _edit(["variables", 1, "special"], [None]),
            "^special codes of column 'c' must be non-missing labels other than booleans",
        ),
        (
            _edit(["variables", 1, "special"], "c"),
            "^special codes of column 'c' must be a list, got str$",
        ),
    ],
)
def test_from_dict_rejects_invalid_format_3_data(edit, message):
    with pytest.raises(ValueError, match=message):
        BinningSpec.from_dict(edit(_format_3().to_dict()))


def test_select_and_replace_columns_carry_special_codes_and_missing():
    spec = _format_3()
    assert dict(spec.select(["c"]).special) == {"c": ("c",)}
    assert dict(spec.select(["c"]).missing) == {"c": "b"}
    assert dict(spec.select(["x"]).missing) == {"x": 2}
    assert spec.select(["x"]).format_version == 3
    plain = _fit(unseen={"c": 0.0})
    replaced = plain.replace_columns(spec.select(["c"]))
    assert dict(replaced.special) == {"x": (-1,), "c": ("c",)}
    assert dict(replaced.missing) == {"c": "b"}
    assert plain.replace_columns(spec) == spec
    back = spec.replace_columns(plain)
    assert back == plain and back.format_version == 1


def test_a_scorecard_on_a_format_3_binning_round_trips(bank):
    development, monitoring = bank
    gaps = development.assign(balance=development["balance"].mask(development.index % 50 == 0))
    binning = fit_spec(
        gaps,
        gaps["target"],
        columns=["balance", "job", "contact"],
        method={"job": "rare"},
        special={"job": ["unknown"], "contact": ["unknown"]},
        missing={"balance": 0},
    )
    assert binning.format_version == 3
    card = ScorecardSpec.from_model(
        binning,
        {"balance": 0.9, "job": 0.8, "contact": 1.1},
        -2.0,
        pdo=20,
        base_score=600,
        base_odds=50,
    )
    text = card.to_json()
    assert json.loads(text)["format_version"] == 1
    assert json.loads(text)["binning"]["format_version"] == 3
    loaded = ScorecardSpec.from_json(text)
    assert loaded == card and loaded.to_json() == text
    assert loaded.binning == binning
    sample = monitoring.assign(balance=monitoring["balance"].mask(monitoring.index % 7 == 0))
    assert sample["balance"].isna().sum() > 0
    assert_series_equal(loaded.score(sample), card.score(sample))
    # A missing balance scores as a balance of 0.
    filled = sample.assign(balance=sample["balance"].fillna(0))
    assert_series_equal(card.score(sample), card.score(filled))
