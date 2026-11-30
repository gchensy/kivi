"""Grouping the adjacent levels of an ordered categorical with ordinal_groups."""

import itertools
import math
import re

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from kivi.binning import (
    chimerge_groups,
    cut,
    group_categories,
    optimal_edges,
    ordinal_groups,
)
from kivi.datasets import load_bank
from kivi.spec import fit_spec
from kivi.woe import woe_table

TRENDS = ("auto", "increasing", "decreasing", "u_shaped", "inverted_u", "any")
TIE = 1e-10


def ordinal(rows, levels=None):
    """Ordered levels and targets from (level, non_event count, event count) triples."""
    values, target = [], []
    for value, non_event, event in rows:
        values += [value] * (non_event + event)
        target += [0] * non_event + [1] * event
    levels = levels or list(dict.fromkeys(value for value, _, _ in rows))
    return pd.Series(pd.Categorical(values, categories=levels, ordered=True)), pd.Series(target)


def runs(groups, levels):
    """The groups of a grouping as lists of positions among `levels`, in order of first level."""
    members = {}
    for position, level in enumerate(levels):
        if level in groups:
            members.setdefault(groups[level], []).append(position)
    return list(members.values())


def adjacent(groups, levels):
    return all(run == list(range(run[0], run[-1] + 1)) for run in runs(groups, levels))


def steps(values, groups, target):
    """Sign of each step of the WOE from one group to the next, in the order of the levels."""
    return np.sign(np.diff(woe_table(group_categories(values, groups), target)["woe"])).tolist()


@pytest.fixture(scope="module")
def reference():
    return load_bank().iloc[:3000]


# The docstring example: event rates 0.3, 0.2, 0.05 and 0.15, and no row of 10y+.
LEVELS = ["<1y", "1-3y", "3-5y", "5-10y", "10y+"]
VALUES, TARGET = ordinal(
    [("<1y", 14, 6), ("1-3y", 16, 4), ("3-5y", 19, 1), ("5-10y", 17, 3)], LEVELS
)


def test_groups_match_hand_calculation():
    # Shares of the 14 events and 66 non-events: (6/14, 14/66), (4/14, 16/66), (1/14, 19/66)
    # and (3/14, 17/66). A decreasing WOE must join 3-5y and 5-10y, whose rates rise.
    expected = {
        "<1y": "<1y",
        "1-3y": "1-3y",
        "3-5y": "3-5y, 5-10y, 10y+",
        "5-10y": "3-5y, 5-10y, 10y+",
        "10y+": "3-5y, 5-10y, 10y+",
    }
    assert ordinal_groups(VALUES, TARGET) == expected
    assert ordinal_groups(VALUES, TARGET, trend="decreasing") == expected
    table = woe_table(group_categories(VALUES, expected), TARGET)
    assert table["event"].tolist() == [6, 4, 4]
    assert table["non_event"].tolist() == [14, 16, 36]
    iv = sum(
        (e / 14 - n / 66) * math.log((e / 14) / (n / 66)) for n, e in [(14, 6), (16, 4), (36, 4)]
    )
    assert table["iv"].sum() == pytest.approx(iv, rel=1e-14)
    # Without a trend each observed level keeps a group, and 10y+ joins 5-10y.
    assert list(dict.fromkeys(ordinal_groups(VALUES, TARGET, trend="any").values())) == [
        "<1y",
        "1-3y",
        "3-5y",
        "5-10y, 10y+",
    ]
    # Two groups: the best cut of a decreasing WOE is after 1-3y.
    assert list(dict.fromkeys(ordinal_groups(VALUES, TARGET, max_groups=2).values())) == [
        "<1y, 1-3y",
        "3-5y, 5-10y, 10y+",
    ]
    # An increasing WOE can only join everything; "auto" keeps the decreasing fit.
    one = ordinal_groups(VALUES, TARGET, trend="increasing")
    assert set(one.values()) == {"<1y, 1-3y, 3-5y, 5-10y, 10y+"}


def test_chimerge_groups_join_levels_that_are_not_neighbours():
    # Sorted by WOE, 3-5y comes first, so ChiMerge joins 5-10y with the youngest levels.
    by_rate = chimerge_groups(VALUES, TARGET, max_groups=2, alpha=None)
    assert by_rate["5-10y"] == "5-10y, 1-3y, <1y"
    assert not adjacent(by_rate, LEVELS)
    assert adjacent(ordinal_groups(VALUES, TARGET, max_groups=2), LEVELS)


def test_the_result_lists_every_category_in_order():
    groups = ordinal_groups(VALUES, TARGET, trend="any")
    assert list(groups) == LEVELS
    # A pandas.Categorical gives the same grouping as a Series.
    assert ordinal_groups(VALUES.array, TARGET.to_numpy(), trend="any") == groups
    assert ordinal_groups(pd.Categorical(VALUES), TARGET.tolist(), trend="any") == groups


def test_unobserved_levels_join_the_nearest_fitted_level_before_them():
    levels = ["a", "b", "c", "d", "e", "f", "g"]
    # Only b, d and f are observed: a comes first, c after b, e after d and g after f.
    values, target = ordinal([("b", 8, 2), ("d", 5, 5), ("f", 2, 8)], levels)
    groups = ordinal_groups(values, target, min_group_share=0, trend="any")
    assert groups == {
        "a": "a, b, c",
        "b": "a, b, c",
        "c": "a, b, c",
        "d": "d, e",
        "e": "d, e",
        "f": "f, g",
        "g": "f, g",
    }
    # Every category is mapped, so a later sample needs no unseen.
    later = pd.Series(pd.Categorical(levels, categories=levels, ordered=True))
    assert group_categories(later, groups).tolist() == [groups[level] for level in levels]
    # A level whose rows all have zero weight is not fitted either.
    weights = np.where(values == "d", 0.0, 1.0)
    weighted = ordinal_groups(values, target, min_group_share=0, trend="any", weights=weights)
    assert list(dict.fromkeys(weighted.values())) == ["a, b, c, d, e", "f, g"]


def test_a_single_fitted_level_makes_one_group():
    levels = ["low", "mid", "high"]
    values, target = ordinal([("mid", 3, 2)], levels)
    assert ordinal_groups(values, target) == {
        "low": "low, mid, high",
        "mid": "low, mid, high",
        "high": "low, mid, high",
    }
    values, target = ordinal([("low", 3, 2)], ["low"])
    assert ordinal_groups(values, target) == {"low": "low"}


def test_labels_of_more_than_five_levels_are_shortened():
    levels = [f"L{i}" for i in range(8)]
    values, target = ordinal([(level, 5, 5) for level in levels])
    groups = ordinal_groups(values, target)
    assert set(groups.values()) == {"L0, L1, L2, L3, ... (+4)"}
    # Numbers are joined as text, and a group of one level keeps the number.
    values, target = ordinal([(1, 9, 1), (2, 9, 1), (3, 1, 9)])
    assert ordinal_groups(values, target, min_group_share=0) == {1: "1, 2", 2: "1, 2", 3: 3}


def test_constraints_hold_for_every_group():
    # Rates 0.1, 0.4, 0.7 and 0.9 with 10 rows each.
    values, target = ordinal([("a", 9, 1), ("b", 6, 4), ("c", 3, 7), ("d", 1, 9)])
    assert len(set(ordinal_groups(values, target, min_group_share=0).values())) == 4
    # 30% of 40 rows is 12, so no level can be a group alone.
    groups = ordinal_groups(values, target, min_group_share=0.3)
    assert list(dict.fromkeys(groups.values())) == ["a, b", "c, d"]
    # A share of exactly min_group_share qualifies: 10 of 40 rows is 25%.
    assert len(set(ordinal_groups(values, target, min_group_share=0.25).values())) == 4
    # a holds a single event and d a single non-event.
    groups = ordinal_groups(values, target, min_group_share=0, min_group_events=2)
    assert list(dict.fromkeys(groups.values())) == ["a, b", "c, d"]
    assert len(set(ordinal_groups(values, target, max_groups=3).values())) == 3
    assert len(set(ordinal_groups(values, target, max_groups=1).values())) == 1


def test_ties_go_to_fewer_groups_then_to_the_earliest_cut():
    # The rates 1/4, 1/2 and 3/4 cut after a or after b give the same IV by symmetry.
    values, target = ordinal([("a", 3, 1), ("b", 2, 2), ("c", 1, 3)])
    for trend in ("auto", "increasing", "any"):
        groups = ordinal_groups(values, target, max_groups=2, min_group_share=0, trend=trend)
        assert list(dict.fromkeys(groups.values())) == ["a", "b, c"]
    # Proportional neighbours have the same WOE, so splitting them adds nothing.
    values, target = ordinal([("a", 2, 1), ("b", 4, 2), ("c", 1, 2), ("d", 2, 4)])
    groups = ordinal_groups(values, target, min_group_share=0, trend="any")
    assert list(dict.fromkeys(groups.values())) == ["a, b", "c, d"]
    # A target unrelated to the levels gives a single group.
    values, target = ordinal([("a", 2, 2), ("b", 3, 3), ("c", 1, 1)])
    for trend in TRENDS:
        assert len(set(ordinal_groups(values, target, trend=trend).values())) == 1


def test_trends_shape_the_woe():
    # A U: rates 0.5, 0.2, 0.2 and 0.5.
    values, target = ordinal([("a", 5, 5), ("b", 8, 2), ("c", 8, 2), ("d", 5, 5)])
    u_shape = ordinal_groups(values, target, min_group_share=0, trend="u_shaped")
    assert list(dict.fromkeys(u_shape.values())) == ["a", "b, c", "d"]
    assert steps(values, u_shape, target) == [-1, 1]
    assert ordinal_groups(values, target, min_group_share=0, trend="any") == u_shape
    peak = ordinal_groups(values, 1 - target, min_group_share=0, trend="inverted_u")
    assert peak == u_shape
    # A monotonic trend cuts the U once; both halves tie and the earlier cut wins.
    for trend in ("auto", "increasing", "decreasing"):
        groups = ordinal_groups(values, target, min_group_share=0, trend=trend)
        assert len(set(groups.values())) == 2
    increasing = ordinal_groups(values, target, min_group_share=0, trend="increasing")
    decreasing = ordinal_groups(values, target, min_group_share=0, trend="decreasing")
    assert list(dict.fromkeys(increasing.values())) == ["a, b, c", "d"]
    assert list(dict.fromkeys(decreasing.values())) == ["a", "b, c, d"]
    # "auto" prefers increasing on the tie.
    assert ordinal_groups(values, target, min_group_share=0) == increasing


def grouping_from_cuts(categories, fitted, cuts, special):
    """The dict of a grouping from the fitted category positions and the cuts among them."""
    group_of_fitted = np.searchsorted(np.asarray(cuts, dtype=int), np.arange(len(fitted)), "right")
    members = [[] for _ in range(len(cuts) + 1)]
    for position, category in enumerate(categories):
        if category in special:
            continue
        before = [i for i, level in enumerate(fitted) if level <= position]
        members[group_of_fitted[before[-1]] if before else 0].append(category)
    groups = {code: code for code in special}
    for names in members:
        if len(names) == 1:
            label = names[0]
        elif len(names) <= 5:
            label = ", ".join(map(str, names))
        else:
            label = ", ".join(map(str, names[:4])) + f", ... (+{len(names) - 4})"
        groups.update((name, label) for name in names)
    return groups


def exhaustive_groups(
    values, target, *, max_groups, min_group_share, min_group_events, trend, special, weights
):
    """The grouping of ordinal_groups, by trying every split of the fitted levels into runs."""
    if trend == "auto":
        fits = [
            exhaustive_groups(
                values,
                target,
                max_groups=max_groups,
                min_group_share=min_group_share,
                min_group_events=min_group_events,
                trend=shape,
                special=special,
                weights=weights,
            )
            for shape in ("increasing", "decreasing")
        ]
        largest = max(fits[0][1], fits[1][1])
        return fits[0] if fits[0][1] >= largest - max(TIE * largest, TIE**2) else fits[1]
    categories = list(values.cat.categories)
    codes = values.cat.codes.to_numpy()
    mass = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    keep = (codes >= 0) & (mass > 0) & ~values.isin(special).to_numpy()
    events = np.bincount(codes[keep], weights=(mass * target)[keep], minlength=len(categories))
    totals = np.bincount(codes[keep], weights=mass[keep], minlength=len(categories))
    fitted = [i for i in range(len(categories)) if totals[i] > 0]
    counts = np.c_[totals - events, events][fitted]
    total = counts.sum(axis=0)
    found = []
    for size in range(min(max_groups, len(fitted))):
        for cuts in itertools.combinations(range(1, len(fitted)), size):
            bounds = [0, *cuts, len(fitted)]
            groups = np.array([counts[a:b].sum(axis=0) for a, b in itertools.pairwise(bounds)])
            if (groups.sum(axis=1) < min_group_share * total.sum() * (1 - TIE)).any():
                continue
            if (groups < min_group_events * (1 - TIE)).any():
                continue
            event, non_event = groups[:, 1] / total[1], groups[:, 0] / total[0]
            woe = np.log(event / non_event)
            change = np.diff(woe)
            scale = np.maximum(np.maximum(np.abs(woe[:-1]), np.abs(woe[1:])), 1)
            steps = "".join(
                "+" if step > 0 else "-" if step < 0 else "="
                for step in np.where(np.abs(change) > TIE * scale, np.sign(change), 0)
            )
            allowed = {
                "increasing": r"\+*",
                "decreasing": r"-*",
                "u_shaped": r"-*\+*",
                "inverted_u": r"\+*-*",
                "any": r"[-+=]*",
            }[trend]
            if re.fullmatch(allowed, steps):
                found.append((((event - non_event) * woe).sum(), cuts))
    best = max(iv for iv, _ in found)
    floor = best - max(TIE * best, TIE**2)
    cuts = min((len(cuts), cuts) for iv, cuts in found if iv >= floor)[1]
    return grouping_from_cuts(categories, fitted, cuts, special), best


def random_ordinal(rng, size):
    """Ordered levels with a random quadratic logit, some levels never drawn."""
    count = int(rng.integers(2, 8))
    categories = [f"v{i}" for i in range(count)]
    drawn = rng.integers(0, count, size)
    scaled = (drawn - drawn.mean()) / 3
    shape = rng.normal(size=3)
    logit = shape[0] + shape[1] * scaled + shape[2] * scaled**2
    target = (rng.random(size) < 1 / (1 + np.exp(-logit))).astype(int)
    if rng.random() < 0.3:
        categories.insert(int(rng.integers(0, count + 1)), "never")
    labels = np.array(categories, dtype=object)[[categories.index(f"v{i}") for i in drawn]]
    values = pd.Series(pd.Categorical(labels, categories=categories, ordered=True))
    return values, pd.Series(target)


@pytest.mark.parametrize("weighting", ["none", "integer", "fractional"])
def test_matches_an_exhaustive_search(weighting):
    rng = np.random.default_rng({"none": 10, "integer": 11, "fractional": 12}[weighting])
    checked = 0
    for _ in range(60):
        size = int(rng.integers(20, 80))
        values, target = random_ordinal(rng, size)
        weights = {
            "none": None,
            "integer": rng.integers(0, 4, size),
            "fractional": rng.random(size) * 3,
        }[weighting]
        special = ["v1"] if rng.random() < 0.3 else []
        mass = np.ones(size) if weights is None else weights
        fitted = ~values.isin(special).to_numpy()
        if min((mass * target)[fitted].sum(), (mass * (1 - target))[fitted].sum()) < 2:
            continue
        options = {
            "max_groups": int(rng.integers(1, 6)),
            "min_group_share": float(rng.choice([0, 0.05, 0.1, 0.2])),
            "min_group_events": float(rng.choice([0.5, 1, 2])),
        }
        for trend in TRENDS:
            expected, _ = exhaustive_groups(
                values, target, trend=trend, special=special, weights=weights, **options
            )
            actual = ordinal_groups(
                values, target, trend=trend, special=special or None, weights=weights, **options
            )
            assert actual == expected
            assert list(actual.items()) == list(expected.items())
            checked += 1
    assert checked >= 250


@pytest.mark.parametrize("trend", TRENDS)
def test_matches_optimal_edges_on_the_codes(reference, trend):
    # Age bands are an ordered categorical of intervals. With one initial bin per band,
    # optimal_edges on the band numbers fits the same groups.
    bands = pd.cut(reference["age"], [-np.inf, 25, 30, 35, 40, 45, 50, 55, 60, np.inf])
    target = reference["target"]
    options = {"max_groups": 4, "min_group_share": 0.03, "min_group_events": 5, "trend": trend}
    groups = ordinal_groups(bands, target, **options)
    codes = bands.cat.codes
    edges = optimal_edges(
        codes,
        target,
        initial_bins=9,
        max_bins=4,
        min_bin_share=0.03,
        min_bin_events=5,
        trend=trend,
    )
    by_edges = pd.cut(np.arange(9), edges, labels=False)
    by_groups = pd.factorize(pd.Series([groups[band] for band in bands.cat.categories]))[0]
    np.testing.assert_array_equal(by_groups, by_edges)
    assert adjacent(groups, list(bands.cat.categories))
    table = woe_table(group_categories(bands, groups), target)
    assert table["total"].min() >= 0.03 * len(bands)
    assert min(table["event"].min(), table["non_event"].min()) >= 5


@pytest.mark.parametrize("trend", ["auto", "u_shaped", "any"])
def test_integer_weights_match_repeated_rows(trend):
    rng = np.random.default_rng(3)
    levels = [f"band {i:02d}" for i in range(15)]
    drawn = rng.integers(0, 15, 300)
    target = (rng.random(300) < 0.1 + 0.05 * np.abs(drawn - 7) / 7).astype(int)
    weights = rng.integers(1, 5, 300)
    values = pd.Categorical.from_codes(drawn, levels, ordered=True)
    options = {"trend": trend, "max_groups": 6, "min_group_share": 0.03, "min_group_events": 5}
    weighted = ordinal_groups(values, target, weights=weights, **options)
    repeated = ordinal_groups(
        values[np.repeat(np.arange(300), weights)], np.repeat(target, weights), **options
    )
    assert weighted == repeated
    assert len(set(weighted.values())) >= 2
    # min_group_share and min_group_events are measured in weight.
    table = woe_table(group_categories(values, weighted), target, weights=weights)
    assert table["total"].min() >= 0.03 * weights.sum()
    assert table["event"].min() >= 5


def test_special_codes_are_groups_of_their_own():
    levels = ["low", "mid", "high", "unknown"]
    values, target = ordinal(
        [("low", 9, 1), ("mid", 6, 4), ("high", 2, 8), ("unknown", 1, 1)], levels
    )
    groups = ordinal_groups(values, target, special=["unknown", "n/a"], min_group_share=0)
    # The codes come first, in the order given, then the levels; n/a is not a category.
    assert list(groups.items()) == [
        ("unknown", "unknown"),
        ("n/a", "n/a"),
        ("low", "low"),
        ("mid", "mid"),
        ("high", "high"),
    ]
    # Without special, unknown is fitted as the highest level and joins high.
    assert ordinal_groups(values, target, min_group_share=0)["unknown"] == "high, unknown"
    # The share counts the fitted levels only: 10 of 30 rows, not of 32.
    shared = ordinal_groups(values, target, special=["unknown"], min_group_share=1 / 3)
    assert len(set(shared.values())) == 4
    # A code between the levels is skipped when unobserved levels join a group.
    levels = ["low", "unknown", "mid", "high"]
    values, target = ordinal([("low", 9, 1), ("high", 2, 8)], levels)
    groups = ordinal_groups(values, target, special=["unknown"], min_group_share=0)
    assert groups == {"unknown": "unknown", "low": "low, mid", "mid": "low, mid", "high": "high"}


def test_missing_values_are_left_out():
    values, target = ordinal([("a", 9, 1), ("b", 6, 4), ("c", 3, 7)])
    with_missing = pd.Series(pd.Categorical([*values, None, None], dtype=values.dtype))
    groups = ordinal_groups(with_missing, pd.Series([*target, 1, 1]), min_group_share=0)
    assert groups == ordinal_groups(values, target, min_group_share=0)
    assert all(not pd.isna(key) for key in groups)


def test_inputs_are_not_mutated():
    values, target = VALUES.copy(), TARGET.copy()
    weights = pd.Series(np.ones(len(values)))
    ordinal_groups(values, target, weights=weights, special=["10y+"])
    pd.testing.assert_series_equal(values, VALUES)
    pd.testing.assert_series_equal(target, TARGET)
    assert (weights == 1).all()


def test_fit_spec_takes_the_grouping():
    levels = ["a", "b", "c", "d", "e"]
    values, target = ordinal([("a", 9, 1), ("b", 7, 3), ("d", 4, 6), ("e", 1, 9)], levels)
    groups = ordinal_groups(values, target, min_group_share=0, max_groups=3)
    assert list(dict.fromkeys(groups.values())) == ["a", "b, c, d", "e"]
    frame = pd.DataFrame({"tenure": values})
    spec = fit_spec(frame, target, groups={"tenure": groups})
    assert spec.groups["tenure"] == groups
    expected = woe_table(group_categories(values, groups), target)
    # The specification keeps the groups as an object index.
    assert spec.tables["tenure"].index.tolist() == expected.index.tolist()
    assert_frame_equal(
        spec.tables["tenure"].reset_index(drop=True), expected.reset_index(drop=True)
    )
    # The level c, absent from the development sample, has a group and a WOE.
    later = pd.DataFrame({"tenure": pd.Categorical(["c", "e"], dtype=values.dtype)})
    assert spec.cut(later)["tenure"].tolist() == ["b, c, d", "e"]
    encoded = spec.woe_transform(later)["tenure"]
    assert encoded.tolist() == expected.loc[["b, c, d", "e"], "woe"].tolist()
    # A refit from JSON gives the same specification.
    assert type(spec).from_json(spec.to_json()) == spec


LEVELS_8 = ["<1y", "1-2y", "2-3y", "3-5y", "5-7y", "7-10y", "10-15y", "15y+"]
SHARES_8 = [0.10, 0.12, 0.12, 0.16, 0.14, 0.14, 0.12, 0.10]
RATES_8 = np.array([0.16, 0.14, 0.12, 0.10, 0.085, 0.075, 0.065, 0.06])


def test_chimerge_splits_ordered_levels_that_ordinal_groups_keeps_together():
    # The simulation of the 1.12 plan: 8 levels of employment length, 3000 rows, and an event
    # rate that falls with every level. Sorted by WOE, noise can make ChiMerge join levels
    # that are not neighbours; ordinal_groups never does.
    rng = np.random.default_rng(0)
    split = 0
    for _ in range(200):
        level = rng.choice(8, size=3000, p=SHARES_8)
        target = pd.Series((rng.random(3000) < RATES_8[level]).astype(int))
        values = pd.Series(pd.Categorical.from_codes(level, LEVELS_8, ordered=True))
        split += not adjacent(chimerge_groups(values, target), LEVELS_8)
        groups = ordinal_groups(values, target)
        assert adjacent(groups, LEVELS_8)
        assert set(steps(values, groups, target)) <= {-1}
    assert split == 51


def test_the_example_of_the_guide():
    rng = np.random.default_rng(11)
    level = rng.choice(8, size=3000, p=SHARES_8)
    target = pd.Series((rng.random(3000) < RATES_8[level]).astype(int))
    values = pd.Series(pd.Categorical.from_codes(level, LEVELS_8, ordered=True))
    by_rate = chimerge_groups(values, target)
    assert by_rate["15y+"] == "15y+, 5-7y, 3-5y"
    groups = ordinal_groups(values, target)
    assert list(dict.fromkeys(groups.values())) == [
        "<1y, 1-2y",
        "2-3y",
        "3-5y",
        "5-7y",
        "7-10y, 10-15y, 15y+",
    ]


def test_cut_codes_put_missing_values_into_the_first_level():
    # The workaround that ordinal_groups replaces: optimal_edges on cat.codes groups a
    # missing value with the first level, because cat.codes codes it as -1.
    values = pd.Series(pd.Categorical(["b", None], categories=["a", "b"], ordered=True))
    assert values.cat.codes.tolist() == [1, -1]
    edges = np.array([-np.inf, 0.0, np.inf])
    assert cut(values.cat.codes, edges).cat.codes.tolist() == [1, 0]


def test_code_edges_put_an_unobserved_level_into_the_next_group():
    # Between the groups (a, b) and (d), the level c has no rows. ordinal_groups puts it with
    # b, the level before it; edges fitted on the codes put its code 2 above the edge at 1,
    # with d, because the bins are closed on the right.
    values = pd.Categorical(
        ["a"] * 10 + ["b"] * 10 + ["d"] * 10, categories=list("abcd"), ordered=True
    )
    target = [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5 + [1] + [0] * 9
    groups = ordinal_groups(values, target, min_group_share=0)
    assert groups == {"a": "a, b, c", "b": "a, b, c", "c": "a, b, c", "d": "d"}
    edges = optimal_edges(pd.Series(values.codes), target, min_bin_share=0)
    np.testing.assert_equal(edges, [-np.inf, 1, np.inf])
    assert pd.cut([0, 1, 2, 3], edges, labels=False).tolist() == [0, 0, 1, 1]


def heavier_last_level(heavier):
    """Weighted rows whose two monotonic fits differ in IV by about 1e-13 times `heavier`.

    a and c have the event rate 0.1 and b a rate a little above, so an increasing WOE cuts
    after a and a decreasing one after b, each with an information value of about 7e-14.
    c weighs ``1 + heavier`` times as much as a, which favours the decreasing cut.
    """
    values = pd.Categorical(list("aabbcc"), categories=list("abc"), ordered=True)
    weights = [900, 100, 900 - 1e-4, 100 + 1e-4, 900 * (1 + heavier), 100 * (1 + heavier)]
    return values, np.array([0, 1, 0, 1, 0, 1]), np.array(weights)


def test_auto_ties_information_values_within_an_absolute_1e_20():
    values, target, weights = heavier_last_level(1e-8)
    options = {"weights": weights, "min_group_share": 0}
    increasing = ordinal_groups(values, target, trend="increasing", **options)
    decreasing = ordinal_groups(values, target, trend="decreasing", **options)
    assert list(dict.fromkeys(increasing.values())) == ["a", "b, c"]
    assert list(dict.fromkeys(decreasing.values())) == ["a, b", "c"]
    rising, falling = (
        woe_table(group_categories(values, groups), target, weights=weights)["iv"].sum()
        for groups in (increasing, decreasing)
    )
    # The decreasing fit is better by more than a relative 1e-10, but by less than 1e-20, so
    # the two count as equal and "auto" keeps the increasing fit.
    assert 1e-10 * falling < falling - rising < 1e-20
    assert ordinal_groups(values, target, **options) == increasing
    # A hundred times the extra weight puts the gap above 1e-20.
    values, target, weights = heavier_last_level(1e-6)
    options["weights"] = weights
    rising, falling = (
        woe_table(group_categories(values, groups), target, weights=weights)["iv"].sum()
        for groups in (increasing, decreasing)
    )
    assert falling - rising > 1e-20
    assert ordinal_groups(values, target, **options) == decreasing


def unordered_message(got):
    return (
        f"values must be an ordered categorical, got {got}; convert them with "
        r"pandas\.Categorical\(values, categories=levels, ordered=True\), or group unordered "
        "categories with chimerge_groups"
    )


def test_values_must_be_an_ordered_categorical():
    unordered = "dtype category with unordered categories"
    with pytest.raises(ValueError, match=unordered_message(unordered)):
        ordinal_groups(pd.Categorical(["a", "b"]), [0, 1])
    text = re.escape(str(pd.Series(["a"]).dtype))  # object, or str from pandas 3
    with pytest.raises(ValueError, match=unordered_message(f"dtype {text}")):
        ordinal_groups(["a", "b"], [0, 1])
    with pytest.raises(ValueError, match=unordered_message("dtype int64")):
        ordinal_groups(pd.Series([1, 2]), [0, 1])
    with pytest.raises(ValueError, match="values must be one-dimensional, got 2 dimensions"):
        ordinal_groups([["a"], ["b"]], [0, 1])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_groups": 0}, "max_groups must be a positive integer, got 0"),
        ({"max_groups": 2.0}, "max_groups must be a positive integer, got 2.0"),
        ({"min_group_share": 0.6}, "min_group_share must be between 0 and 0.5, got 0.6"),
        ({"min_group_share": True}, "min_group_share must be between 0 and 0.5, got True"),
        ({"min_group_events": 0}, "min_group_events must be a finite, positive number, got 0"),
        ({"min_group_events": True}, "min_group_events must be a finite, positive number"),
        ({"min_group_events": math.nan}, "min_group_events must be a finite, positive number"),
        ({"min_group_events": math.inf}, "min_group_events must be a finite, positive number"),
        ({"min_group_events": "1"}, "min_group_events must be a finite, positive number"),
        ({"trend": "rising"}, "trend must be one of 'auto', .*, got 'rising'"),
        ({"trend": None}, "trend must be one of .*, got None"),
    ],
)
def test_options_are_checked(options, message):
    with pytest.raises(ValueError, match=message):
        ordinal_groups(VALUES, TARGET, **options)


def test_min_group_events_must_not_exceed_either_class():
    with pytest.raises(
        ValueError,
        match="min_group_events must not exceed the events of the fitted values, got 15 and 14 ",
    ):
        ordinal_groups(VALUES, TARGET, min_group_events=15)
    with pytest.raises(ValueError, match="the non-events of the fitted values, got 15 and 14 non"):
        ordinal_groups(VALUES, 1 - TARGET, min_group_events=15)
    # Exactly all the events of one class leave a single group.
    assert len(set(ordinal_groups(VALUES, TARGET, min_group_events=14).values())) == 1


def test_target_and_values_are_checked():
    with pytest.raises(ValueError, match="values and target must have identical indices"):
        ordinal_groups(VALUES, TARGET.set_axis(TARGET.index + 1))
    with pytest.raises(ValueError, match="values and target must have the same length, got 80"):
        ordinal_groups(VALUES, TARGET.iloc[:-1].to_numpy())
    with pytest.raises(ValueError, match="target must contain both 0 and 1 where values are"):
        ordinal_groups(VALUES, np.zeros(len(VALUES), dtype=int))
    missing = pd.Series(pd.Categorical([None, None], categories=["a"], ordered=True))
    with pytest.raises(ValueError, match="values have no categories to fit apart from missing"):
        ordinal_groups(missing, [0, 1])
    with pytest.raises(ValueError, match="special must not contain missing values"):
        ordinal_groups(VALUES, TARGET, special=[None])
    with pytest.raises(ValueError, match="weights"):
        ordinal_groups(VALUES, TARGET, weights=-np.ones(len(VALUES)))


def test_group_labels_must_differ():
    # The merged label "a, b" would be the label of the special code "a, b".
    values, target = ordinal([("a", 5, 5), ("b", 5, 5), ("a, b", 1, 1)])
    with pytest.raises(ValueError, match="two groups would have the label 'a, b'; rename"):
        ordinal_groups(values, target, special=["a, b"])
    # Or of another group.
    values, target = ordinal([("a", 9, 1), ("b", 9, 1), ("a, b", 1, 9)])
    with pytest.raises(ValueError, match="two groups would have the label 'a, b'"):
        ordinal_groups(values, target, min_group_share=0)
