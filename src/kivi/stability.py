"""Population and characteristic stability measures.

``psi_table`` compares two samples of group labels; ``psi`` computes the same
index from counts that are already aggregated. ``csi_table`` weights the
change of each group's share with the group's scorecard points.
``comparison_table`` puts the shares, PSI and, with targets, the event rates,
WOE, IV and lift of two samples side by side.
"""

import math
import numbers
import typing
from collections import abc

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import _counts, _validation

__all__ = ["comparison_table", "csi_table", "psi", "psi_table"]


def psi_table(
    reference: npt.ArrayLike,
    current: npt.ArrayLike,
    *,
    smoothing: float = 0.5,
    reference_weights: npt.ArrayLike | None = None,
    current_weights: npt.ArrayLike | None = None,
) -> pd.DataFrame:
    r"""Compare two samples using their population stability index.

    Each group's share of the current sample is compared with its share of
    the reference sample. Sum the ``psi`` column for the index.

    Parameters
    ----------
    reference, current : array_like
        Labels or values binned using the same edges. Missing values and
        categories observed in only one sample are included.
    smoothing : float, default 0.5
        Positive replacement for a zero count when calculating shares.
    reference_weights, current_weights : array_like, optional
        Non-negative weight of each observation in the reference and the
        current sample, matched like the samples. The counts are then sums of
        weights, and groups whose weights sum to zero in both samples are left
        out. `smoothing` is then in units of weight.

    Returns
    -------
    pandas.DataFrame
        Counts, normalized shares and the PSI contribution of each group.
        Sum the psi column for the population stability index.

    Raises
    ------
    ValueError
        If either sample is empty or not one-dimensional, or `smoothing` is
        not finite and positive. Also if a weight array is not numeric, does
        not give each observation of its sample one finite, non-negative weight
        with a positive total, or has an index other than that of its sample.

    See Also
    --------
    psi : The same index from counts per group.
    csi_table : Weight the change of each group's share with its points.
    comparison_table : Compare shares, PSI, event rates, WOE, IV and lift side by side.
    kivi.binning.bin_edges : Fit edges on the reference sample.
    kivi.woe.woe_table : Relate the groups to a binary target.

    Notes
    -----
    For group :math:`i`, let :math:`q_i` be its share of the reference sample
    and :math:`p_i` its share of the current sample. Then

    .. math::

       \mathrm{PSI}_i = (p_i - q_i) \ln \frac{p_i}{q_i}, \qquad
       \mathrm{PSI} = \sum_i \mathrm{PSI}_i.

    Each zero count is replaced with `smoothing` before the shares are
    normalized, so a group observed in only one sample has a finite
    contribution. The ``reference`` and ``current`` columns always report
    the observed counts.

    If both samples are categorical with the same dtype, rows follow the
    order of the categories with missing values last. Otherwise they
    follow the order in which the groups first appear, in the reference
    sample and then in the current sample.

    References
    ----------
    .. [1] N. Siddiqi, "Credit Risk Scorecards: Developing and Implementing
       Intelligent Credit Scoring", Wiley, 2006.

    Examples
    --------
    >>> import pandas as pd
    >>> from kivi.stability import psi_table
    >>> reference = pd.Series(["x", "x", "y", "y"])
    >>> current = pd.Series(["x", "y", "y", "y"])
    >>> psi_table(reference, current)[["reference", "current", "psi"]].round(4)
         reference  current     psi
    bin
    x            2        1  0.1733
    y            2        3  0.1014
    """
    counts = _sample_counts(reference, current, reference_weights, current_weights)
    smoothing = _validation.check_smoothing(smoothing)
    share, _, contribution = _counts.divergence(counts.to_numpy(), smoothing)
    return counts.assign(reference_share=share[:, 0], current_share=share[:, 1], psi=contribution)


def psi(
    reference_counts: npt.ArrayLike, current_counts: npt.ArrayLike, *, smoothing: float = 0.5
) -> float:
    r"""Compute the population stability index from counts per group.

    Use this when the samples are already aggregated, for example monthly
    counts per score band from a monitoring report.

    Parameters
    ----------
    reference_counts, current_counts : array_like
        One-dimensional, non-negative counts of each group in the reference
        and the current sample, in the same group order. Two Series must have
        identical indices. Weighted counts need not be integers.
    smoothing : float, default 0.5
        Positive replacement for a zero count when calculating shares.

    Returns
    -------
    float
        The population stability index.

    Raises
    ------
    ValueError
        If the counts are not one-dimensional, numeric, finite and
        non-negative, have different lengths or a zero total, or are two
        Series with different indices, or `smoothing` is not finite and
        positive.

    See Also
    --------
    psi_table : The index and its contributions from group labels.
    kivi.woe.iv : The same divergence between events and non-events.

    Notes
    -----
    With :math:`q_i` and :math:`p_i` the smoothed shares of group :math:`i`
    in the reference and the current sample,

    .. math::

       \mathrm{PSI} = \sum_i (p_i - q_i) \ln \frac{p_i}{q_i},

    which equals the sum of the ``psi`` column of `psi_table` for the same
    groups.

    Examples
    --------
    >>> from kivi.stability import psi
    >>> round(psi([2, 2], [1, 3]), 4)
    0.2747
    """
    _validation.shared_index(
        {"reference_counts": reference_counts, "current_counts": current_counts}
    )
    counts = _validation.as_count_columns(
        reference_counts, current_counts, ("reference_counts", "current_counts")
    )
    smoothing = _validation.check_smoothing(smoothing)
    return float(_counts.divergence(counts, smoothing)[2].sum())


def csi_table(
    reference: npt.ArrayLike,
    current: npt.ArrayLike,
    points: pd.DataFrame | pd.Series | abc.Mapping[object, float],
    *,
    unseen_points: float | None = None,
    reference_weights: npt.ArrayLike | None = None,
    current_weights: npt.ArrayLike | None = None,
) -> pd.DataFrame:
    r"""Measure how much a variable's shift moves the average score.

    The characteristic stability index (CSI) weights the change of each
    group's share, from the reference to the current sample, with the
    scorecard points of the group. Sum the ``csi`` column for the change of
    the variable's average points.

    Parameters
    ----------
    reference, current : array_like
        Labels or values binned using the same edges, as for `psi_table`.
        Missing values and groups observed in only one sample are included.
    points : pandas.DataFrame, pandas.Series or mapping
        Points of each group. A DataFrame holds the groups of one variable
        in a ``bin`` column, or in its index without one, and their points
        in a ``points`` column, such as ``table.loc[[variable]]`` of a
        `kivi.scorecard.points_table` result. The variable may be named in
        the index or in a ``variable`` column, as after ``reset_index()``,
        but only one variable may appear. A Series or mapping gives the
        points by group. A missing label gives the points of missing values.
    unseen_points : float, optional
        Points of observed groups that are missing from `points`, such as a
        new category that `kivi.woe.woe_transform` encoded with ``unseen``.
        Its applicants receive the `kivi.scorecard.woe_to_points` result for
        that WOE, not the WOE itself; see the Notes. By default such groups
        raise an error.
    reference_weights, current_weights : array_like, optional
        Non-negative weight of each observation in the reference and the
        current sample, matched like the samples. The counts and shares are
        then sums of weights, and groups whose weights sum to zero in both
        samples are left out.

    Returns
    -------
    pandas.DataFrame
        One row per observed group, indexed by ``bin``, with the counts
        ``reference`` and ``current``, their shares ``reference_share`` and
        ``current_share``, the group's ``points`` and its contribution
        ``csi``. Sum the csi column for the index.

    Raises
    ------
    ValueError
        If either sample is empty or not one-dimensional, `points` is not a
        DataFrame, Series or mapping, holds more than one variable, repeats
        a group or has values that are not finite numbers, `unseen_points`
        is not a finite number, or an observed group has no points and
        `unseen_points` is not given. Also if a weight array is invalid, as
        in `psi_table`.

    See Also
    --------
    psi_table : The population stability index of the same groups.
    kivi.scorecard.points_table : The points of every group of a scorecard.
    kivi.binning.bin_edges : Fit edges on the reference sample.

    Notes
    -----
    For group :math:`i` with points :math:`s_i`, let :math:`q_i` be its
    share of the reference sample and :math:`p_i` its share of the current
    sample. Then

    .. math::

       \mathrm{CSI}_i = (p_i - q_i)\, s_i, \qquad
       \mathrm{CSI} = \sum_i \mathrm{CSI}_i
       = \sum_i p_i s_i - \sum_i q_i s_i,

    the average points of the variable in the current sample minus those in
    the reference sample [1]_. The shares sum to 1 in both samples, so adding
    the same number to the points of every group leaves the CSI unchanged:
    only the differences between the groups count, not the share of the
    intercept and offset that `kivi.scorecard.points_table` gives each
    variable. Over all variables of a scorecard, the CSI values add up to
    the change of the average score.

    Unlike in `psi_table`, the shares are not smoothed. A contribution has
    no logarithm, so an empty group contributes a finite amount without
    smoothing, and a smoothed share would credit an empty group with
    applicants it does not have, so the sum would no longer be the change of
    the average points.

    `unseen_points` is in points, like `points`. For applicants that
    ``woe_transform(..., unseen=woe)`` encoded, it is
    ``woe_to_points`` of a one-row frame that holds that WOE; a WOE of 0
    gives the variable's share of the intercept and offset, the same for
    every variable. Passing the WOE itself would give a wrong CSI without
    an error.

    Some texts also call the PSI of a single variable its CSI; that is
    `psi_table` of the variable's groups. Rows are ordered as in
    `psi_table`, and groups of `points` observed in neither sample are left
    out, since they contribute nothing.

    References
    ----------
    .. [1] N. Siddiqi, "Credit Risk Scorecards: Developing and Implementing
       Intelligent Credit Scoring", Wiley, 2006.

    Examples
    --------
    >>> import pandas as pd
    >>> from kivi.stability import csi_table
    >>> reference = pd.Series(["x", "x", "y", "y"])
    >>> current = pd.Series(["x", "y", "y", "y"])
    >>> csi_table(reference, current, {"x": 40.0, "y": 25.0})
         reference  current  reference_share  current_share  points    csi
    bin
    x            2        1              0.5           0.25    40.0 -10.00
    y            2        3              0.5           0.75    25.0   6.25

    The average points fall from 32.5 to 28.75, by the sum of the ``csi``
    column, -3.75.
    """
    labels, values = _points_by_group(points)
    if unseen_points is not None and (
        isinstance(unseen_points, bool)
        or not _validation.is_real(unseen_points)
        or not math.isfinite(unseen_points)
    ):
        raise ValueError(
            "unseen_points must be a finite number, got "
            f"{_validation.shown_argument(unseen_points)}"
        )
    counts = _sample_counts(reference, current, reference_weights, current_weights)
    unseen = None if unseen_points is None else float(unseen_points)
    group_points = _match(counts.index, labels, values, unseen)
    observed = counts.to_numpy()
    share = observed / observed.sum(axis=0)
    return counts.assign(
        reference_share=share[:, 0],
        current_share=share[:, 1],
        points=group_points,
        csi=(share[:, 1] - share[:, 0]) * group_points,
    )


def comparison_table(
    reference: npt.ArrayLike,
    current: npt.ArrayLike,
    reference_target: npt.ArrayLike | None = None,
    current_target: npt.ArrayLike | None = None,
    *,
    smoothing: float = 0.5,
    reference_weights: npt.ArrayLike | None = None,
    current_weights: npt.ArrayLike | None = None,
) -> pd.DataFrame:
    r"""Compare two samples across the same groups side by side.

    Compares a reference sample, such as development, with a current sample,
    such as out-of-time validation, on the same discrete groups or score
    bands. Without targets, the table reports counts, smoothed shares, their
    difference and the PSI contribution of each group. With targets for both
    samples, it also reports event counts, event rates, weight of evidence,
    information value contributions and lift for each sample, together with
    the changes in event rate and WOE.

    Parameters
    ----------
    reference, current : array_like
        Labels or values binned using the same edges, as for `psi_table`.
        Missing values and groups observed in only one sample are included.
    reference_target, current_target : array_like, optional
        Binary labels for the reference and the current sample, with 1
        indicating the event and both classes present in each sample. Pass
        both or neither. Within each sample, two Series must have identical
        indices; otherwise inputs are matched by position.
    smoothing : float, default 0.5
        Positive replacement for a zero count when calculating the PSI shares
        and each sample's WOE and IV.
    reference_weights, current_weights : array_like, optional
        Non-negative weight of each observation in the reference and the
        current sample, matched like the samples and their targets. Counts
        become sums of weights, groups whose weights sum to zero in both
        samples are left out, and `smoothing` is in units of weight.

    Returns
    -------
    pandas.DataFrame
        One row per observed group, indexed by ``bin``, with the columns
        described in the Notes.

    Raises
    ------
    ValueError
        If either sample is empty or not one-dimensional, only one of
        `reference_target` and `current_target` is given, a target does not
        match its sample in length or index, has a label other than 0 and 1,
        or lacks one of the classes, or `smoothing` is not finite and
        positive. Also if a weight array is not numeric, does not give each
        observation of its sample one finite, non-negative weight with a
        positive total (and, with targets, a positive total in both classes),
        or has an index other than that of its sample or target.

    See Also
    --------
    psi_table : Population shares and PSI of two samples.
    csi_table : Weight the change of each group's share with its points.
    kivi.woe.woe_table : Event rates, WOE and IV of one sample.
    kivi.metrics.gains_table : Event rates, lift and KS by score band.
    kivi.plotting.comparison_chart : Draw the shares and a risk metric side by side.

    Notes
    -----
    The columns without targets are:

    - ``reference_count`` and ``current_count``: observed counts in each
      group, or sums of weights;
    - ``reference_share`` and ``current_share``: smoothed shares :math:`q_i`
      and :math:`p_i`, identical to `psi_table`;
    - ``share_diff``: ``current_share`` minus ``reference_share``;
    - ``psi``: :math:`(p_i - q_i) \ln (p_i / q_i)`, identical to `psi_table`.

    When `reference_target` and `current_target` are both given, the table
    appends:

    - ``reference_event`` and ``current_event``: observed event counts;
    - ``reference_event_rate`` and ``current_event_rate``: raw event counts
      divided by raw group counts, NaN where a sample has no observations in
      the group;
    - ``event_rate_diff``: ``current_event_rate`` minus
      ``reference_event_rate``;
    - ``reference_woe`` and ``current_woe``: WOE of each group within its
      sample, identical to `kivi.woe.woe_table` on that sample's observed
      groups and NaN for groups absent from that sample;
    - ``woe_diff``: ``current_woe`` minus ``reference_woe``;
    - ``reference_iv`` and ``current_iv``: IV contribution of each group
      within its sample, NaN where the sample has no observations, so each
      column sums to the sample's IV as `kivi.woe.woe_table` computes it;
    - ``reference_lift`` and ``current_lift``: each sample's group event rate
      divided by its overall event rate, as in `kivi.metrics.gains_table`,
      NaN where the sample has no observations.

    A group observed in only one sample gets smoothed shares in ``psi``, as
    in `psi_table`, while its target columns in the absent sample stay NaN
    (with zero event count) rather than being smoothed as an empty cell, so
    every non-empty group keeps the exact WOE and IV that
    `kivi.woe.woe_table` gives for that sample alone. Rows follow the order
    of `psi_table`: category order with missing values last when both samples
    share a categorical dtype, and first appearance otherwise.

    References
    ----------
    .. [1] N. Siddiqi, "Credit Risk Scorecards: Developing and Implementing
       Intelligent Credit Scoring", Wiley, 2006.

    Examples
    --------
    >>> import pandas as pd
    >>> from kivi.stability import comparison_table
    >>> ref = pd.Series(["a", "a", "a", "b", "b", "b"])
    >>> cur = pd.Series(["a", "a", "b", "b", "b", "b"])
    >>> ref_y = pd.Series([1, 1, 0, 1, 0, 0])
    >>> cur_y = pd.Series([1, 0, 1, 0, 0, 0])
    >>> table = comparison_table(ref, cur, ref_y, cur_y)
    >>> table[["reference_share", "current_share", "share_diff", "psi"]].round(4)
         reference_share  current_share  share_diff     psi
    bin
    a                0.5         0.3333     -0.1667  0.0676
    b                0.5         0.6667      0.1667  0.0479
    >>> cols = ["reference_event_rate", "current_event_rate", "reference_woe", "current_woe"]
    >>> table[cols].round(4)
         reference_event_rate  current_event_rate  reference_woe  current_woe
    bin
    a                  0.6667                0.50         0.6931       0.6931
    b                  0.3333                0.25        -0.6931      -0.4055
    """
    if (reference_target is None) != (current_target is None):
        raise ValueError("pass both reference_target and current_target, or neither")
    smoothing = _validation.check_smoothing(smoothing)
    raw_reference, raw_current = reference, current
    raw_reference_target, raw_current_target = reference_target, current_target
    if raw_reference_target is not None and raw_current_target is not None:
        _validation.shared_index(
            {
                "reference": raw_reference,
                "reference_target": raw_reference_target,
                "reference_weights": reference_weights,
            }
        )
        _validation.shared_index(
            {
                "current": raw_current,
                "current_target": raw_current_target,
                "current_weights": current_weights,
            }
        )
    ref_series = _validation.as_series(raw_reference, "reference")
    cur_series = _validation.as_series(raw_current, "current")
    if ref_series.empty or cur_series.empty:
        raise ValueError("reference and current must both contain observations")
    ref_others = (
        None if raw_reference_target is None else {"reference_target": raw_reference_target}
    )
    cur_others = None if raw_current_target is None else {"current_target": raw_current_target}
    ref_mass = _validation.as_weights(
        reference_weights, raw_reference, "reference_weights", "reference", others=ref_others
    )
    cur_mass = _validation.as_weights(
        current_weights, raw_current, "current_weights", "current", others=cur_others
    )
    ref_labels: npt.NDArray[np.intp] | None = None
    cur_labels: npt.NDArray[np.intp] | None = None
    if raw_reference_target is not None and raw_current_target is not None:
        ref_target = _validation.as_series(raw_reference_target, "reference_target")
        cur_target = _validation.as_series(raw_current_target, "current_target")
        if len(ref_series) != len(ref_target):
            raise ValueError(
                "reference and reference_target must have the same length, "
                f"got {len(ref_series)} and {len(ref_target)}"
            )
        if len(cur_series) != len(cur_target):
            raise ValueError(
                "current and current_target must have the same length, "
                f"got {len(cur_series)} and {len(cur_target)}"
            )
        ref_labels = _binary_target(ref_target, "reference_target", ref_mass, "reference_weights")
        cur_labels = _binary_target(cur_target, "current_target", cur_mass, "current_weights")

    groups = _counts.concat_groups(ref_series, cur_series)
    ordered = isinstance(groups.dtype, pd.CategoricalDtype)
    codes, levels = pd.factorize(groups, sort=ordered, use_na_sentinel=False)
    n_ref = len(ref_series)
    n_levels = len(levels)
    ref_codes, cur_codes = codes[:n_ref], codes[n_ref:]
    weighted = ref_mass is not None or cur_mass is not None
    ref_w = np.ones(n_ref) if weighted and ref_mass is None else ref_mass
    cur_w = np.ones(len(cur_series)) if weighted and cur_mass is None else cur_mass
    ref_count = np.bincount(ref_codes, weights=ref_w, minlength=n_levels)
    cur_count = np.bincount(cur_codes, weights=cur_w, minlength=n_levels)
    keep: npt.NDArray[np.bool_] | None = None
    if weighted:
        keep = (ref_count + cur_count) > 0
        ref_count, cur_count, levels = ref_count[keep], cur_count[keep], levels[keep]

    share, _, contribution = _counts.divergence(np.column_stack([ref_count, cur_count]), smoothing)
    columns: dict[str, np.ndarray] = {
        "reference_count": ref_count,
        "current_count": cur_count,
        "reference_share": share[:, 0],
        "current_share": share[:, 1],
        "share_diff": share[:, 1] - share[:, 0],
        "psi": contribution,
    }
    if ref_labels is not None and cur_labels is not None:
        ref_class = _class_counts(ref_codes, ref_labels, ref_w, n_levels, keep)
        cur_class = _class_counts(cur_codes, cur_labels, cur_w, n_levels, keep)
        ref_event, cur_event = ref_class[:, 1], cur_class[:, 1]
        ref_rate = _counts.ratio(ref_event, ref_count)
        cur_rate = _counts.ratio(cur_event, cur_count)
        ref_woe, ref_iv = _observed_woe_iv(ref_class, ref_count, smoothing)
        cur_woe, cur_iv = _observed_woe_iv(cur_class, cur_count, smoothing)
        columns.update(
            reference_event=ref_event,
            current_event=cur_event,
            reference_event_rate=ref_rate,
            current_event_rate=cur_rate,
            event_rate_diff=cur_rate - ref_rate,
            reference_woe=ref_woe,
            current_woe=cur_woe,
            woe_diff=cur_woe - ref_woe,
            reference_iv=ref_iv,
            current_iv=cur_iv,
            reference_lift=ref_rate * (ref_count.sum() / ref_event.sum()),
            current_lift=cur_rate * (cur_count.sum() / cur_event.sum()),
        )
    return pd.DataFrame(columns, index=pd.Index(levels, name="bin"))


def _binary_target(
    target: pd.Series, name: str, mass: np.ndarray | None, weights_name: str
) -> npt.NDArray[np.intp]:
    """Return validated 0/1 labels of one sample, naming `name` and `weights_name` in errors."""
    try:
        labels = _validation.binary_labels(target)
    except ValueError as error:
        raise ValueError(str(error).replace("target", name, 1)) from None
    if mass is not None:
        try:
            _validation.check_class_weights(labels, mass)
        except ValueError as error:
            message = str(error).replace("weights", weights_name, 1).replace("target", name, 1)
            raise ValueError(message) from None
    return labels


def _class_counts(
    codes: np.ndarray,
    labels: npt.NDArray[np.intp],
    weights: np.ndarray | None,
    n_levels: int,
    keep: npt.NDArray[np.bool_] | None,
) -> np.ndarray:
    """(non_event, event) counts per level of one sample, filtered by `keep` when weighted."""
    counts: np.ndarray = np.bincount(
        2 * codes + labels, weights=weights, minlength=2 * n_levels
    ).reshape(-1, 2)
    return counts if keep is None else counts[keep]


def _observed_woe_iv(
    class_counts: np.ndarray, totals: np.ndarray, smoothing: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """WOE and IV of the bins observed in one sample; NaN for bins absent from it."""
    observed = totals > 0
    woe = np.full(len(totals), np.nan)
    iv = np.full(len(totals), np.nan)
    _, woe[observed], iv[observed] = _counts.divergence(class_counts[observed], smoothing)
    return woe, iv


def _sample_counts(
    reference: npt.ArrayLike,
    current: npt.ArrayLike,
    reference_weights: npt.ArrayLike | None,
    current_weights: npt.ArrayLike | None,
) -> pd.DataFrame:
    """Count each group in the reference and the current sample, as `psi_table` reports them."""
    raw_reference, raw_current = reference, current
    reference, current = (
        _validation.as_series(reference, "reference"),
        _validation.as_series(current, "current"),
    )
    if reference.empty or current.empty:
        raise ValueError("reference and current must both contain observations")
    reference_mass = _validation.as_weights(
        reference_weights, raw_reference, "reference_weights", "reference"
    )
    current_mass = _validation.as_weights(
        current_weights, raw_current, "current_weights", "current"
    )
    groups = _counts.concat_groups(reference, current)
    side = np.repeat([0, 1], [len(reference), len(current)])
    mass = None
    if reference_mass is not None or current_mass is not None:
        mass = np.concatenate(
            [
                np.ones(len(reference)) if reference_mass is None else reference_mass,
                np.ones(len(current)) if current_mass is None else current_mass,
            ]
        )
    counts = _counts.group_counts(groups, side, mass)
    counts.columns = ["reference", "current"]
    return counts


def _points_by_group(
    points: pd.DataFrame | pd.Series | abc.Mapping[object, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the group labels, as an object array, and the float points of `points`."""
    labels: pd.Series | pd.Index | list[object] | np.ndarray
    values: pd.Series | list[typing.Any]
    if isinstance(points, pd.DataFrame):
        if "points" not in points.columns:
            raise ValueError(
                f"points must have a points column, got columns {points.columns.tolist()}"
            )
        names = [points.index] if points.index.name == "variable" else []
        if "variable" in points.columns:
            names.append(pd.Index(points["variable"]))
        for variables in names:
            if variables.nunique() > 1:
                examples = ", ".join(
                    _validation.shown(variable) for variable in variables.unique()[:5]
                )
                raise ValueError(
                    f"points must hold the groups of one variable, got {variables.nunique()} "
                    f"variables: {examples}; select one with table.loc[[variable]]"
                )
        labels = points["bin"] if "bin" in points.columns else points.index
        values = points["points"]
    elif isinstance(points, pd.Series):
        labels, values = points.index, points
    elif isinstance(points, abc.Mapping):
        labels, values = list(points.keys()), list(points.values())
    else:
        raise ValueError(
            "points must be a points_table result, a Series or a mapping of group to points, "
            f"got {type(points).__name__}"
        )
    # fromiter keeps tuple labels whole, where np.asarray would add a dimension.
    labels = np.fromiter(labels, dtype=object, count=len(labels))
    values = pd.Series(values, dtype=object).tolist()
    for label, value in zip(labels, values, strict=True):
        if pd.isna(value) or (isinstance(value, numbers.Real) and not math.isfinite(value)):
            raise ValueError(
                f"points must be finite, got {_validation.shown(value)} for group "
                f"{_validation.shown(label)}"
            )
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError(
                f"points must be numbers, got {_validation.shown(value)} for group "
                f"{_validation.shown(label)}"
            )
    missing = pd.isna(labels)
    index = pd.Index(labels[~missing], dtype=object)
    if index.has_duplicates or missing.sum() > 1:
        repeated = labels[missing][0] if missing.sum() > 1 else index[index.duplicated()][0]
        raise ValueError(
            f"points must give each group once, got {_validation.shown(repeated)} twice"
        )
    return labels, np.asarray(values, dtype=float)


def _match(
    groups: pd.Index, labels: np.ndarray, values: np.ndarray, unseen: float | None
) -> np.ndarray:
    """Points of each group, looked up by equality; `unseen` for groups without points."""
    levels = np.fromiter(groups, dtype=object, count=len(groups))
    # Object indices compare labels with ==, so an interval matches the interval with the
    # same edges; an IntervalIndex would hash them, which warns on NumPy < 2.2.
    missing = pd.isna(labels)
    position = pd.Index(labels[~missing], dtype=object).get_indexer(levels)
    is_missing = pd.isna(levels)
    position[is_missing] = -1
    result = np.full(len(levels), np.nan)
    found = position >= 0
    result[found] = values[~missing][position[found]]
    if missing.any():
        result[is_missing] = values[missing][0]
        found |= is_missing
    if not found.all():
        if unseen is None:
            absent = levels[~found]
            examples = ", ".join(_validation.shown(label) for label in absent[:5])
            raise ValueError(
                f"{len(absent)} group(s) have no points, such as {examples}; "
                "pass unseen_points to give them points"
            )
        result[~found] = unseen
    return result
