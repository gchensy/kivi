"""Charts of the tutorial in docs/tutorial.

The tutorial follows one project across its chapters, so these recipes rebuild the
project's state once, with the code of the chapters, and draw each chart with the
functions of _plotting.py. The pages call them from ``.. plot::`` directives as
``kt.figure_*()``; change a recipe together with the example above its chart.
"""

import functools
from types import SimpleNamespace

import _plotting as kp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kivi.binning import bin_edges, chimerge_edges, monotonic_edges, tree_edges
from kivi.calibration import assign_grades, calibration_table, master_scale
from kivi.datasets import make_applications, make_loan_panel, make_transactions
from kivi.features import FeatureSpec
from kivi.metrics import gains_table, gini, roc_auc, roc_table
from kivi.monitoring import monitoring_table, stability_table
from kivi.reject_inference import fuzzy_augmentation
from kivi.scorecard import ScorecardSpec
from kivi.selection import logistic_regression, stepwise
from kivi.spec import fit_spec
from kivi.univariate import profile_table
from kivi.vintage import vintage_table
from kivi.woe import woe_table

FEATURES = ["age", "income", "debt_to_income", "inquiries", "housing", "employment", "incumbent_pd"]


@functools.cache
def _project() -> SimpleNamespace:
    """The samples, the binning and the models of the chapters."""
    applications = make_applications(n_applicants=40000, rng=0)
    months = pd.period_range("2024-01", periods=12, freq="M")
    applications["month"] = months[np.arange(40000) * 12 // 40000]
    eligible = applications[~applications["policy_decline"]]
    accepts = eligible[eligible["approved"]]
    development = accepts[accepts["month"] <= "2024-09"]
    validation = accepts[accepts["month"] >= "2024-10"]
    rejects = eligible[~eligible["approved"] & (eligible["month"] <= "2024-09")]

    method = {column: "monotonic" for column in ["age", "income", "debt_to_income", "incumbent_pd"]}
    method["employment"] = "chimerge"
    bins = {"inquiries": [-np.inf, 0, 1, 2, np.inf], "incumbent_pd": 8}
    spec = fit_spec(development[FEATURES], development["target"], method=method, bins=bins)
    selected = stepwise(spec.woe_transform(development), development["target"])
    accepts_model = logistic_regression(
        spec.woe_transform(development)[selected], development["target"]
    )

    def predict(model, frame):
        slopes = model["coef"].drop("intercept")
        card = ScorecardSpec.from_model(
            spec, slopes, model.loc["intercept", "coef"], pdo=20, base_score=600, base_odds=50
        )
        return card.probability(frame)

    inferred = fuzzy_augmentation(predict(accepts_model, rejects), factor=1.5)
    frame = pd.concat([development[FEATURES], rejects.loc[inferred.index, FEATURES]])
    target = pd.concat([development["target"], inferred["target"]])
    weights = pd.concat([pd.Series(1.0, index=development.index), inferred["weight"]])
    model = logistic_regression(spec.woe_transform(frame)[selected], target, weights=weights)
    return SimpleNamespace(
        eligible=eligible,
        development=development,
        validation=validation,
        spec=spec,
        model=model,
        predict=predict,
        master=master_scale(np.geomspace(0.02, 0.32, 5), labels=list("ABCDE")),
    )


def figure_profile_iv():
    p = _project()
    profile = profile_table(p.development[FEATURES], p.development["target"])
    return kp.iv_ranking(profile["iv"], limit=0.35)


def _account_features() -> pd.DataFrame:
    """The transaction features of the applications, as the features chapter computes them."""
    applications = make_applications(n_applicants=40000, include_risk=True, rng=0)
    month = pd.period_range("2024-01", periods=12, freq="M")[np.arange(40000) * 12 // 40000]
    month = pd.Series(month, index=applications.index)
    position = np.arange(40000) * 12 % 40000 / 40000
    days = np.floor(position * month.dt.days_in_month)
    applications["application_date"] = month.dt.start_time + pd.to_timedelta(days, unit="D")
    before = make_transactions(applications, application_date="application_date", rng=0)
    later = applications["application_date"] + pd.DateOffset(months=3)
    after = make_transactions(applications, application_date=later, n_months=3, rng=1)
    after = after[after["timestamp"] >= after["applicant_id"].map(applications["application_date"])]
    extract = pd.concat([before, after])
    extract = extract.sort_values(["applicant_id", "timestamp"], ignore_index=True)
    one_sum = {"time": "timestamp", "aggregations": {"amount": ["sum"]}}
    spec = FeatureSpec(
        id="applicant_id",
        observation_time="application_date",
        events=[
            {"table": "cash", "prefix": "cash_", "windows": ["3M", "12M"], **one_sum},
            {
                "table": "repayments",
                "prefix": "repayment_",
                "windows": ["3M", ("6M", "3M")],
                **one_sum,
            },
            {"table": "purchases", "prefix": "purchase_", "windows": ["3M"], **one_sum},
        ],
        ratios=[
            ("cash_amount_sum_3m", "purchase_amount_sum_3m"),
            ("repayment_amount_sum_3m", "repayment_amount_sum_6m_3m"),
        ],
    )
    observations = pd.DataFrame(
        {"applicant_id": applications.index, "application_date": applications["application_date"]},
        index=applications.index,
    )
    kind = extract["kind"]
    tables = {
        "cash": extract[kind == "cash_withdrawal"],
        "repayments": extract[kind == "repayment"],
        "purchases": extract[kind == "purchase"],
    }
    return spec.compute(observations, events=tables)


def figure_features_iv():
    p = _project()
    account = _account_features().loc[p.development.index]
    candidates = pd.concat([p.development[FEATURES], account], axis=1)
    profile = profile_table(candidates, p.development["target"])
    return kp.iv_ranking(profile["iv"], limit=0.35)


def figure_binning_methods():
    p = _project()
    x, y = p.development["debt_to_income"], p.development["target"]
    candidates = {
        "quantile": bin_edges(x, bins=5),
        "chimerge": chimerge_edges(x, y, max_bins=5),
        "tree": tree_edges(x, y, max_bins=5),
        "monotonic": monotonic_edges(x, y, max_bins=5),
    }
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.2), sharey=True)
    for ax, (name, edges) in zip(axes.flat, candidates.items(), strict=True):
        kp._woe_bars(ax, woe_table(pd.cut(x, edges), y), name)
    fig.tight_layout()
    return fig


def figure_incumbent_woe():
    return kp.woe_rate_panels(_project().spec.tables["incumbent_pd"], "incumbent_pd")


def figure_roc():
    p = _project()
    y = p.validation["target"]
    probability = p.predict(p.model, p.validation)
    incumbent = p.validation["incumbent_pd"]
    return kp.roc_curves(
        {
            f"incumbent_pd: roc_auc = {roc_auc(incumbent, y):.3f}": roc_table(incumbent, y),
            f"probability: roc_auc = {roc_auc(probability, y):.3f}": roc_table(probability, y),
        }
    )


def figure_gains():
    p = _project()
    edges = bin_edges(p.predict(p.model, p.development), bins=5).round(3)
    probability = p.predict(p.model, p.validation)
    return kp.lift_gains_panels(gains_table(probability, p.validation["target"], bins=edges))


def figure_calibration():
    p = _project()
    probability = p.predict(p.model, p.validation)
    quarter = p.eligible[p.eligible["month"] >= "2024-10"]
    quarter_pd = p.predict(p.model, quarter)
    return kp.reliability_chart(
        {
            "validation": calibration_table(
                assign_grades(probability, p.master), p.validation["target"], probability
            ),
            "quarter": calibration_table(
                assign_grades(quarter_pd, p.master), quarter["target"], quarter_pd
            ),
        }
    )


@functools.cache
def _production() -> SimpleNamespace:
    """The applications of 2025 as the monitoring chapter scores them."""
    p = _project()
    coefficients, intercept = p.model["coef"].drop("intercept"), p.model.loc["intercept", "coef"]
    scaling = dict(pdo=20, base_score=600, base_odds=50)
    card = ScorecardSpec.from_model(p.spec, coefficients, intercept, **scaling, scale=p.master)
    new = make_applications(n_applicants=24000, rng=1)
    new["month"] = pd.period_range("2025-01", periods=12, freq="M")[np.arange(24000) * 12 // 24000]
    rng = np.random.default_rng(2)
    lost = (new["month"] >= "2025-10") & (new["incumbent_pd"] < 0.07) & (rng.random(24000) < 0.7)
    stream = new[~lost & ~new["policy_decline"]]
    stream_pd = card.probability(stream)
    approved = card.grade(stream) <= "D"
    outcome = stream["target"].where(approved & (stream["month"] <= "2025-09"))
    reference = p.eligible[p.eligible["month"] <= "2024-09"]
    return SimpleNamespace(
        report=monitoring_table(
            stream_pd, stream["month"], outcome, reference_score=card.probability(reference)
        ),
        stability=stability_table(
            card.binning.cut(stream),
            stream["month"],
            reference_groups=card.binning.cut(reference),
        ),
    )


def figure_monitoring():
    p = _project()
    development_gini = gini(p.predict(p.model, p.development), p.development["target"])
    return kp.monitoring_panels(_production().report, development_gini)


def figure_stability():
    fig = kp.stability_heatmap(_production().stability)
    plt.setp(fig.axes[0].get_xticklabels(), rotation=25, ha="left", rotation_mode="anchor")
    fig.tight_layout()
    return fig


def figure_vintage():
    panel = make_loan_panel(rng=0)
    ever_90 = vintage_table(
        panel["loan_id"], panel["cohort"], panel["month_on_book"], panel["status"] == "90+"
    )
    return kp.vintage_curves(ever_90.iloc[::6])
