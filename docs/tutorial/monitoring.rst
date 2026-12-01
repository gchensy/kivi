Production and monitoring
=========================

From January 2025 the new scorecard decides the applications. This chapter saves the scorecard for the scoring system, scores a year of new applications, follows the model month by month until a shift in the applicants shows up, and watches how well its characteristics separate the defaults; :doc:`/user_guide/monitoring` and :doc:`/user_guide/psi` describe the measures.

.. dropdown:: Code from the previous chapters

   >>> import numpy as np
   >>> import pandas as pd
   >>> from kivi.datasets import make_applications
   >>> from kivi.reject_inference import fuzzy_augmentation
   >>> from kivi.scorecard import ScorecardSpec
   >>> from kivi.selection import logistic_regression, stepwise
   >>> from kivi.spec import fit_spec
   >>> applications = make_applications(n_applicants=40000, rng=0)
   >>> months = pd.period_range("2024-01", periods=12, freq="M")
   >>> applications["month"] = months[np.arange(40000) * 12 // 40000]
   >>> eligible = applications[~applications["policy_decline"]]
   >>> accepts = eligible[eligible["approved"]]
   >>> development = accepts[accepts["month"] <= "2024-09"]
   >>> validation = accepts[accepts["month"] >= "2024-10"]
   >>> rejects = eligible[~eligible["approved"] & (eligible["month"] <= "2024-09")]
   >>> features = ["age", "income", "debt_to_income", "inquiries", "housing", "employment", "incumbent_pd"]
   >>> method = {column: "monotonic" for column in ["age", "income", "debt_to_income", "incumbent_pd"]}
   >>> method["employment"] = "chimerge"
   >>> bins = {"inquiries": [-np.inf, 0, 1, 2, np.inf], "incumbent_pd": 8}
   >>> spec = fit_spec(development[features], development["target"], method=method, bins=bins)
   >>> selected = stepwise(spec.woe_transform(development), development["target"])
   >>> accepts_model = logistic_regression(spec.woe_transform(development)[selected], development["target"])
   >>> def predict(model, frame):
   ...     slopes = model["coef"].drop("intercept")
   ...     card = ScorecardSpec.from_model(
   ...         spec, slopes, model.loc["intercept", "coef"], pdo=20, base_score=600, base_odds=50
   ...     )
   ...     return card.probability(frame)
   >>> inferred = fuzzy_augmentation(predict(accepts_model, rejects), factor=1.5)
   >>> frame = pd.concat([development[features], rejects.loc[inferred.index, features]])
   >>> target = pd.concat([development["target"], inferred["target"]])
   >>> weights = pd.concat([pd.Series(1.0, index=development.index), inferred["weight"]])
   >>> model = logistic_regression(spec.woe_transform(frame)[selected], target, weights=weights)
   >>> from kivi.calibration import master_scale
   >>> master = master_scale(np.geomspace(0.02, 0.32, 5), labels=list("ABCDE"))

Save the scorecard
------------------

The scoring system must group, encode and score each application exactly as the development sample was. :meth:`~kivi.scorecard.ScorecardSpec.from_model` builds the whole scorecard as one :class:`~kivi.scorecard.ScorecardSpec`: the binning of the characteristics of the model, the points of their groups on the scale of :doc:`scorecard`, and the master scale of :doc:`calibration`, whose grades the cut-off of :doc:`strategy` approves. :meth:`~kivi.scorecard.ScorecardSpec.to_json` writes it as versioned JSON, with the edges, groups and WOE tables of the binning inside; see :ref:`scorecard-saving`. :meth:`~kivi.scorecard.ScorecardSpec.from_json` reads it back into an equal specification:

>>> coefficients, intercept = model["coef"].drop("intercept"), model.loc["intercept", "coef"]
>>> scaling = dict(pdo=20, base_score=600, base_odds=50)
>>> production = ScorecardSpec.from_model(spec, coefficients, intercept, **scaling, scale=master)
>>> text = production.to_json(indent=2)
>>> restored = ScorecardSpec.from_json(text)
>>> restored == production
True
>>> restored.binning.groups["employment"]
{'permanent': 'permanent', 'self_employed': 'self_employed, temporary', 'temporary': 'self_employed, temporary'}

The feature specification of :doc:`features`, which computes the transaction features of every new application for the next scorecard, is stored next to it. The examples below score with ``restored``, as the scoring system would.

Score a year of applications
----------------------------

The applications of 2025 come from a new sample of the same generator, 2,000 a month. In October a competitor launches a cheaper loan, and most applicants with a low risk go there instead: from then on, 70% of the applicants with a vendor PD below 7% no longer apply. The policy rules still decline some applications, and the new cut-off approves the grades A to D:

>>> new = make_applications(n_applicants=24000, rng=1)
>>> new["month"] = pd.period_range("2025-01", periods=12, freq="M")[np.arange(24000) * 12 // 24000]
>>> rng = np.random.default_rng(2)
>>> lost = (new["month"] >= "2025-10") & (new["incumbent_pd"] < 0.07) & (rng.random(24000) < 0.7)
>>> stream = new[~lost & ~new["policy_decline"]]
>>> stream_pd = restored.probability(stream)
>>> approved = restored.grade(stream) <= "D"

At the end of 2025, the outcomes of the loans granted up to September are known, and the later ones are not. Unknown outcomes are passed as missing values.

Follow the model month by month
-------------------------------

:func:`~kivi.monitoring.monitoring_table` gives one row per month: the applications, the known outcomes and their default rate, the AUC, Gini and KS among the known outcomes, and the PSI of the PDs against the eligible applicants of the development months:

>>> from kivi.monitoring import monitoring_table, stability_table
>>> outcome = stream["target"].where(approved & (stream["month"] <= "2025-09"))
>>> reference = eligible[eligible["month"] <= "2024-09"]
>>> report = monitoring_table(
...     stream_pd, stream["month"], outcome, reference_score=restored.probability(reference)
... )
>>> report.round(3)
         total  known  event  event_rate    auc   gini     ks    psi
period
2025-01   1852   1406    143       0.102  0.697  0.395  0.329  0.002
2025-02   1837   1406    143       0.102  0.678  0.355  0.290  0.006
2025-03   1858   1452    153       0.105  0.664  0.329  0.269  0.004
2025-04   1857   1406    150       0.107  0.667  0.334  0.282  0.007
2025-05   1865   1385    131       0.095  0.669  0.339  0.273  0.006
2025-06   1846   1377    151       0.110  0.644  0.288  0.211  0.004
2025-07   1863   1387    140       0.101  0.651  0.301  0.270  0.005
2025-08   1848   1374    133       0.097  0.703  0.405  0.333  0.004
2025-09   1874   1406    176       0.125  0.659  0.318  0.243  0.012
2025-10   1460      0      0         NaN    NaN    NaN    NaN  0.139
2025-11   1483      0      0         NaN    NaN    NaN    NaN  0.150
2025-12   1487      0      0         NaN    NaN    NaN    NaN  0.134

.. plot::
   :alt: Monthly applications and known outcomes, the Gini coefficient against its development value, and the PSI of the PDs with the 0.1 and 0.25 thresholds
   :caption: The monitoring report of 2025. The Gini of the known outcomes scatters around its development value; from October, the PSI of the PDs rises above 0.1.

   kt.figure_monitoring()

Until September the PSI stays below 0.02, and the Gini of the known outcomes scatters around its value on the development sample:

>>> from kivi.metrics import gini
>>> print(f"{gini(restored.probability(development), development['target']):.3f}")
0.353

The approved applicants of 2025 were chosen by the new cut-off rather than the vendor's, so their Gini is not expected to match exactly; a lasting fall would be the warning sign. From October, fewer applications arrive and the PSI rises to between 0.13 and 0.15: above 0.1, the usual threshold for a closer look, though below 0.25.

Find the cause
--------------

:func:`~kivi.monitoring.stability_table` gives the PSI of every characteristic in every month, on the groups of the specification:

>>> stability = stability_table(
...     restored.binning.cut(stream),
...     stream["month"],
...     reference_groups=restored.binning.cut(reference),
... )
>>> stability.round(3).tail(4).T
period          2025-09  2025-10  2025-11  2025-12
variable
age               0.005    0.022    0.011    0.027
income            0.003    0.016    0.026    0.021
debt_to_income    0.001    0.030    0.041    0.021
inquiries         0.002    0.016    0.014    0.015
housing           0.001    0.002    0.000    0.001
employment        0.002    0.007    0.006    0.006
incumbent_pd      0.006    0.182    0.189    0.192

.. plot::
   :alt: PSI of each characteristic by month in 2025, as a heat map
   :caption: PSI of each characteristic by month. Only ``incumbent_pd`` moves, from October.

   kt.figure_stability()

Only the vendor's PD has shifted. :func:`~kivi.stability.psi_table` shows which of its bins changed in December, and :func:`~kivi.stability.csi_table` how much each change moves the average score, with the points of the saved scorecard:

>>> from kivi.stability import csi_table, psi_table
>>> december = stream[stream["month"] == "2025-12"]
>>> before = restored.binning.cut(reference)["incumbent_pd"]
>>> after = restored.binning.cut(december)["incumbent_pd"]
>>> psi_table(before, after).round(3)
                  reference  current  reference_share  current_share    psi
bin
(-inf, 0.0304]         1017       14            0.037          0.009  0.037
(0.0304, 0.0377]       1008       25            0.036          0.017  0.015
(0.0377, 0.0541]       3051       56            0.110          0.038  0.077
(0.0541, 0.0793]       5038      189            0.181          0.127  0.019
(0.0793, 0.0961]       3033      222            0.109          0.149  0.013
(0.0961, 0.109]        2029      150            0.073          0.101  0.009
(0.109, 0.123]         2025      130            0.073          0.087  0.003
(0.123, inf]          10571      701            0.381          0.471  0.019
>>> shift = csi_table(before, after, restored.table.loc[["incumbent_pd"]])
>>> print(f"{shift['csi'].sum():.2f}")
-5.89

The three lowest bins, the applicants with a vendor PD below 5.4%, lost about two thirds of their share, and through the vendor's PD alone the average score of December is 5.9 points lower. The model is not wrong: it scores the applicants it now sees. The shift is a change of the business, which the lender takes up with pricing and marketing rather than by refitting the scorecard. The outcomes of the last quarter will show whether the PDs still hold.

Watch the characteristics
-------------------------

Where the outcomes are known, :func:`~kivi.monitoring.information_table` shows whether each characteristic still separates the defaults: the IV of every characteristic in every period, on the groups of the specification, with the WOE of that period. A month has about 140 defaults, too few for a steady IV, so count by quarter:

>>> from kivi.monitoring import information_table
>>> quarter = stream["month"].dt.asfreq("Q")
>>> information_table(restored.binning.cut(stream), outcome, quarter).round(3).T
period          2025Q1  2025Q2  2025Q3  2025Q4
variable
age              0.018   0.022   0.014     NaN
income           0.022   0.037   0.046     NaN
debt_to_income   0.138   0.061   0.062     NaN
inquiries        0.035   0.076   0.066     NaN
housing          0.009   0.007   0.002     NaN
employment       0.032   0.032   0.017     NaN
incumbent_pd     0.309   0.317   0.344     NaN

The fourth quarter has no known outcomes yet, so its IVs stay missing until its loans reach the end of their outcome window. In the first three quarters the vendor's PD remains the strongest characteristic, at 0.31 to 0.34. The 0.138 of ``debt_to_income`` in the first quarter is an unusually high value that the next two quarters, at about 0.06, do not repeat; as for the Gini, a fall that lasts over several quarters would be the warning sign.

Compare a quarter with the quarters before it, not with the IVs of the binning. Those come from the applicants that the vendor approved, and a scorecard lowers the IV of the characteristics it weighs among the applicants it approves: an applicant with a poor value of one of them is approved only with good values of the others. ``housing``, which the vendor's scorecard ignores and the new one weighs, has an IV below 0.01 among the applicants that the new cut-off approves, against this in the binning of the development sample:

>>> print(f"{restored.binning.tables['housing']['iv'].sum():.3f}")
0.110

.. admonition:: Simulation check
   :class: kivi-check

   The simulation knows the outcome of every applicant, also of those that the vendor declined. Among the eligible applicants of the development months that the new cut-off would approve, the IVs of each quarter are of the same size as in 2025, ``housing`` included:

   >>> chosen = reference[restored.grade(reference) <= "D"]
   >>> information_table(
   ...     restored.binning.cut(chosen), chosen["target"], chosen["month"].dt.asfreq("Q")
   ... ).round(3).T
   period          2024Q1  2024Q2  2024Q3
   variable
   age              0.037   0.039   0.014
   income           0.034   0.033   0.028
   debt_to_income   0.071   0.042   0.088
   inquiries        0.027   0.069   0.047
   housing          0.003   0.001   0.007
   employment       0.015   0.022   0.016
   incumbent_pd     0.327   0.343   0.357
