:html_theme.sidebar_secondary.remove: true

.. rst-class:: kivi-home

Open-source credit risk analytics
=================================

.. container:: kivi-lead

   kivi is an open-source Python package for credit risk analytics. It covers a credit risk model from the features of the applicants to the scorecard, its calibration, its cut-offs and its policy rules, and follows the model after launch through monitoring, validation, regulatory capital and the expected credit loss of its loans.

.. container:: kivi-actions

   .. button-ref:: getting_started/quickstart
      :ref-type: doc
      :color: primary

   .. button-ref:: user_guide/risk_workflow
      :ref-type: doc
      :color: primary
      :outline:

   .. button-ref:: api
      :ref-type: doc
      :color: primary
      :outline:

.. code-block:: bash

   python -m pip install kivi

At a glance
-----------

Fit the bin edges of ``age`` on a reference sample, cut both samples with the same edges, then measure the WOE and IV of each bin and the PSI between the samples.

.. grid:: 1 1 1 2
   :gutter: 3
   :class-container: kivi-showcase

   .. grid-item::

      .. testcode::

         import pandas as pd
         from kivi.binning import bin_edges
         from kivi.datasets import load_bank
         from kivi.stability import psi_table
         from kivi.woe import woe_table

         data = load_bank()
         reference, current = data.iloc[:3000], data.iloc[3000:]

         edges = bin_edges(reference["age"], bins=5)
         before = pd.cut(reference["age"], edges)
         after = pd.cut(current["age"], edges)

         evidence = woe_table(before, reference["target"])
         stability = psi_table(before, after)

   .. grid-item::

      .. plot::
         :alt: WOE chart for age with the share of customers and the event rate per bin
         :caption: The WOE chart for ``age``, drawn from ``evidence``.

         kp.figure_quickstart_woe()

What kivi covers
----------------

Six steps take a project from the first applications to the loss allowance of the approved loans, and each step links to its guides. :doc:`user_guide/plotting` draws the results of every step, :doc:`user_guide/excel` exports formatted workbooks and multi-sheet reports, and :doc:`user_guide/risk_workflow` runs the main steps on the bundled bank data.

.. grid:: 1 1 2 3
   :gutter: 3
   :class-container: kivi-steps

   .. grid-item-card:: Prepare the variables

      Compute point-in-time features from transactions and repayment histories, profile the candidates, bin them and measure each bin by its WOE and IV.

      .. rst-class:: kivi-guides

      * :doc:`Time-window features <user_guide/features>`
      * :doc:`Univariate profile <user_guide/univariate>`
      * :doc:`Binning <user_guide/binning>`
      * :doc:`WOE and IV <user_guide/woe_iv>`

   .. grid-item-card:: Build the model

      Select the variables, infer the outcomes of rejected applicants and scale a logistic scorecard to points, or weigh the factors of an expert scorecard.

      .. rst-class:: kivi-guides

      * :doc:`Variable selection <user_guide/selection>`
      * :doc:`Reject inference <user_guide/reject_inference>`
      * :doc:`Scorecard <user_guide/scorecard>`
      * :doc:`Expert scorecards <user_guide/expert>`

   .. grid-item-card:: Evaluate and calibrate

      Measure how well the score ranks applicants, calibrate its PDs on a master scale and to a long-run default rate, and estimate the LGD and EAD.

      .. rst-class:: kivi-guides

      * :doc:`Model performance <user_guide/metrics>`
      * :doc:`Calibration <user_guide/calibration>`
      * :doc:`LGD and EAD <user_guide/lgd>`

   .. grid-item-card:: Decide

      Weigh every cut-off by its approval rate, loss and profit, and measure and search for the policy rules that decline applicants whatever their score.

      .. rst-class:: kivi-guides

      * :doc:`Credit strategy <user_guide/strategy>`
      * :doc:`Policy rules <user_guide/rules>`

   .. grid-item-card:: Deploy, monitor and validate

      Save the binning and the scorecard for production, compare every period with the development sample, and run the validation tests that supervisors ask for.

      .. rst-class:: kivi-guides

      * :doc:`Binning specifications <user_guide/spec>`
      * :doc:`Population stability <user_guide/psi>`
      * :doc:`Model monitoring <user_guide/monitoring>`
      * :doc:`Model validation <user_guide/validation>`

   .. grid-item-card:: Follow the loans

      Follow how the approved loans repay, compute the regulatory capital of their PDs, and estimate their lifetime PDs and IFRS 9 expected credit loss.

      .. rst-class:: kivi-guides

      * :doc:`Vintage and roll-rate analysis <user_guide/vintage>`
      * :doc:`Regulatory capital <user_guide/capital>`
      * :doc:`Lifetime PD and expected credit loss <user_guide/lifetime>`

Design principles
-----------------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Fit once, apply everywhere

      Edges, groupings, WOE tables, master scales and cut-offs are fitted on the development sample, applied unchanged to every later sample and saved as versioned JSON for production; see :doc:`api/compatibility`.

   .. grid-item-card:: Nothing silently dropped

      Missing values, special codes and unseen categories get a group of their own or raise an error, and count tables keep the raw counts next to the smoothed shares; see :doc:`api/conventions`.

   .. grid-item-card:: Sample weights throughout

      Binning, the metrics, the model fits and the reports take frequency weights, and integer weights count like repeated rows, except in quantile edges; see :ref:`sample-weights`.

   .. grid-item-card:: Point-in-time features

      By default, window and panel features use only what was known before each observation time, so no later event leaks into a feature.

   .. grid-item-card:: Reproducible results

      Scores are summed column by column, so identical applicants get identical scores on every computer, and every random step takes its own seed through ``rng``.

   .. grid-item-card:: Checked against references

      CI compares the algorithms with scikit-learn, SciPy and statsmodels, reproduces published tables such as the risk weights of Annex 5 of Basel II, and runs every example of both editions of this documentation; see :ref:`testing`.

Documentation
-------------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Getting started
      :link: getting_started/index
      :link-type: doc

      Install kivi and walk through a complete analysis of the bundled bank marketing data.

   .. grid-item-card:: Tutorial
      :link: tutorial/index
      :link-type: doc

      A credit scorecard project from the applications to the IFRS 9 loss allowance of the loans, in eleven chapters that use nearly every function of kivi.

   .. grid-item-card:: User guide
      :link: user_guide/index
      :link-type: doc

      One page per step of a risk model, with definitions, worked examples and how to read each result.

   .. grid-item-card:: API reference
      :link: api
      :link-type: doc

      Parameters, return values and examples for every public function, the conventions they share, what a release may change and a glossary of the terms.

   .. grid-item-card:: Release notes
      :link: release/index
      :link-type: doc

      What changed in each release, and how to migrate code written for 0.9 or 0.2.x.

   .. grid-item-card:: Development
      :link: development/index
      :link-type: doc

      How to set up a checkout, run the checks, write and translate the documentation and publish a release.

.. toctree::
   :hidden:

   getting_started/index
   tutorial/index
   user_guide/index
   api
   release/index
   development/index
