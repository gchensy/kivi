Development
===========

This section is for contributors. This page sets up a checkout and describes the checks and the rules for pull requests. :doc:`documentation` describes how the documentation is organized, written and translated, and :doc:`releasing` how a version is published.

Set up
------

Clone the repository and install it in editable mode with the test, documentation and lint dependencies, then install the pre-commit hook.

.. code-block:: bash

   git clone https://github.com/gchensy/kivi.git
   cd kivi
   python -m pip install -e '.[test,docs,lint]'
   pre-commit install

Build and verify
----------------

.. code-block:: bash

   ruff check .
   ruff format --check .
   python -m pytest
   python -m sphinx -W -b doctest docs docs/_build/doctest
   python docs/build.py

ruff checks the code against the rules in ``pyproject.toml`` and formats it. The pre-commit hook runs it before every commit, and the ``build`` check runs it on every pull request. A second job runs the tests with the oldest NumPy and pandas versions that kivi supports.

The doctest builder runs every example in these pages and in the docstrings. The HTML build writes English and simplified Chinese editions under docs/_build/html. API signatures come from the installed package.

.. _testing:

How kivi is tested
------------------

kivi re-implements its algorithms on NumPy and pandas instead of wrapping other libraries, so its tests compare them with independent references:

* ``tests/test_reference.py`` compares the decision-tree splits, the isotonic and Platt calibrations, the logistic fits, the DeLong variance, the t-tests and Somers' D of the validation tests, the survival curves, the quantiles and integrals of the capital functions, the robust standard errors of the fractional logit and quasi moment matching with scikit-learn, SciPy and statsmodels, on live calls in every CI run.
* Libraries that are no test dependency are represented by values that they computed: the expected maximum profit of empulse, the optimal binning of optbinning, and incomplete beta functions and binomial tails from mpmath.
* Published tables are reproduced: the 152 risk weights of Annex 5 of Basel II, and the most prudent estimates of Pluto and Tasche and of Tasche (2013).
* The tests assert raw counts, shares and values calculated by hand, and check that integer weights give the results of repeated rows. Every example of the English and Chinese documentation runs as a doctest. CI runs the tests on the oldest NumPy and pandas versions that kivi supports and on the newest Python, and requires a branch coverage of 99%.

Pull requests
-------------

Branch from the latest master and keep one topic per pull request. The master branch accepts changes only through pull requests, and only after the ``build`` check of the ``Documentation`` workflow has passed on a branch that is up to date with master. Every pull request is therefore tested together with everything merged before it. To update a branch, merge master into it. Merged branches are deleted automatically.

Pull requests that edit the same files are merged one after the other rather than developed in parallel. Two kinds of file change in almost every pull request and are set up so that they rarely conflict:

* Release notes. Describe each user-facing change as a bullet item in a new file ``docs/release/unreleased/<topic>.<category>.rst``, where the category is ``new``, ``changed``, ``fixed`` or ``removed``. Do not edit :doc:`/release/index` itself: the files appear there under the Unreleased heading.
* The translation catalog. When a merge or rebase stops on a conflict in ``kivi.po``, run ``python docs/build.py --merge-po``. It compares each entry with the merge base, keeps the translation of the side that changed it and adds the strings that are new after the merge. Where both sides changed or added an entry in different ways, a translation that is neither empty nor fuzzy beats one that is. Of two such translations it keeps that of ``HEAD``, which during a rebase is the upstream branch, and lists the entry. It also lists the entries whose translation one side changed while the other side removed or reworded the text: apply the change to the reworded text as well. Check the listed entries and translate the new strings, then add the catalog to the commit.

A pull request that adds a module therefore only adds files: the module, its tests, a user guide page, an API page in ``docs/api/`` and a release note. The API reference and the user guide pick up new pages automatically. The pages that describe the whole library are updated together after a group of such pull requests has merged, as :doc:`documentation` describes.

.. toctree::
   :hidden:

   documentation
   releasing
   legacy_review
