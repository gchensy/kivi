Population stability index
==========================

.. module:: kivi.stability

Measure how far a distribution has shifted between two samples. :func:`~kivi.stability.psi_table` and :func:`~kivi.stability.psi` give the population stability index, :func:`~kivi.stability.csi_table` gives the change of a scorecard's average points that the shift causes, and :func:`~kivi.stability.comparison_table` puts the shares, PSI and, with targets, the event rates, WOE, IV and lift of two samples side by side.

See :doc:`/user_guide/psi` for examples and the usual thresholds.

.. autosummary::

   psi_table
   psi
   csi_table
   comparison_table

.. autofunction:: psi_table

.. autofunction:: psi

.. autofunction:: csi_table

.. autofunction:: comparison_table
