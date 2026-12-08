Installation
============

kivi requires Python 3.11 or newer, NumPy 1.24 or newer and pandas 2.0 or newer. pip installs NumPy and pandas automatically. From kivi 1.0, a minimum version rises only in a minor release, announced in the notes of the release before; see :doc:`/api/compatibility`.

.. tab-set::

   .. tab-item:: PyPI

      Install the latest release:

      .. code-block:: bash

         python -m pip install kivi

   .. tab-item:: GitHub

      Install the development version directly from the repository:

      .. code-block:: bash

         python -m pip install "git+https://github.com/gchensy/kivi"

   .. tab-item:: Local checkout

      Clone the repository and install it from the checkout:

      .. code-block:: bash

         git clone https://github.com/gchensy/kivi.git
         cd kivi
         python -m pip install .

Check the installed version:

.. code-block:: bash

   python -c "import kivi; print(kivi.__version__)"

The charts of :mod:`kivi.plotting` need matplotlib 3.7 or newer. Install it together with kivi through the ``plot`` extra; the other modules never import matplotlib unless you embed figures with :mod:`kivi.excel`.

.. code-block:: bash

   python -m pip install "kivi[plot]"

Excel report export in :mod:`kivi.excel` needs xlsxwriter 3.1 or newer through the ``excel`` extra. Combine both extras to embed :mod:`kivi.plotting` charts inside Excel reports:

.. code-block:: bash

   python -m pip install "kivi[excel]"
   python -m pip install "kivi[excel,plot]"

To work on kivi itself, use an editable install with the test and documentation dependencies. See :doc:`/development/index`.

.. note::

   The 0.2.x releases have a different API. Read :doc:`/release/migration` before upgrading existing code.
