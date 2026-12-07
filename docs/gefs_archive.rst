.. _gefs-archive:

GEFS Archive
############

Archived forecasts from NOAA's
`Global Ensemble Forecast System (GEFS) <https://www.ncei.noaa.gov/products/weather-climate-models/global-ensemble-forecast>`_
are available
via `this AWS bucket <https://registry.opendata.aws/noaa-gefs/>`_.

Currently, only a limited amount of data are available from the following grib ``typeOfLevel`` filters are available:

* ``isobaricInhPa`` see available pressure levels below

* ``surface``

* ``heightAboveGround``


Resolution
----------

Choose with the source option ``resolution``. Both resolutions are only
available for ``t0 >= 2020-09-23T12``.

* ``0p50`` (default): 0.5 degree ``pgrb2a`` / ``pgrb2b`` files. All variables and
  pressure levels below.
* ``0p25``: 0.25 degree ``pgrb2s`` files. Only ``sp``, ``orog``, ``t2m``, ``d2m``,
  ``r2``, ``u10``, ``v10``, ``pwat``, ``prmsl``.

Use ``0p25`` only for those variables at higher resolution; otherwise use ``0p50``.
With ``0p25``.


Available Pressure Levels
-------------------------

.. include:: levels.gefs.rst


Available Variables
-------------------

Variables for ``resolution: 0p50``:

.. include:: variables.gefs.rst
