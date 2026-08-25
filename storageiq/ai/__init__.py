"""The analytical layer: staleness, clustering, forecasting, anomaly, advice.

Every model here has three properties, and they are not negotiable:

* **It degrades.** Too few files, too short a history, a missing library, no
  local model - each has a defined fallback, and the result says which path it
  took. Nothing in this layer can fail a scan.
* **It reports its own confidence.** A staleness score computed under
  `noatime` is a weaker claim than the same number under `strictatime`, and
  the user is told which they are looking at.
* **It never invents a byte figure.** Arithmetic on sizes happens in Python
  against the scan's own rows. Models rank, classify and explain.
"""
