# Forecast calibration milestone

Status: prepared; full execution blocked. No new forecast or profit result is claimed.

The registered study compares the current fixed forecasts with recent-data
calibration at DA, IDA2 and IDA3, separately and together. It retains two-day
planning, the original second-day point forecast and the 2 MWh recovery setting.
The combined-market window uses matched opening and closing charge.

The preparation, replay and reporting entry points are:

- `experiments/forecast_calibration_prepare.py`
- `experiments/forecast_calibration_study.py`
- `experiments/forecast_calibration_report.py`

Automatic approval review stopped execution because it reported an HTTPS
telemetry request to an unverified host with an unknown payload. Replacing the
solver with local HiGHS and blocking Python socket calls did not clear the
reported request. The source and destination remain unverified. Do not retry the
full experiment until this is resolved.

The local solver also selected different frozen-forecast dispatches from the
published solver. The study therefore uses a paired local frozen control and
records its difference from the published baseline separately. It does not
attribute solver-related differences to calibration.

Seventeen focused tests passed. They cover publication-time filtering, exclusion of
the decision day's outcome, isolated market changes, matched charge boundaries,
numeric settlement charges, paired solver controls and rejection of Python network events. The default
model, README and settlement reconciliation edits remain unchanged.
