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

Automatic approval review identified PowerShell startup usage telemetry to
`dc.services.visualstudio.com`. The shell's telemetry client was confirmed enabled
and pointed to that destination. A process-level telemetry switch is too late to
prevent the startup request. Python network guards also cannot stop a request
made by the parent shell. Security checks remain enabled.

The documented fix is to set the user environment variable
`POWERSHELL_TELEMETRY_OPTOUT=1` before the shell starts. This session cannot save
user environment variables because registry access is denied. On the PC, run
`setx POWERSHELL_TELEMETRY_OPTOUT 1` in Command Prompt, then fully close and reopen
the execution app. Verify that a fresh process sees the opt-out before retrying.

The original Gurobi solver was restored after the blocker was identified as shell
telemetry. The original control must reproduce before a calibration comparison
is accepted. No solver-related difference is attributed to calibration.

Seventeen focused tests passed. They cover publication-time filtering, exclusion of
the decision day's outcome, isolated market changes, matched charge boundaries,
numeric settlement charges, paired solver controls and rejection of Python network events. The default
model, README and settlement reconciliation edits remain unchanged.
