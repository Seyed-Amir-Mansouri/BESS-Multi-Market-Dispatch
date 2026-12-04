"""Actionable messages shared by the owner backtest command and dashboard."""

import re
from urllib.error import URLError
from zipfile import BadZipFile


class BacktestError(ValueError):
    def __init__(self, message, action):
        super().__init__(message)
        self.action = action


def describe_error(error, *, phase="preparing"):
    message = str(error).strip() or type(error).__name__
    if isinstance(error, BacktestError):
        return message, error.action
    if isinstance(error, FileNotFoundError):
        filename = getattr(error, "filename", None)
        message = f"Input file or folder could not be found ({filename})." if filename else message
        return message, "Check the path in Market data. Choose an existing file or folder, then check the selected dates again."
    if isinstance(error, PermissionError):
        return message, "Close the file in other apps and check that this workspace can read the archive and save run files. Try a local writable folder."
    if isinstance(error, BadZipFile):
        return "The continuous intraday ZIP could not be opened.", "Download the original OMIE trades ZIP again and select it without extracting or editing its contents."
    if isinstance(error, URLError) or re.search(r"HTTP (\d{3})", message):
        if re.search(r"HTTP (401|403)", message):
            return message, "Check that the provider granted access and that your ESIOS token is set in the process that launched the dashboard. Restart the dashboard after setting it."
        return message, "Check your network connection and the provider’s file availability. Retry the download or select a local copy."
    if isinstance(error, ModuleNotFoundError):
        return message, "Install the project’s analysis and aFRR extras in the same Python environment that runs the dashboard."
    if isinstance(error, (KeyError, TypeError)):
        return message, "Check the archive format and headers against the data guide. Start from the dashboard’s exported request if you are editing a configuration file."
    if "charge" in message.lower() or "solver" in message.lower() or "infeasible" in message.lower():
        return message, "Review the power limits and opening and closing charge. Use a reachable closing target, extend the date range if needed, or use HiGHS if a Gurobi license is unavailable."
    if phase == "preparing":
        return message, "Review the inputs and dates in Market data and Forecast history. Run Check selected dates before retrying."
    return message, "Try a shorter verified date range. If the error repeats, share the run log and exported request with support."
