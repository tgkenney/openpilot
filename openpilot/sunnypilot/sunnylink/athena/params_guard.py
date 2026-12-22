"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import re

# Parameters that should never be remotely modified
BLOCKED_PARAMS = {
  "AdbEnabled",
  "BluetoothAllowed",
  "BluetoothEnabled",
  "CompletedSunnylinkConsentVersion",
  "CompletedTrainingVersion",
  "DoReboot",  # manager exits at once, even onroad
  "DoShutdown",
  "DoUninstall",
  "GithubUsername",  # Could grant SSH access
  "GithubSshKeys",   # Direct SSH key injection
  "HasAcceptedTerms",
  "HasAcceptedTermsSP",
  "OnroadCycleRequested",      # Prevent remote cycle trigger
  "ParamsVersion",         # Device-managed version counter
}


# Write-only params: Sunnylink may set these, but getParams never returns the value.
# It returns SECRET_SET_MARKER when set (empty otherwise) so the UI can show "Configured".
SECRET_SET_MARKER = "__SECRET_SET__"
SECRET_PARAMS = {
  "NavMapboxToken": re.compile(r"pk\.[A-Za-z0-9._-]+"),
}


def is_local_param(key: str) -> bool:
  return key.startswith("SunnylinkLocal")
