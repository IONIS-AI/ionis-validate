"""
cli.py — IONIS Validation CLI entry point

Dispatches subcommands to the appropriate runner module.
Works on Windows, Mac, and Linux.

Usage:
  ionis-validate test
  ionis-validate predict --tx-grid FN20 --rx-grid IO91 --band 20m ...
  ionis-validate custom my_paths.json
  ionis-validate report
  ionis-validate info
"""

import importlib
import sys


COMMANDS = {
    "test":    "ionis_validate.tests.run_all",
    "predict": "ionis_validate.tests.run_predict",
    "custom":  "ionis_validate.tests.run_custom",
    "report":  "ionis_validate.tests.run_report",
    "info":    "ionis_validate.tests.run_info",
    "ui":      "ionis_validate.ui.app",
}

USAGE = """\
ionis-validate — IONIS V22-gamma + PhysicsOverrideLayer Validation Suite

Usage:
  ionis-validate <command> [options]

Commands:
  test       Run the validation suite: 28 graded tests (17 KI7MT + 11 TST-900)
  predict    Predict SNR for a single HF path (with PhysicsOverrideLayer)
  custom     Run batch predictions from a JSON file (--example for demo)
  report     Generate a beta test report for GitHub Issues
  info       Show model and system information
  ui         Launch browser-based validation dashboard

Examples:
  ionis-validate test
  ionis-validate predict --tx-grid FN20 --rx-grid IO91 --band 20m --sfi 150 --kp 2 --hour 14 --month 6 --day-of-year 172
  ionis-validate custom --example
  ionis-validate custom my_paths.json
  ionis-validate info

https://github.com/IONIS-AI/ionis-validate
"""


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "help"

    if command in ("help", "--help", "-h"):
        print(USAGE)
        sys.exit(0)

    if command == "--version":
        from ionis_validate import __version__
        print(f"ionis-validate {__version__}")
        sys.exit(0)

    if command not in COMMANDS:
        print(f"Unknown command: {command}\n")
        print(USAGE)
        sys.exit(1)

    # Strip the subcommand from argv so argparse in the target module
    # sees only its own arguments
    sys.argv = [sys.argv[0]] + sys.argv[2:]

    module = importlib.import_module(COMMANDS[command])
    sys.exit(module.main() or 0)
