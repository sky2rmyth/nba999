# CBA V10 market core and baseline pipeline

CBA V10 is an independent CBA-only package; it imports no NBA model or market modules.

It includes:
- Additive home-handicap convention (negative = home gives points), with raw page direction verification.
- Reproducible CBA score Monte Carlo.
- Full-stake quarter-line settlement by splitting .25/.75 lines into adjacent half lines.
- Push-aware two-sided no-vig edge and EV evaluation.
- Pre-event history fitting, snapshot capture, simulation and SQLite archive through app.pipeline.

The pipeline preserves the model's diagnostic candidate but archives every evaluated market as NO_BET / BASELINE_HOLD.

**Release gate:** CBA historical score history is not the same as historical odds labels. Until spread/total odds labels and out-of-sample betting calibration are available, the score baseline is not permitted to issue betting recommendations. No ATS/total hit-rate or ROI claim is made.

Run: python -m pytest -q from this package directory.
