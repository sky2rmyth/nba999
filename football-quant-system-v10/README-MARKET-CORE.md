# Football V10 market core and baseline pipeline

Football V10 remains independent from NBA and CBA. It includes:
- Asian handicap, 1X2, totals and BTTS market evaluation.
- Dixon-Coles corrected Poisson score-grid simulation.
- Validated Asian quarter-line splitting into adjacent half lines, including half-win/half-loss/push settlement.
- Competition-specific pre-kickoff history fitting, market snapshot, simulation and SQLite archive through app.pipeline.

The pipeline retains each model-side candidate for later analysis but records markets as NO_BET / BASELINE_HOLD while odds-label calibration is unavailable.

**Release gate:** historical match scores and goal rates alone do not calibrate betting probabilities. Historical 1X2, Asian handicap and totals odds labels plus chronological out-of-sample calibration/backtesting are required before recommendations can be enabled. No betting hit-rate or ROI claim is made.

Run: python -m pytest -q from this package directory.
