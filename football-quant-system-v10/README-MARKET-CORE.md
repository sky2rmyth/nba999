# Football V10 market-core repair

Football-only Asian handicap, 1X2, totals settlement, Poisson score-grid probabilities, no-vig normalization and EV/edge gate. No basketball modules or artifacts are imported.

Run: `python -m unittest discover -s tests -v` from this package directory.

Asian handicap convention: additive home-goal handicap; negative = home lays goals. Quarter lines split into two half stakes. Source raw notation must be retained alongside normalized handicap. This commit is not production promotion; historical Asian handicap odds, calibration and end-to-end archive integration remain release gates.
