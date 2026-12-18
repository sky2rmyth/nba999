# NBA V10 market-core repair

This commit adds a sport-local market contract, two-way score simulation, frozen-line spread/total settlement (including quarter lines), no-vig pair probabilities and EV/edge gating.

Run: `python -m unittest discover -s tests -v` from this package directory.

Important: this is a tested core component, not yet a production release. The prediction pipeline must call these functions and persist each snapshot/simulation/prediction before NBA V10 can be promoted. No historical ATS/total odds labels are currently available, so no betting hit-rate or ROI claim is made.

Spread convention: additive home handicap; negative = home lays points. Store the source-page favorite team and magnitude, then normalize once and retain both values.
