# CBA V10 market-core repair

CBA-only market contract and simulation helpers. This package intentionally imports no NBA modules or model artifacts.

Run: `python -m unittest discover -s tests -v` from this package directory.

Spread convention: additive home handicap; negative = home lays points. The raw page favorite and magnitude must be retained and independently verified before normalization. This is a core repair, not production promotion; historical CBA odds labels and full pipeline integration remain release gates.
