# Football V10 page snapshot contract

- Each capture is append-only and contains snapshot/event IDs, competition, kickoff, home/away teams, source URL, market label, line, decimal odds, capture time and missing fields.
- `home_handicap` is added to home goals: negative means home gives goals; positive means away gives goals. Raw webpage sign is not portable across websites.
- The extractor may set `direction_verified=true` only after cross-checking home/away labels, handicap team, market column labels and corroborating bookmaker rows. Default false; unverified handicap is never recommended.
- Opening, live and closing are distinct snapshots; never overwrite prior prices.
- 1X2 requires all three prices. Totals and BTTS require both sides. Missing sides are archived but not evaluated.
- Poisson/Dixon-Coles parameters use only games strictly before kickoff. No missing score, xG or possession field is invented.
- Predictions store frozen line, odds, model version, code commit, simulation count and seed. Settlement uses the frozen line.
- Report sample size, hit rate interval, Brier, Log Loss, calibration, ROI, drawdown and CLV only when a comparable close exists.
