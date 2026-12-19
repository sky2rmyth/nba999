# V11 chronological calibration audit

This is a research-only tool. It does not change production V11 probabilities or enable betting recommendations.

## Input contract

Create one JSONL row per **unique event and market** with:
- `event_id`: stable fixture ID
- `event_time`: ISO-8601 timestamp with timezone
- `market`: isolated market name (for example `moneyline`, `spread`, `total`, `1x2`, `asian_handicap`)
- `probability`: V11 pre-match probability for the selected side
- `outcome`: `1`/`win` or `0`/`loss` for that same selected side
- optional `market_probability`: no-vig probability for the same side, same event and same frozen price
- optional `odds`: executable decimal price actually available at the prediction timestamp

Do not export one row per bookmaker. First aggregate to one selected price / no-vig benchmark per event-market, or the audit will reject duplicate event-market keys. Push and split-line settlements must be excluded from binary calibration rows and separately settled for ROI.

## Run

From this sport's system directory:

```bash
PYTHONPATH=. python -m app.v11_calibration_audit data/v11-calibration-input.jsonl --output data/v11-calibration-report.json
PYTHONPATH=. pytest -q
```

## Method and safeguards

- Sort by event timestamp; first 70% is the Platt-fitting period and later 30% is untouched evaluation.
- Platt scaling is a one-dimensional logistic map over the raw probability logit.
- Report raw and calibrated Brier score, log loss and 10-bin ECE; compare with a same-event no-vig market baseline when supplied.
- Report paired Platt-minus-market Brier differences and flat-stake ROI with deterministic 2,000-resample event-level bootstrap 95% intervals. The input contract enforces one event-market row, so bookmaker quotes cannot be counted as separate bootstrap clusters.
- Reject duplicate event-market rows and timestamps without timezone.
- If fewer than 100 training or 50 later test events exist for a market, return `NOT_CALIBRATED_INSUFFICIENT_SAMPLE`.
- Every output remains `RESEARCH_ONLY_NOT_PROMOTED`; no production model is changed by this audit.
- ROI shown is descriptive only. Before promotion, require event-cluster bootstrap confidence intervals, walk-forward folds, market-specific settlement checks, executable-price verification, and evidence of improvement over the no-vig market baseline.

NBA, CBA and football copies are maintained independently. Never mix their data, calibrators, thresholds or ledgers.
