# Canonical model registry — V11 integrated

The default `main` branch is the single canonical integration target for all three independent sports models.

## Canonical layout

| Sport | Package | Prediction workflow | Tests / research workflow |
|---|---|---|---|
| NBA | `nba-quant-system-v10/` | `nba-v11-predict.yml` | `nba-v11-settlement-ledger.yml`, `nba-v11-tests.yml`, `nba-v11-research.yml`, `nba-v11-market-calibration.yml` |
| CBA | `cba-quant-system-v10/` | `cba-v11-predict.yml` | `cba-v11-settlement-ledger.yml`, `cba-v11-tests.yml`, `cba-v11-research.yml` |
| Football | `football-quant-system-v10/` | `football-v11-predict.yml` | `football-v11-settlement-ledger.yml`, `football-v11-tests.yml`, `football-v11-research.yml`, `football-v11-market-validation.yml` |

## Isolation rules

- The three sport packages retain independent source code, datasets, feature pipelines, model artifacts, simulations, settlement logic, and archives.
- No training rows, market labels, calibrators, or weights may cross sports.
- Every prediction must record sport, package/model version, code commit, event ID, market, line, price, source snapshot, decision time, probability provenance, and settlement status.
- A workflow success means execution succeeded; it does not mean the model is promoted or profitable.
- Current V11 outputs remain research/directional-only unless the sport/market model card explicitly records a passed promotion gate. Default decision remains NO_BET when market calibration or sign verification is missing.

## Package path versus model version

The package directory suffix `-v10` is retained for internal path compatibility with the existing scripts and data layout. It does **not** identify the active model version. The active candidate identifiers, workflow names, and each prediction record's `model_version` field determine the model version; the current candidate family is V11.

## Version naming

- V10 score baselines are retained as baselines and historical comparators.
- V11 is the current experimental candidate family for each sport, not an assertion that every market is production-ready.
- V11.1 and later are candidate revisions inside the relevant sport package. Never create a new top-level model version without updating this registry and the corresponding model card.
- Shadow/research runs are separate from page-capture predictions and must never be labeled as production inference.

## Canonical entry points

- NBA: `nba-quant-system-v10/scripts/run_prediction.py`
- CBA: `cba-quant-system-v10/scripts/run_prediction.py`
- Football: `football-quant-system-v10/scripts/run_prediction.py`

The `v11/integrated` branch is retained as a frozen integration snapshot; all new prediction, settlement, and research workflows now target `main`. The three prediction workflows are deliberately named by sport to avoid the old same-name `predict.yml` collision. Each prediction workflow also appends the page's bookmaker observations to that sport's idempotent market-history ledger; settlement workflows separately turn verified final scores into frozen-line settlement records. They all target the `main` branch and only respond to their own package's page-capture paths or explicit workflow dispatch.


## Shared archive

The root `archive-write.yml` and `scripts/github_archive.py` are a human-readable, multi-sport append-only audit archive. They are not a model-training source and do not replace the sport-specific SQLite/JSONL prediction, market-history, and settlement archives.

## New capture intake

Automatic page-capture prediction is restricted to new files placed under the sport-specific inbox:
- NBA: `nba-quant-system-v10/data/page-captures/inbox/*.json`
- CBA: `cba-quant-system-v10/data/page-captures/inbox/*.json`
- Football: `football-quant-system-v10/data/page-captures/inbox/*.json`

Existing page-capture history is retained but is never automatically replayed. Only new JSON captures placed in the sport-specific inbox trigger automatic prediction. Manual workflow dispatch remains available for an explicitly selected capture path. This prevents old snapshots, smoke fixtures, and incomplete historical captures from being mistaken for new prediction requests.

## Frozen branch policy

The superseded `v10/nba-independent`, `v10/cba-independent`, `v10/football-independent`, `v11/nba-experiments`, `v11/cba-experiments`, `v11/football-experiments`, and `v11/integrated` branches are retained only as rollback/history snapshots. Their root GitHub Actions workflows have been disabled or removed; no active workflow on `main` checks them out or writes archives to them. All new captures, predictions, market-ledger updates, settlements, and research jobs target `main`.

## Legacy isolation

The pre-V11 Supabase-era NBA package and its manual/scheduled workflows are moved under `archive/` and are not active GitHub Actions workflows. Their source is retained for historical recovery only. Do not use them for new predictions.

## Cleanup policy

Historical records, snapshots, settlement ledgers, and model artifacts are retained. The legacy NBA V1 source is preserved under `archive/`; the six superseded V10/V11 sport branches are disabled and retained as rollback references. Branch refs themselves remain present, but active execution is consolidated on `main`. Duplicate shared workflow names are not used; the sport-specific workflows above are canonical.
