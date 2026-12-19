# NBA / CBA / Football Quant Systems

The canonical branch is `main`. Superseded V10/V11 sport branches are frozen rollback snapshots; new execution is only on `main`.

All three sports are maintained in this repository but are independent model systems. See [MODEL_REGISTRY.md](MODEL_REGISTRY.md) for canonical entry points, version policy, data isolation rules, and promotion status.

- NBA: `nba-quant-system-v10/`
- CBA: `cba-quant-system-v10/`
- Football: `football-quant-system-v10/`

Do not use legacy root `nba-quant-system/` as a V11 prediction entry point. Do not treat successful workflow execution as model validation.
