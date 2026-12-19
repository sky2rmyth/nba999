# CBA V10 — 独立研究与预测系统

本分支从历史基准 `0efa891a365e8906929fc16eef3cd4f2879348fb` 独立建立，不继承 NBA V10 分支的模型参数、训练样本、预测记录或数据库。

## 独立引擎
- `app/score_model.py`：CBA 专用节奏与攻防效率得分基线；所有球队统计和联赛基准均需显式输入。
- `app/market_simulation.py`：独立 Monte Carlo，统一样本计算让分/受让和大小分概率。
- `app/decision.py`：去水、双边 edge/EV；两边都评估，不达阈值则 NO_BET。
- `app/page_snapshot.py` 与 `app/dataset_store.py`：CBA 专属页面数据与追加式审计存储。
- `app/pipeline.py`：页面快照→得分参数→模拟→双边评估→预测存档的端到端流程。
- `app/evaluation.py`：冻结盘口结算、时间顺序 walk-forward、Brier、Log Loss、ROI、最大回撤和有收盘线时的 CLV。
- `app/history.py`：从显式历史比分和回合数构建 CBA 球队/联赛参数，只使用目标比赛开赛前的数据。
- `run_cba_prediction_from_history`：历史参数拟合后直接进入预测和归档流程。

## 盘口安全门
让分线必须标准化为 `home_spread`：负数代表主队让分，正数代表客队让分。页面提取端必须经过主客队、盘口列标签、让球球队名称和同页数据交叉核验后，才可设置 `direction_verified=true`。缺失或未验证时跳过让分推荐，不猜方向。

## 重要限制
当前得分模型是透明基线，不是已训练模型。球队节奏、攻防效率、联赛均值、主场优势等必须来自真实 CBA 数据。历史参数拟合、时间序列 walk-forward、概率校准和 ROI 回测完成前，不得将基线概率宣传为经过验证的实战模型。Moneyline 当前只保留页面数据，不做模拟推荐。

## 隔离原则
仅接受 CBA 数据；NBA 与足球数据拒绝写入。CBA 快照、盘口规范、模型版本、模拟器、数据库和评估结果均独立。


## Independent append-only archive (V10)

- Page captures are stored under `data/page-captures/*.json`; capture-import workflows append idempotently to `data/market-history/` (snapshots, bookmaker observations and historical result labels).
- `DatasetStore.save_prediction` emits an immutable JSON event under `data/events/predictions/`. Each record retains the complete model output, market recommendation/decision, Monte Carlo run count and seed, simulation outputs and score parameters.
- `DatasetStore.settle` emits a separate immutable event under `data/events/settlements/`. Corrected post-game results create a new event; the SQL settlement table is the latest-state projection while the JSONL event history remains append-only.
- The `cba-v10-prediction-settlement-ledger.yml` workflow consumes pushed event files and appends them to `data/history/prediction-ledger.jsonl` and `data/history/settlement-ledger.jsonl`. Re-imports are idempotent; conflicting reuse of an event ID is rejected.
- Model training is intentionally manual-dispatch only. No model upgrade is authorized merely because new captures arrive; first validate labels, settlement coverage, leakage controls, calibration and walk-forward performance.

Runtime note: event JSON files must be committed/pushed to this branch for the GitHub Actions ledger workflow to run. The V10 dataset store creates those files when its prediction/settlement methods execute; it does not silently claim a GitHub commit.

### Verified live-capture status (2026-12-18)

The real Titan007 CBA capture for event `743765` is committed under `data/page-captures/2026-12-18/`. The append-only ledger contains 1 snapshot, 44 bookmaker market observations, and 10 page-reported historical result rows. The historical spread-direction audit passed 10/10 checks for this capture.
