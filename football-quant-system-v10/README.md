# Football V10 — 独立足球量化模型

本目录与 NBA V10、CBA V10 完全隔离：独立页面契约、球队参数、泊松模型、比分模拟、盘口评估、SQLite 历史库、回测与 CI。当前位于独立分支 `v10/football-independent`。

## 首期市场
- 1X2：主胜、平局、客胜，三项完整评估。
- 大小球：Over/Under 双边评估，显式处理走盘。
- 亚洲让球：标准化为 `home_handicap`（加到主队进球数），方向未验证时禁止推荐。
- BTTS：双方进球/至少一方不进球。

- `app/history.py`：从赛前历史赛果拟合球队攻防强度和联赛主客场进球均值。
- `app/consensus.py`：仅对相同市场、相同盘口线、相同时间点的多家公司赔率去水后求共识，不混合不同盘口。
- `app/pipeline.py`：历史拟合→Dixon–Coles 模拟→1X2/大小球/亚洲让球/BTTS 双边评估→SQLite 存档。
- `app/evaluation.py`：冻结盘口结算、时间序列 walk-forward、Brier、Log Loss、ROI 和回撤。

- `app/competition.py`：赛事分类注册表、别名识别和模型路由；未知赛事自动 HOLD。
- `data/competition-taxonomy.md`：联赛、国内杯赛、洲际俱乐部赛事、国家队大赛、预选赛和友谊赛的分类规则。
- 页面快照保存 competition_id、season、stage、leg、venue 和 neutral_venue；历史训练只取完全相同 competition_id 的赛前数据，不够样本则暂停推荐。

## 模型路线
球队攻防强度与联赛进球均值生成主客队期望进球；独立泊松比分矩阵叠加 Dixon–Coles 低比分修正；从修正后的联合比分分布进行 Monte Carlo 抽样。模型参数必须来自目标开赛时间之前的真实比赛数据。

## 纪律
不把原始网页正负号直接当成主客方向；跨网站符号必须结合球队名称、市场标签、让球方和其他公司数据核验。缺数据不臆造；opening/live/closing 每次快照追加保存。所有盘口方向双边比较，低于 edge/EV 门槛则 NO_BET。赛后按预测时冻结盘口结算；按时间顺序 walk-forward，不能随机打乱未来数据。

当前实现是透明基线，不代表已用真实历史数据训练或实战验证。

## 历史数据训练启动（新增）
- 数据来源审计见 data/historical-data-sources.md。未确认 ML 权利的文件禁止导入；不自动抓取、不绕过付费墙、不擅自购买。
- 取得许可的数据先转换成 data/canonical-matches-template.csv 与 data/canonical-odds-template.csv 对应的规范字段。
- 导入入口：app/historical_import.py 的 import_csv；必须显式传入 ml_authorized=True 和 expected_source_id。
- SQLite 会保存赛果、赛前赔率、原始行、文件 SHA-256 和导入审计；内容哈希去重。
- app/historical_import.py 的 load_history_games(database, competition_id, before) 只返回同一 competition_id 且严格早于开赛时间的历史赛果。run_football_prediction(..., historical_games=None) 可直接从该库读取；样本不足时保持 HOLD。
- 当前提交的是接入/审计/导入基础设施。仓库没有已下载的授权历史数据，真实训练尚未发生，禁止将此状态标注为模型已训练。


## 首轮真实历史训练结果（V10.2，2026-12-18）

- 数据：OpenFootball CC0 完赛赛果 **10,610 场**，英超/西甲/德甲/意甲/法甲，2020/21 至 2025/26（2025/26 当前源数据不完整，只纳入已有完赛比分）。
- 验证：从 2023-07-01 起 expanding walk-forward；每场只使用比赛日期之前的历史数据，同一比赛日全部排除；有效测试样本 **5,027 场**。
- 1X2 三项最大概率方向命中率 **52.79%**，Brier **0.5843**，Log Loss **0.9810**。同样本滚动联赛频率基线命中率 43.98%，Brier 0.6464，Log Loss 1.0683。
- 大小球 2.5 方向命中率 **57.79%**，Brier **0.4829**，Log Loss **0.6757**；滚动频率基线命中率 55.26%，Brier 0.4916，Log Loss 0.6847。
- BTTS 命中率 **55.34%**，略低于滚动频率基线 56.10%；目前不作为优势市场。
- TipsAudit 独立 1X2 市场概率基准：9,594 场、最大概率方向命中率 51.58%；数据期不同，不能与本模型作同周期直接比较。

**重要限制：** 上述命中率是比分概率分类回测，不是实际投注命中率或 ROI。当前 CC0 赛果集没有历史亚洲让球/大小球盘口，也没有可配对的赔率，因此 AH、EV、ROI、CLV 尚未训练/验证。模型目前是可复现的联赛级基线，不应标为已达到实战盈利标准。日期来源只有比赛日而非精确开球时刻，故回测采取同日全排除的保守防泄漏处理。

训练脚本：`app/train_model.py`。训练输出：`data/trained-model-v10.2.json` 与 `data/training-report-v10.2.json`。


## Independent append-only archive (V10)

- Page captures are stored under `data/page-captures/*.json`; capture-import workflows append idempotently to `data/market-history/` (snapshots, bookmaker observations and historical result labels).
- `DatasetStore.save_prediction` emits an immutable JSON event under `data/events/predictions/`. Each record retains the complete model output, market recommendation/decision, Monte Carlo run count and seed, simulation outputs and score parameters.
- `DatasetStore.settle` emits a separate immutable event under `data/events/settlements/`. Corrected post-game results create a new event; the SQL settlement table is the latest-state projection while the JSONL event history remains append-only.
- The `football-v10-prediction-settlement-ledger.yml` workflow consumes pushed event files and appends them to `data/history/prediction-ledger.jsonl` and `data/history/settlement-ledger.jsonl`. Re-imports are idempotent; conflicting reuse of an event ID is rejected.
- Model training is intentionally manual-dispatch only. No model upgrade is authorized merely because new captures arrive; first validate labels, settlement coverage, leakage controls, calibration and walk-forward performance.

Runtime note: event JSON files must be committed/pushed to this branch for the GitHub Actions ledger workflow to run. The V10 dataset store creates those files when its prediction/settlement methods execute; it does not silently claim a GitHub commit.

### Verified live-page parser status (2026-12-18)

The Titan007 football parser was exercised against a browser-captured table from event `2993909` (弗洛西诺尼 vs 拉齐奥). It recognizes 15 bookmaker rows across opening/live timing and normalizes 90 observations: 30 1X2, 30 Asian-handicap, and 30 totals. The archived observation ledger contains these 90 rows.

Important safety gates: the parser preserves each raw bookmaker row; Asian-handicap side direction remains `direction_verified=false` until corroborated against historical handicap outcomes. Historical results are not yet extracted by this parser and are explicitly marked missing. Do not issue AH picks from this capture.
