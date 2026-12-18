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