# 免费数据硬约束（2026-12-19 更新）

本项目禁止购买数据、订阅、付费 API 或升级付费套餐。只接受无需付费且许可明确覆盖项目实际用途的数据。不得因为网页公开可见就默认允许机器学习或再分发。

- **允许候选**：OpenFootball 明确 CC0 的赛果数据；TipsAudit 明确 CC BY 4.0 的公开 1X2 概率/市场基准（保留署名）；Footiqo 官方免费样本仅在其当前免费样本许可确实覆盖个人 ML、且由用户通过官网正常下载后提供文件时导入。
- **禁止用于训练**：Football-Data 官方条款明确排除 AI 数据训练；不得导入训练集。
- **排除**：Footiqo 付费完整库、多公司付费赔率库、Football-Charts 付费产品、VigArchive 付费数据、iSports 付费 API。不得建议购买或配置其 API。
- 不自动抓取网站、不绕过登录/验证码/访问限制。用户提供的当前页面盘口快照可以按授权与来源记录，作为从现在开始积累的真实赛前样本。
- 免费样本规模不足时如实标记覆盖不足，不把赛果伪装成盘口赔率，不声称市场校准/ROI 已完成。

# Football V10 — 历史数据来源与授权登记

**网页可访问不等于允许自动抓取或机器学习。** 本项目只导入已合法取得、且授权范围覆盖个人研究/机器学习的文件。禁止绕过登录、付费墙、验证码或访问限制；禁止将供应商数据再分发。

## 来源初筛（2026-12-18）

| 来源 | 页面披露的覆盖 | 盘口价值 | 授权/限制 | V10 状态 |
|---|---|---|---|---|
| Football-Data | 32 赛季赛果、27 赛季赔率和统计 | 赛果、赛前/收盘赔率 | 官方允许个人手动研究/个人投注及私人非商业工具；手动下载或轻量自动下载（每周最多两次）；明确排除商业或 AI 数据训练项目 | **可用于个人手动研究与非训练型私人分析；不得进入 V10 机器学习训练/校准集，也不做高频自动抓取** |
| Footiqo Premium | 历史库：2015/16 起 150,000+ 场、60+ 联赛；独立多公司赔率库：19 项赛事、20+ 公司、75,000+ 场、4.7M+ 赔率记录（截至 2026-12-08 覆盖报告） | 历史库含可用的开/收盘赔率；独立赔率库列出 1X2、进球大小、亚洲让球、角球及部分半场市场，覆盖随赛事/公司/赛季变化 | 官方许可明确允许个人研究、统计分析、回测和预测建模（含机器学习）；禁止转售/大规模再分发，禁止未经书面授权的自动抓取 | **首选可训练候选**；先下载免费样本并核验目标联赛、赛季、盘口线和时间戳，再决定按联赛购买；多公司赔率另计，起价 €29.99/联赛 |
| Football-Charts Odds Archive | 2020/21–2025/26，98 联赛；开盘/收盘 1X2、亚洲让球、大小球等 | 每家公司开/收盘价，赔率阶梯 | 页面标注个人/学术/建模用途；商业应用需对应商业 API/许可 | **优先候选**；核验目标联赛覆盖和再利用边界 |
| VigArchive Europe | 页面披露 840,290 场、403 项赛事；亚洲让球、大小球、1X2 的逐次赔率更新 | 盘口时间序列丰富 | 购买前必须审阅 Standard License 的机器学习、存储及使用范围 | **待许可核验**，不自动下载 |
| VigArchive Asia/Oceania | 页面披露 198,361 场、275 项赛事，2007–2026 赔率变动 | 亚洲盘口覆盖价值高 | 同上 | **待许可核验** |
| iSports API | 文档提供完赛比赛历史初盘/终盘亚洲让球、大小球、1X2 等字段 | 结构化 API，字段说明盘口正负方向 | API 商业条款和训练权需单独确认 | **待许可核验** |

## 页面链接
- Football-Data: https://football-data.co.uk/data
- Footiqo: https://footiqo.com/premium/premium-football-database/
- Footiqo historical odds: https://footiqo.com/premium/historical-football-odds/
- Football-Charts: https://www.football-charts.com/closing-odds
- VigArchive Europe: https://vigarchive.com/datasets/football-odds-europe/
- VigArchive Asia/Oceania: https://vigarchive.com/datasets/football-odds-asia-oceania/
- iSports historical odds docs: https://www.isportsapi.com/docs.html?id=62


### Football-Data 使用边界（2026-12-19 复核）

Football-Data 的官方政策同时允许个人手动研究、个人投注及私人非商业工具，并明确排除商业或 AI 数据训练项目。非商业身份本身不能覆盖后半句限制。因此：可由用户手动下载、用于个人查看/非训练型研究；不得把这些 CSV 导入 `ml_authorized=True` 的训练入口，不得用于拟合、校准或训练 V10 的任何模型，也不得配置高频自动抓取。若未来取得明确书面授权，再单独登记授权范围并重新评估。

### Footiqo 许可与覆盖复核（2026-12-19）

官方产品页明确允许购买的数据用于个人研究、统计分析、回测和预测建模（包括机器学习），并允许导入私人数据库/分析工具；禁止转售、再分发大部分原始数据，且网站自动抓取/爬取/批量提取需要事先书面授权。多公司历史赔率页报告 19 项赛事、20+ 家公司、75,000+ 场、4.7M+ 条赔率记录（覆盖报告日期 2026-12-08），含 1X2、进球大小、亚洲让球等赛前市场，起价 €29.99/联赛；实际覆盖需按联赛/赛季/公司核对。官方页面：
- https://footiqo.com/premium/premium-football-database/
- https://footiqo.com/premium/historical-football-odds/

执行规则：只通过官方免费样本/购买后的文件导入，不对 Footiqo 网站做自动抓取；免费样本仅用于字段与覆盖检查，不默认视为完整训练集。
### Footiqo 数据许可复核补充（2026-12-19）

已检查官方《Dataset Licence & Data Access Policy》（更新于 2026-10-08）：许可明确适用于付费数据、免费可下载样本及公开统计表导出。通过官方授权下载/导出取得的数据，可用于个人非商业研究、内部分析、统计分析、预测模型开发测试、回测及机器学习实验；允许将已合法下载的文件自动导入 Python/R/SQL 做私人分析。禁止转售、再分发、公开上传完整数据/实质性数据集，亦禁止未经书面授权自动抓取网页、自动批量下载或访问私有接口。

官方政策：https://footiqo.com/dataset-licence/ 。因此免费 50 场赔率样本也可用于私人 ML 验证，但它只是样本，不能代表完整联赛历史覆盖。样本必须由用户通过官网正常下载流程手动取得；本项目只处理用户提供的本地文件，不自动登录、抓取或下载。付费数据在购买前仍需先核对目标联赛/赛季/公司/市场覆盖表，避免把总体覆盖数字误认为每个联赛均有同等覆盖。

## 导入规范
将获得授权的数据转换成项目 canonical CSV：
- matches.csv：source_id, competition_id, event_id, event_time, home_team, away_team, home_score, away_score；可选 season, half_home_score, half_away_score, neutral_venue, stage。
- odds.csv：source_id, competition_id, event_id, event_time, bookmaker, market, selection, odds_decimal, quote_time, phase；可选 line。`event_time` 必填，且每条赔率 `quote_time` 必须早于 kickoff。
- 所有时间必须带时区；赔率统一十进制且 >1；phase 仅允许 opening/pre_match/closing。滚球数据拒绝进入赛前训练集。
- 盘口 line 必须先转换到内部约定：足球亚洲让球 home_handicap 加到主队进球数，主队让球为负、客队让球为正；来源原始 line、原始字段和值须留在 raw payload。
- competition_id 必须来自 competition.py 的明确注册映射；不明赛事先 HOLD，不模糊猜测。
- 赛果与盘口通过供应商稳定 event_id 关联；禁止仅靠球队名/日期模糊拼接。
- 每次导入记录 SHA-256、文件名、来源、行数、拒绝数及授权确认；重复导入按内容哈希幂等去重。

## 训练防泄漏
- 任何 odds quote_time 必须早于 kickoff；滚球/赛后价格拒绝。
- 球队特征只能使用 kickoff 前可用的比赛。
- 按时间做 walk-forward；禁止随机拆分。
- 训练、验证、测试按赛季/时间段隔离；同一场比赛不得跨集合。
- 缺少盘口的比赛可以训练赛果/进球模型，但不能进入盘口 EV/CLV 训练与评估。
- 没有可比 closing quote 不计算 CLV；不补造 opening/closing。
- 初始基准按 competition_id 隔离；跨赛事模型需单独验证后才可引入层级先验。

## 状态
当前是数据接入器和来源审计，不代表任何历史文件已经下载、导入或模型已经训练。不会擅自购买付费数据。

| OpenFootball / footballcsv | 多国联赛、世界杯等赛果；部分仓库声明 CC0 公共领域 | **只有赛果/赛程，不提供对应历史盘口** | 需逐个仓库核验具体数据集的 CC0 声明及来源 | **可作为进球/赛果基线候选**，不得用于盘口 EV/CLV 训练 |
| TipsAudit public track record | CC BY 4.0 的赛前 1X2 概率、Pinnacle 收盘价、结果和 CLV | 适合市场概率/校准研究，但不是完整亚洲让球和大小球报价档案 | CC BY 4.0，按要求署名并遵守许可 | **候选辅助数据**，不能替代多市场赔率档案 |

Additional links:
- OpenFootball data map: https://github.com/withqwerty/open-football
- TipsAudit CC BY 4.0 dataset: https://github.com/tipsaudit/track-record-public


## 已实际纳入的公开数据（2026-12-18）

| 数据集 | 实际纳入量 | 用途 | 限制 |
|---|---:|---|---|
| OpenFootball football.json CC0 | 10,610 场完赛赛果，英超/西甲/德甲/意甲/法甲，2020/21–2025/26 | 滚动拟合进球强度、1X2/OU2.5/BTTS 比分概率回测 | 2025/26 源文件不完整；只有比赛日期，无精确开球时间；无历史赔率 |
| TipsAudit public track record CC BY 4.0 | 9,594 场有效 1X2 概率记录（过滤 void、队伍顺序被更正的记录） | 独立市场概率基准 | 不是本模型训练标签；期间与 OpenFootball 测试期不同；不含完整 AH/OU 盘口档案 |

TipsAudit 署名要求：链接至 https://tipsaudit.com 。其数据许可为 CC BY 4.0；原始数据文件保存在 `tipsaudit-1x2-public-ccby.csv`。

训练产物和 walk-forward 指标由 `app/train_model.py` 可重复生成；报告明确区分模型与频率基线，并将 AH、赔率 EV/ROI/CLV 标记为未验证。


## 免费全球赛果数据获取任务（2026-12-19）

新增自动获取器：`app/acquire_global_results.py`。它只使用无需付费的数据源：
1. `schochastics/football-data`：ODC-By，项目说明列出 1,237,935 场、207 个顶级国内联赛和 20 项国际赛事（截至 2023）。保留署名与来源。
2. World Football Database 开放子集：CC BY 4.0，114,654 场、57 项赛事（1888–89 至 2025–26）。保留署名与逐行来源。

自动任务输出规范化 Parquet、CSV.GZ、原始下载及 SHA-256 manifest 为 GitHub Actions artifact，不把大型原始数据塞入 Git 历史。每周自动更新，也可手动触发。下载完成后才会报告真实入库数量；本次代码提交不等于数据已经下载。

本批数据是赛果数据，不含历史盘口赔率。它能扩展球队攻防强度、进球分布和 1X2 赛果训练样本；不能单独证明亚洲让球、大小球盘口命中率或 ROI。
