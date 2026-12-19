# CBA free-data acquisition status

Updated: 2026-12-19

## Current decision

No external historical CBA odds archive has been imported into V10 yet. The project accepts only data with an explicit license or terms that permit the intended automated research/model-training use. Free-to-view or free-to-download does not by itself grant that permission.

## Sources checked and excluded

- **Bet-Done China CBA database:** publicly offers CSV/XLSX historical match and odds tables (2015–2025), but its Terms of Use state that knowledge-base files are for personal, non-commercial use and prohibit reselling and bulk automated downloading. This does not grant permission for this automated model-training pipeline. Do not ingest unless the rights holder provides written permission for this use.
  - Database: https://bet-done.com/en/knowledge/databases/basketball/china-china-cba
  - Terms: https://bet-done.com/en/about/terms
- **HoopsAPI:** historical CBA closing odds are part of its paid Data plan. Excluded because the project requires free sources.
  - https://hoopsapi.com/historical-data
- **Olivier Sports Data FIBA sample:** a free evaluation sample exists, but the full dataset is sold under a single-user commercial license. The public sample's separate redistribution/model-training permissions are not sufficiently explicit for this pipeline. Do not ingest pending explicit permission.
  - https://huggingface.co/datasets/oliviersportsdata/fiba-basketball-timestamped-odds-sample
- **Public basketball-data-index GitHub repository:** contains references to international/CBA odds files, but the repository has no declared license. Public availability is not a training license. Excluded pending permission.
  - https://github.com/nickth3man/basketball-data-index

## Next acceptable routes

1. Find a CBA historical results/odds dataset under CC0, CC BY, ODC-By, or another explicit license permitting automated analysis and model training.
2. Obtain written permission from the data owner for automated ingestion and model training.
3. Continue accumulating our own numbered CBA pregame snapshots, odds, model probabilities and verified settlements. These user-generated records can be used for internal calibration and backtesting.

Do not fabricate CBA market lines or transfer NBA/EPL lines into the CBA model. Keep CBA independent from NBA and football.
