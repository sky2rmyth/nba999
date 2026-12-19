#!/usr/bin/env python3
"""Acquire openly licensed worldwide football results; preserve source attribution.

Sources:
- schochastics/football-data: ODC-By, 1.2m+ matches, 207 top-tier leagues + 20
  international tournaments, through 2023. Attribution is mandatory.
- World Football Database subset: CC BY 4.0, 114k matches / 57 competitions,
  1888-89 to 2025-26. Attribution is mandatory.

No bookmaker odds are fabricated or inferred. This job only acquires completed
match results. Outputs are workflow artifacts, not committed bulk binaries.
"""
from __future__ import annotations
import hashlib, io, json, os, re, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "global_raw"
OUT = ROOT / "data" / "global_acquired"
RAW.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
UA = "football-v10-open-data-ingestor/1.0 (research; attribution preserved)"

def fetch(url: str, dest: Path) -> bytes:
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=180) as r:
        blob = r.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    return blob

def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()

def github_parquet_url():
    api = "https://api.github.com/repos/schochastics/football-data/git/trees/master?recursive=1"
    req = Request(api, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"})
    with urlopen(req, timeout=60) as r:
        tree = json.load(r)["tree"]
    matches = [x["path"] for x in tree if x["path"].lower().endswith((".parquet", ".pq")) and "result" in x["path"].lower()]
    if not matches:
        raise RuntimeError("No results parquet found in schochastics/football-data tree")
    # Prefer the single aggregate result file, not split subsets.
    matches.sort(key=lambda p: (("results" not in p.lower()), len(p)))
    path = matches[0]
    return "https://raw.githubusercontent.com/schochastics/football-data/master/" + path, path

def normalize_schochastics(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    cols = {str(c).lower(): c for c in df.columns}
    def get(*names):
        for n in names:
            if n in cols: return df[cols[n]]
        return pd.Series([None] * len(df), index=df.index)
    out = pd.DataFrame({
        "date": pd.to_datetime(get("date"), errors="coerce").dt.strftime("%Y-%m-%d"),
        "competition": get("competition").astype("string"),
        "competition_level": get("level").astype("string"),
        "competition_continent": get("continent").astype("string"),
        "country": pd.NA,
        "season": pd.NA,
        "round": pd.NA,
        "home_team": get("home").astype("string"),
        "away_team": get("away").astype("string"),
        "home_team_id": get("home_ident").astype("string"),
        "away_team_id": get("away_ident").astype("string"),
        "home_country": get("home_country").astype("string"),
        "away_country": get("away_country").astype("string"),
        "home_code": get("home_code").astype("string"),
        "away_code": get("away_code").astype("string"),
        "home_continent": get("home_continent").astype("string"),
        "away_continent": get("away_continent").astype("string"),
        "home_goals": pd.to_numeric(get("gh"), errors="coerce"),
        "away_goals": pd.to_numeric(get("ga"), errors="coerce"),
        "full_time": get("full_time").astype("string"),
        "half_home_goals": pd.NA,
        "half_away_goals": pd.NA,
        "pen_home": pd.NA,
        "pen_away": pd.NA,
        "upstream_source": pd.NA,
        "upstream_source_url": pd.NA,
        "upstream_licence": pd.NA,
        "neutral_venue": pd.NA,
        "source_id": "schochastics_football_data",
        "source_license": "ODC-By",
        "source_url": "https://github.com/schochastics/football-data",
        "source_row_id": df.index.astype(str),
    })
    out = out.dropna(subset=["date","home_team","away_team","home_goals","away_goals"])
    return out

def normalize_wfd(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    out = pd.DataFrame({
        "date": pd.to_datetime(df.get("date"), errors="coerce").dt.strftime("%Y-%m-%d"),
        "competition": df.get("competition_name", pd.Series(index=df.index, dtype="object")).astype("string"),
        "competition_id": df.get("competition_id", pd.Series(index=df.index, dtype="object")).astype("string"),
        "competition_level": pd.NA,
        "competition_continent": pd.NA,
        "country": df.get("country", pd.Series(index=df.index, dtype="object")).astype("string"),
        "season": df.get("season", pd.Series(index=df.index, dtype="object")).astype("string"),
        "round": df.get("round", pd.Series(index=df.index, dtype="object")).astype("string"),
        "home_team": df.get("home_team", pd.Series(index=df.index, dtype="object")).astype("string"),
        "away_team": df.get("away_team", pd.Series(index=df.index, dtype="object")).astype("string"),
        "home_team_id": pd.NA,
        "away_team_id": pd.NA,
        "home_country": pd.NA,
        "away_country": pd.NA,
        "home_code": pd.NA,
        "away_code": pd.NA,
        "home_continent": pd.NA,
        "away_continent": pd.NA,
        "home_goals": pd.to_numeric(df.get("home_goals"), errors="coerce"),
        "away_goals": pd.to_numeric(df.get("away_goals"), errors="coerce"),
        "full_time": pd.NA,
        "half_home_goals": pd.to_numeric(df.get("ht_home_goals"), errors="coerce"),
        "half_away_goals": pd.to_numeric(df.get("ht_away_goals"), errors="coerce"),
        "pen_home": pd.to_numeric(df.get("pen_home"), errors="coerce"),
        "pen_away": pd.to_numeric(df.get("pen_away"), errors="coerce"),
        "upstream_source": df.get("upstream_source", pd.Series(index=df.index, dtype="object")).astype("string"),
        "upstream_source_url": df.get("upstream_source_url", pd.Series(index=df.index, dtype="object")).astype("string"),
        "upstream_licence": df.get("upstream_licence", pd.Series(index=df.index, dtype="object")).astype("string"),
        "neutral_venue": pd.NA,
        "source_id": "world_football_database",
        "source_license": "CC-BY-4.0",
        "source_url": "https://huggingface.co/datasets/mattcrawford/world-football-match-results",
        "source_row_id": df.get("match_id", pd.Series(df.index.astype(str))).astype(str),
    })
    return out.dropna(subset=["date","home_team","away_team","home_goals","away_goals"])

def main():
    manifest = {"retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "sources": [], "status": "started"}
    frames = []

    # Broad historical coverage: 207 top-tier domestic leagues + 20 international tournaments.
    url, source_path = github_parquet_url()
    blob = fetch(url, RAW / "schochastics-results.parquet")
    manifest["sources"].append({
        "source_id":"schochastics_football_data", "url":url,
        "repository":"https://github.com/schochastics/football-data",
        "license":"Open Data Commons Attribution License (ODC-By)",
        "reported_coverage":"1,237,935 matches; 207 top-tier domestic leagues + 20 international tournaments; 1888-2023",
        "retrieved_file":source_path, "sha256":sha256(blob), "bytes":len(blob)
    })
    frames.append(normalize_schochastics(RAW / "schochastics-results.parquet"))\n    print("Loaded schochastics global results", len(frames[-1]), flush=True)

    # Independently licensed and provenance-documented supplement.
    wfd_url = "https://huggingface.co/datasets/mattcrawford/world-football-match-results/resolve/main/wfd-match-results-v1.0.0.zip"
    wfd_blob = fetch(wfd_url, RAW / "wfd-match-results-v1.0.0.zip")
    with zipfile.ZipFile(io.BytesIO(wfd_blob)) as zf:
        candidates = [n for n in zf.namelist() if n.lower().endswith("matches.csv")]
        if not candidates:
            raise RuntimeError("WFD archive did not contain matches.csv")
        name = candidates[0]
        csv_bytes = zf.read(name)
        (RAW / "wfd-matches.csv").write_bytes(csv_bytes)
    manifest["sources"].append({
        "source_id":"world_football_database", "url":wfd_url,
        "dataset_card":"https://huggingface.co/datasets/mattcrawford/world-football-match-results",
        "license":"CC-BY-4.0",
        "reported_coverage":"114,654 matches; 57 competitions; 1888-89 to 2025-26",
        "retrieved_file":name, "sha256":sha256(wfd_blob), "bytes":len(wfd_blob)
    })
    frames.append(normalize_wfd(RAW / "wfd-matches.csv"))\n    print("Loaded World Football Database supplement", len(frames[-1]), flush=True)

    combined = pd.concat(frames, ignore_index=True)
    # Exact-result dedup only; retain every source ID/URL/license in provenance.
    key = ["date","competition","home_team","away_team","home_goals","away_goals"]
    combined["dedupe_key"] = combined[key[0]].fillna("").astype(str) + "|" + combined[key[1]].fillna("").astype(str) + "|" + combined[key[2]].fillna("").astype(str) + "|" + combined[key[3]].fillna("").astype(str) + "|" + combined[key[4]].fillna("").astype(str) + "|" + combined[key[5]].fillna("").astype(str)\n    combined["dedupe_key"] = combined["dedupe_key"].str.casefold()\n    print("Combined source rows; applying exact deduplication", len(combined), flush=True)
    combined = combined.sort_values(["source_id"]).drop_duplicates("dedupe_key", keep="first")
    combined = combined.drop(columns=["dedupe_key"]).sort_values(["date","competition","home_team"], na_position="last")
    combined["home_goals"] = combined["home_goals"].astype("Int64")
    combined["away_goals"] = combined["away_goals"].astype("Int64")
    print("Writing global Parquet and compressed CSV", len(combined), flush=True)\n    combined.to_parquet(OUT / "football-global-results.parquet", index=False)
    combined.to_csv(OUT / "football-global-results.csv.gz", index=False, compression="gzip")
    manifest.update({
        "status":"success", "rows_after_exact_dedup":int(len(combined)),
        "unique_competitions":int(combined["competition"].nunique()),
        "date_min":str(combined["date"].min()), "date_max":str(combined["date"].max()),
        "rows_by_source":{str(k):int(v) for k,v in combined["source_id"].value_counts().items()},
        "output_files":["football-global-results.parquet","football-global-results.csv.gz"],
        "training_note":"Results-only labels. No historical odds, AH lines, or totals lines are included."
    })
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
