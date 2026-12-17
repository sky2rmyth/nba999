# Three Independent V9 Engines

This rollout adds three separate V9 prototypes to `sky2rmyth/nba999`.

Run tests from repository root:
```bash
python -m unittest discover -s v9/tests -v
```

Run engines by importing their modules and constructing typed input dataclasses. Each prediction call requires verified pre-game inputs and market lines. Engines do not scrape websites and do not fabricate odds or injury data.

The current NBA project was audited before this branch was created. Its existing prediction path contains a linear probability shortcut and logs zero simulation runs in the inspected code path; V9 prototypes avoid that shortcut and perform actual Monte Carlo / score-matrix calculations.

Production deployment is intentionally blocked pending data-provider integration, time-ordered validation, calibration and CI. A branch commit is not a production deployment.
