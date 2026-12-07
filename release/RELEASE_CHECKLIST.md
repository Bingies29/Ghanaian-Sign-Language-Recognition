# Release checklist (tagged version)

- [ ] Tag name and date: ________ (for example v1.0-frozen-run)
- [ ] `python 04_src/10_make_release.py` passed and wrote `release/SHA256SUMS`
- [ ] Logs and tables added with `git add -f 05_experiments/logs 06_results/tables` after supervisor review (pseudonymous IDs only)
- [ ] No raw data, live keypoints, forms, consent records, keys or third-party data in the release
- [ ] Licence of every included file checked (code MIT, third-party code not included)
- [ ] README maps every table and figure to its script and log
- [ ] Settings file and falsification log match the proposal (margin, families, seeds)
- [ ] Zenodo archive DOI added at acceptance: ________
