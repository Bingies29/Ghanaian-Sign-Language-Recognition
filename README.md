# GhSL classroom signs: cross-lingual pose transformer on unseen signers and a Raspberry Pi 5

Starter repository for Group 19. It rebuilds SPOTER (Boháček & Hrúz, 2022), pretrains it on American Sign Language,
adapts it to Ghanaian Sign Language (GhSL) classroom signs, and tests it on deaf signers held out of training,
against a full benchmark ladder, with cost measured on a Raspberry Pi 5.

**Read Appendix A: Testbed Guide before you run anything.** It walks you through every step below.

## Quick start (demo, synthetic data, no keys, no cost)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash run_demo.sh                                       # a few minutes on a laptop CPU
```

Every demo table and figure says **SYNTHETIC DEMO DATA - not a result**. Demo numbers never go into the proposal,
the thesis or the paper. Delete `02_data/synthetic`, `05_experiments` and `06_results` before the real run.

## Step table

| Step | Script | Output | Table or figure | RQ |
|---|---|---|---|---|
| 0 | `04_src/00_check_env.py` | Environment check on screen | | |
| 1 | `04_src/01_get_data.py --code --lexicon --wlasl` | Cloned SPOTER code, lexicon, WLASL100 poses, `01_audit/fetch_record.json` | | |
| 1d | `04_src/make_demo_data.py` (demo only) | `02_data/synthetic/` | | |
| 2 | `04_src/02_prepare.py` | `02_data/processed/` (normalised signs, roles, missing rates) | Table 2 | |
| 3 | `04_src/03_ladder_simple.py` | Logs for L1, L2, L2b, L3 | Table 3 | RQ1, RQ2 |
| 4 | `04_src/04_train_spoter.py` | Logs for the main model, L4, L5 | Table 3, Figures 2 and 3 | RQ1, RQ3 |
| 4b | `04_src/04b_rebuild_wlasl.py`, `04c_select_on_validation.py` | `05_experiments/wlasl_rebuild.csv` | Table 1 | RQ2 |
| 5 | `04_src/05_tables_from_logs.py` | Tables 1 to 3, Figures 2 and 3, `outcome.json` | Tables 1–3, Figures 2–3 | RQ1–RQ3 |
| 6 | `04_src/06_positive_control.py` | `positive_control.json` | Supplement | |
| 7 | `04_src/07_cost.py` | `table4_cost.csv` | Table 4 | RQ3 |
| 8 | `04_src/08_trust_list.py` | `table5_trust_list.csv` | Table 5 | RQ3 |
| 9 | `04_src/09_integrity_report.py` | Integrity tables for the supervisor | | |
| – | `04_src/import_forms.py`, `04_src/icvi.py` | Consent screening, sign-list validity | Supplement | |
| 10 | `04_src/10_make_release.py` | `release/SHA256SUMS` | Release | |

Every script prints what it did and what to run next. Every setting lives in `03_configs/` (demo: `config_demo.yaml`, real: `config.yaml`).

## Rules

- **Never commit private data.** `.gitignore` blocks raw data, live keypoints, forms, consent records and keys. Check `git status` before every push.
- **No private data goes to any AI service.** Not keypoints, not forms, not teacher sheets. See `07_docs/AI_USE_LOG.md`.
- **Never invent, copy, edit or top up data or device logs.** The integrity report makes it visible.
- **One scorer.** Every number comes from `05_experiments/logs` through `04_src/scorer.py`. No script reports its own metric in a table.
- **Margin, test family and outcome table are fixed** in `config.yaml` and `01_audit/falsification_log.md` before any GhSL data exist.
- **Repository visibility:** public while you build and analyse, private once results are final, public again with a Zenodo release when the editor asks or at acceptance. Logs and tables go into the tagged release only (`git add -f`), after your supervisor checks them.

## Data and code licences

| Item | Licence | In this repository? |
|---|---|---|
| This code | MIT (see LICENSE) | Yes |
| SPOTER and spoter-pose code | Apache 2.0 | No. Cloned at run time by `01_get_data.py` |
| WLASL100 poses (SPOTER release) | CC BY-NC 4.0, videos under C-UDA | No. Fetched at run time |
| ASL Citizen | Microsoft Research licence (destroy personal data when the research ends) | No. You download it after accepting the licence |
| GhSL Lexicon | CC BY 4.0 | No. Fetched at run time, md5 checked |
| Live GhSL keypoints | Consent of each signer | Never. Restricted archive only, for signers who ticked box 6 |

## Folder map

`01_audit` decisions and known differences · `02_data` data (mostly private) · `03_configs` settings ·
`04_src` scripts · `05_experiments/logs` per-instance logs · `06_results` tables and figures · `07_docs` model card,
AI-use log, form templates · `08_device` Raspberry Pi app, services and records · `release` checksums and checklist ·
`notebooks` Colab · `tests` checks for every rule above
