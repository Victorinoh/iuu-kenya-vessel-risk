# AI-based vessel risk identification for potential IUU fishing in Kenya's EEZ — analysis code

Code for the MSc thesis *AI-Based Vessel Risk Identification Model for Potential IUU Fishing in Kenya's
Exclusive Economic Zone* (Victor Omondi Onditi, MSc Technology and Intelligence Studies, National
Intelligence and Research University, 2026).

The workflow follows CRISP-DM: data acquisition and understanding (00–02), preparation and indicators
(03–04), reference evidence and labels (05), modelling and selection (06–07), the risk map and prototype
(08–10), and the assessment and sensitivity analyses (11–29).

**Scores rank how unusual a vessel's AIS-recorded behaviour is. They are not evidence of IUU fishing.**

## Requirements

* Python 3 with the packages in `requirements.txt`. Results in the thesis were produced with
  scikit-learn 1.9.1 (record the exact versions with `pip freeze` when re-running).
* A free, non-commercial Global Fishing Watch API token, placed in `.env` as `GFW_API_TOKEN` (see
  `.env.example`). **Never commit `.env`.**
* For the VIIRS analysis only: a free Earth Observation Group account (`EOG_USER`, `EOG_PASS`,
  `EOG_CLIENT_SECRET` in `.env`).
* The IOTC Record of Authorised Vessels export and the Combined IUU Vessel List, downloaded by the user
  into `data/external/` (see DATA_AVAILABILITY.md).

## Main workflow (run from the project root, in this order)

| Step | Script(s) | Thesis |
|---|---|---|
| Setup and boundaries | `00_setup_verify.py`, `00b_get_kenya_eez.py` | 3.5 |
| GFW events, identities and fishing effort | `01_data_acquisition.py`, `01e_fishing_effort_kenya.py`, `03c_gfw_identity_pull.py` | 3.5–3.6 |
| Satellite context (optional) | `01b_sar_detections.py`, `00c`/`00d`, `01c_viirs_detections.py`, `04c_sar_gap_matching.py` | 4.3.4(iii) |
| Data understanding | `02_data_understanding.py` | 4.3.1 |
| Preparation and 21 indicators | `03_data_preparation.py`, `04_feature_engineering.py`, `06b_diagnostics.py`, `04b_exposure_normalised_features.py` | 3.7–3.8, 4.3.1 |
| Reference evidence | `05a_match_iuu_list.py`, `05b_match_open_source_cases.py`, `05c_iotc_authorisation_check.py` | 4.3.2 |
| Candidate models and comparison | `06_unsupervised_risk_model.py --v2`, `06c_stratified_scores_and_review.py`, `06f_insufficient_data_flag.py` | 4.3.2–4.3.3 |
| Frozen model | `06h_save_frozen_model.py` (checks that it reproduces the frozen scores before saving) | 4.3.3 |
| Primary population and analyst assessment | `06k_eez_primary_population.py`, `06n_score_structured_review.py`, `13_dev_blind_review.py` | 4.3.4 |
| Interpretation and settings sensitivity | `06l_model_interpretation.py`, `06m_settings_sensitivity.py`, `19_permutation_importance_primary.py`, `24_top10_stability.py` | 4.3.3 |
| Risk map and prototype for new periods | `08_build_risk_map.py`, `09_score_new_period.py`, `10_map_server.py` | Appendix A, 4.3.4(viii) |
| Fishing-vessel benchmark and location indicators (exploratory) | `11_regional_fishing_benchmark.py`, `12_location_indicators.py` | 4.3.4(v) |

## Sensitivity and supervisor-review analyses

`06i` (two-model ensemble), `06o` and `21` (port visits), `14` (EEZ-only), `15` (buoys excluded),
`16`/`16a`/`16b` (temporal and object-disjoint splits), `17` (excluded variables), `18` (Isolation Forest
alone), `20` (fishing flag), `22` (positive-unlabelled table), `23` (encounter correction), `25`
(primary-population separation), `26` (state-vessel exclusion), `27` (sparse records), `28` (map-build
reconciliation), `29` (Figure 8), `30` (Figure 9), `31` (buoy and temporal-split results for the
eligible cohort). Earlier exploratory scripts (`05`, `05d`, `06_model_development`,
`06d`, `06e`, `06g`, `07`, `03d`–`03f`, `01d`, `check_*`, `inspect_*`) are kept for transparency; the
thesis states where their results were superseded.

Every script writes a log; each script's docstring gives its exact command.

## Notes

* Script 04 sets the two encounter indicators to zero (an aggregation error); 04b rebuilds them from the
  events, and all models from the frozen model onwards use the corrected indicators (thesis 4.3.3(ii)).
* `09_score_new_period.py` retrieves new GFW data. GFW pipeline versions change over time (the study data
  were retrieved under pipeline v4; 2026 runs used v5), so re-runs may differ from the thesis.
* Pre-registration of the 2021–2024 assessment: `review/13_preregistration.txt`, 2 November 2026,
  SHA-256 `e00cea972d5d00984200d3bf59e621dfe89a7056531da81543ea855a200f2b7c` (available on request;
  it lists vessel identities).

## Licence

Code: MIT licence (see `LICENSE`). Data are **not** included; see `DATA_AVAILABILITY.md`.
Vessel and event data: Powered by Global Fishing Watch (CC BY-NC 4.0, non-commercial use only).
