# SOTA watchlist

Models with preprint-only or unverified claims (see DESIGN.md §16.1, §16.4).
An entry moves to Tier B once weights are available and one reported
result has been reproduced with the benchmark harness.

| Model | Domain | Claim | Source | Checked |
|---|---|---|---|---|
| TimeH2O-v1 | forecasting | Best zero-shot GIFT-Eval MASE/CRPS (self-reported, Oct 2026 snapshot) | arXiv 2612.13597 | 2026-12 |
| Timestral | forecasting | Top GIFT-Eval scores (as compared in TimeH2O paper) | arXiv 2610.37585 | 2026-12 |
| BrainRVQ | EEG | Kappa 0.690 vs CBraMod 0.677 on one task | arXiv 2602.16951 | 2026-12 |
| NeuroRVQ | EEG | Beats other FMs on the Sternberg task; parity elsewhere | benchmark preprint | 2026-12 |
| MSBraM | EEG | Above BIOT/LaBraM/EEGPT; slightly below CBraMod on FACED | arXiv 2607.21402 | 2026-12 |
| RELAY / LAEF | ECG | Lead-agnostic; matches 12-lead baselines 12× larger | arXiv 2608.03690 | 2026-12 |
| ECG-Fyler | ECG | Paediatric-heavy pretraining (782k ECGs) | medRxiv 2026.05.26 | 2026-12 |
| SSLAM, BAT | audio | AudioSet mAP on par with or above EAT (secondary source) | aggregator page | 2026-12 |
| Radio-FM, RFPrompt, EMind | RF | Radio foundation models / LWM adaptation | arXiv 2608.05793, 2605.03279, 2508.18785 | 2026-12 |
