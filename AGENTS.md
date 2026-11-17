# Project
EPL match outcome prediction: probabilistic win/draw/loss forecasts, evaluated chronologically. University AI course project.

# Read first
Read docs/PROJECT_STATE.md before any task. Update it at the end of every task.

# Must do
- Every feature for a match uses only matches with a Date strictly earlier than that match.
- Join on match_id. Data lives in data/raw (never edit), data/interim, data/processed.
- Models output three probabilities in the order [pH, pD, pA] that sum to 1.
- Take all randomness from a seed stored in configs.
- Run pytest before reporting completion and report failures honestly. Never weaken or delete a test to make it pass.

# Must not do
- Never use bookmaker odds as model features. They are an external benchmark only.
- Never select models, kernels, hyperparameters or ensemble weights using FINAL_TEST_SEASONS (src/config/splits.py).
- Never impute or fit scalers using data outside the training window.
- Never overwrite raw data or silently drop rows. Log every removal.
- Do not invent columns, URLs or results. If unsure, say so.
