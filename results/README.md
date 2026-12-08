# Results

Fault injection and board scan results from the Raspberry Pi 5 + Hailo-8, copied from `data/fi/` and `data/runs/` on the Pi.

**Models:** `v3_` = retrained model (`models/mars_landmark_v3.hef`), `old_` = original model (`models/mars_landmark.hef`).

## `fi/`: stationary runs on one crater (B4)
One CSV per run, one row per frame: clean (`golden`) and faulty (`pred`) answer, `changed` (SDC), `target_changed` (crater appeared/disappeared), the true `label`, and the exact bits `flipped`.

- `v3_in_Nbit.csv` / `old_in_Nbit.csv`: N random bits flipped in the 8-bit input image (1, 2, 4, 8, 64, 128, 256, 512).
- `v3_out_Nbit.csv` / `old_out_Nbit.csv`: N random bits flipped in the 8-bit output (1, 2, 4, 8, 64). The output has only 64 bits, so 64 flips all of them.
- `fi-20261027-*.csv`: the original model's runs behind Table 2 of Status Report II.
- `fi-20261203-134342.csv`: 0-bit check (no faults, no changes).

The original model does not recognise B4 (0% clean accuracy), so compare the models by SDC rate, not accuracy.

## `runs/`: whole-board scans
Each folder has `run.json` (settings), `windows.csv` (every scored window), `candidates.csv` (revisits and photos), `overview_p1_0.jpg`, `photos/`, and for fault runs `faults.csv`.

- `v3_clean*`, `old_clean*`: no faults. `*_in_Nbit`, `*_out_Nbit`: with faults.
- Two setups: `v3_clean`, `v3_clean2` and `v3_*_1/2/4/8bit` used the first corners; `v3_clean3`, `v3_*_64/128/256/512bit`, `v3_out_64bit` and every `old_*` scan used the re-taught corners. Compare each fault scan with the clean scan from the same setup.
- `board-2026120*`: scans behind the retraining results (Table 4 of the report) and the aiming fix.
