# SCE 520 – Activity 1: Fault Detection for the Tennessee Eastman Process

KFUPM · SCE 520 Intelligent Process Control · Term 261 · Montaser Alnoor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MontaserAlnoor/SCE520-Activity1-TEP-Fault-Detection/blob/main/notebooks/SCE520_Activity1_TEP_Fault_Detection.ipynb)

The notebook in `notebooks/` is the full submission (method, results, discussion), with all outputs saved. The badge opens it in Google Colab.

A general fault detector for the TEP, built with **PCA** (baseline) and **dynamic PCA (DPCA)**
using Hotelling's T² and SPE (Q) statistics. The detector is trained on normal data only, and it
is never told which fault is present. It is tested on independent runs of all 20 faults (IDV 1–20)
in the simulator.

## Repository layout

| Path | What it holds |
|---|---|
| `src/generate_data.py` | Runs the TEP simulator and saves normal and faulty datasets |
| `src/analyze_data.py` | Shows how far each variable moves for each fault (heat map + table) |
| `src/detectors.py` | PCA / DPCA detector: fit, limit calibration, T² and SPE |
| `src/metrics.py` | Detection rate, false alarm rate, detection delay |
| `src/evaluate.py` | Trains, tests every fault, writes the result tables and figures |
| `notebooks/SCE520_Activity1_TEP_Fault_Detection.ipynb` | Self-contained Colab notebook: full method, results and discussion, outputs saved |
| `data/` | Generated datasets (`.npy`, 52 columns: XMEAS 1–41 + XMV 1–11) and `metadata.json` |
| `results/` | CSV result tables, model settings, generation log |
| `figures/` | Control charts for every fault, bar chart, heat map |

## How to reproduce

```bash
git clone https://github.com/jkitchin/tennessee-eastman-profbraatz
pip install -e tennessee-eastman-profbraatz
pip install -r requirements.txt

python src/generate_data.py --workers 2   # ~25 min on 2 cores (pure-Python backend)
python src/analyze_data.py
python src/evaluate.py                    # a few seconds
```
Or open the notebook in Colab (badge above) and choose Runtime → Run all. The data in `data/` is
already included, so you can skip the generation step and run only the last two commands.
Every run uses a fixed random seed, so the results repeat exactly.

## Data

| Set | Duration | Samples (3 min) | Seed | Used for |
|---|---|---|---|---|
| `normal_train` | 25 h | 501 | 101 | Fitting PCA / DPCA |
| `normal_val` | 48 h | 961 | 202 | Setting the 99 % control limits |
| `normal_test` | 48 h | 961 | 303 | Independent false alarm rate |
| `fault_XX_test` (×20) | 48 h, fault at 8 h | 961 | 1000+XX | Independent detection test |

The plant runs in closed loop with the simulator's base decentralized PI controllers.
Faults 6 and 18 tripped the plant's shutdown interlock (at about 13.9 h and 29 h), so those runs are shorter.

## Method (short)

1. Scale every variable with the mean and standard deviation of `normal_train`.
2. **PCA**: keep the principal components that explain 90 % of the variance (30 of 52).
   **DPCA**: first stack each sample with its two previous samples (lag l = 2, 156 columns),
   then do the same (64 components). This lets the model learn the process dynamics and the
   autocorrelation, which plain PCA ignores.
3. Monitoring statistics for each new sample: T² = Σ tᵢ²/λᵢ (inside the model) and SPE = ‖x − x̂‖² (outside the model).
4. Control limits: the 99th percentile of each statistic on the separate validation run. The theoretical F and
   Jackson–Mudholkar limits gave a 10 % (PCA) and 51 % (DPCA) false alarm rate on SPE, because the samples
   are autocorrelated (see `results/false_alarm_rates.csv`).
5. Alarm: **T² OR SPE** above its limit. Each limit uses 99.5 % so the combined rule keeps about 1 % false alarms.
6. Detection delay: time from fault onset to the first of **6 alarms in a row**. This is the rule
   from Russell et al. (2000).

## Results (combined T² OR SPE alarm, independent test data)

False alarm rate on the independent normal run: **PCA 1.0 %**, **DPCA 1.8 %**.

| IDV | Fault | PCA FDR (%) | DPCA FDR (%) | PCA delay (min) | DPCA delay (min) |
|---|---|---|---|---|---|
| 1 | A/C feed ratio, B comp. const. (step) | 99.5 | 99.4 | 12 | 15 |
| 2 | B composition, A/C ratio const. (step) | 98.6 | 98.6 | 36 | 33 |
| 3 | D feed temperature (step) | 2.5 | 1.6 | — | — |
| 4 | Reactor CW inlet temp. (step) | 99.9 | 99.9 | 3 | 3 |
| 5 | Condenser CW inlet temp. (step) | 26.2 | 27.3 | 3 | 3 |
| 6 | A feed loss (step) | 99.2 | 99.2 | 3 | 3 |
| 7 | C header pressure loss (step) | 99.9 | 99.9 | 3 | 3 |
| 8 | A, B, C feed composition (random) | 97.4 | 97.3 | 63 | 66 |
| 9 | D feed temperature (random) | 3.0 | 2.1 | — | — |
| 10 | C feed temperature (random) | 48.6 | 50.4 | 99 | 99 |
| 11 | Reactor CW inlet temp. (random) | 72.3 | 88.4 | 18 | 18 |
| 12 | Condenser CW inlet temp. (random) | 97.9 | 98.1 | 33 | 33 |
| 13 | Reaction kinetics (slow drift) | 91.3 | 90.9 | 228 | 222 |
| 14 | Reactor CW valve (sticking) | 99.9 | 99.9 | 3 | 3 |
| 15 | Condenser CW valve (sticking) | 2.2 | 2.2 | — | — |
| 16 | Unknown | 38.8 | 44.7 | 120 | 117 |
| 17 | Unknown | 96.0 | 97.9 | 15 | 15 |
| 18 | Unknown | 89.0 | 89.3 | 156 | 141 |
| 19 | Unknown | 13.1 | 25.8 | — | 78 |
| 20 | Unknown | 48.1 | 55.1 | 177 | 177 |

Mean detection rate over the 17 detectable faults: **PCA 77.4 %**, **DPCA 80.1 %**.
"—" = no run of 6 alarms in a row, which counts as a **missed detection**.
Per-statistic results are in `results/per_fault_results.csv`.

## Limitations

- Faults 3, 9 and 15 are **not detected**. Their effect is smaller than the normal noise, and the control loops
  absorb it. The same faults are reported as practically undetectable in the TEP literature.
- Faults 5, 10, 16, 19 and 20 are detected only partly. For fault 5, the controllers bring the plant back near
  normal after about 10 h, so the alarm drops off even though the fault is still active.
- There is one test run per fault, so each number comes from a single 40 h window. More seeds would give confidence intervals.
- The simulator's TEP and controller settings are not exactly the same as the Braatz benchmark files (`d00`–`d21`), so the numbers should be compared with published results only roughly.
