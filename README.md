# Voice deepfake detection under simulated phone-call conditions

Can a detector still distinguish synthetic speech from genuine speech after a recording passes through a narrowband phone channel? We scored the same recordings before and after transmission, then repeated the comparison with a detector exposed to simulated calls during training.

**Phone exposure improved spoof ranking at both training seeds. Its effect on decisions depended on the seed.** On 2,694 clips from eight held-out speakers, the original-trained CNN’s average precision fell from 0.981 to 0.931 under the simulated channel. Mixed training recovered 3.8 percentage points at the primary seed. At the thresholds chosen on validation, this reduced phone false alarms from 32 to 1 and increased missed spoofs from 273 to 411.

## Explore the project

Each notebook has saved outputs for reading on GitHub and can also run independently.

| Notebook | What it does |
|---|---|
| [1. Data and phone channel](notebooks/01_data_and_channel.ipynb) | Audits speaker separation and class balance, compares a WAV with its simulated call, and rebuilds the exact features for two examples. |
| [2. Training and validation](notebooks/02_training.ipynb) | Runs the learning checks, four architecture pilots, two reference models and both full CNN training policies at two seeds. Shows learning curves and the selected checkpoints. |
| [3. Model and inference](notebooks/03_model_and_inference.ipynb) | Loads the frozen CNN, traces a waveform through the learned layers and scores two example recordings. |
| [4. Final test](notebooks/04_final_test.ipynb) | Rescores every held-out clip with all six frozen models, checks decisions against the published predictions and measures sensitivity to individual speakers. |

The [research report](docs/research-report.pdf) gives the full method and interpretation. The [evaluation protocol](docs/protocol.md) specifies how we selected the architecture, checkpoints and decision thresholds before testing.

## Experiment

We used 31,779 mono 16 kHz WAVs from 54 identified speakers in the In-the-Wild archive. The split assigns 38 speakers to training, eight to validation and eight to test. Each original WAV is paired with the same clip filtered to 300–3,400 Hz, downsampled to 8 kHz, encoded and decoded with G.711 µ-law, then interpolated to 16 kHz. A 6,721-parameter temporal CNN scores eight consecutive segments of linear-frequency log-power features. Mixed training replaces each training clip with its phone version with probability 0.5. Both arms have the same batch size, number of epochs and clip order within each seed. [Data and attribution](data/README.md) · [Experiment settings](experiment.json)

| Detector | Original AP | Phone AP | Phone balanced accuracy | Phone false alarms | Phone missed spoofs |
|---|---:|---:|---:|---:|---:|
| Duration only | 0.539 | 0.539 | 0.576 | 104 | 774 |
| Spectral logistic regression | 0.974 | 0.938 | 0.636 | 0 | 714 |
| CNN, original training | 0.981 | 0.931 | 0.852 | 32 | 273 |
| CNN, mixed training | 0.966 | 0.970 | 0.790 | 1 | 411 |

The table uses the primary CNN seed (17), with 1,712 genuine clips and 982 spoofs per condition. Average precision (AP) measures ranking. Balanced accuracy averages recall for the two classes at the model’s frozen original-validation threshold. At seed 43, mixed training raised phone AP by 5.5 points and phone balanced accuracy by 3.9 points. [All metrics](results/metrics.csv) · [Paired per-clip scores](results/predictions.csv) · [Confusion matrices](results/figures/confusion.png) · [Learning curves](results/figures/learning.png)

![Within-speaker change in phone average precision under mixed training](results/figures/speaker_effects.png)

Four of the eight speakers saw a within-speaker phone AP gain at the primary seed. Omitting Martin Luther King reverses the pooled change from +3.8 to −0.6 points. The experiment measures one simulated channel on one speaker assignment. Common source recordings, synthesis methods and recording environments remain possible explanations for some of the predictive signal.

## Run locally

From the repository root, create a Python environment. The reference run used Python 3.14.10 on Linux and CPU-only numerical libraries.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m voice.infer data/examples/31561.wav --condition phone
```

Open the notebooks in Jupyter or VS Code with that interpreter, or run the commands below. The repository includes losslessly compressed inputs for all 31,779 paired clips. The first run restores a 125 MiB feature array under `runs/cache/`.

| Command | Result |
|---|---|
| `make notebooks` | Executes all four notebooks, including a full refit and held-out evaluation. |
| `make evaluate` | Reloads the published checkpoints and regenerates validation and test predictions under `runs/evaluation/`. |
| `make reproduce` | Refits from the distributed features, scores the new checkpoints and compares all 51,324 validation/test predictions with the published results. |
| `make prepare` | Rebuilds the manifest and features from the original WAV archive and checks both digests. See [raw data setup](data/README.md). |

The [model files](models/) and [freeze record](results/freeze.json) pair each checkpoint with its configuration and validation threshold. Reruns write to `runs/`. For a new recording, pass its path to `python -m voice.infer`. The input contract is a mono 16 kHz WAV containing at least 2,048 samples.
