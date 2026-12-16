# Voice deepfake detection

How well does a CNN detect fake speech after we simulate a phone call? [Open the notebook](validation.ipynb) to see the training curves, predictions and test results.

## Run the notebook

Use Python 3.11 or later with a compatible TensorFlow wheel. The saved run used Python 3.14 and TensorFlow 2.22 on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open `validation.ipynb` in VS Code with the Jupyter extension, select the environment and run all cells from the project root. Both CNNs train from scratch. The prepared features are included.

## Data

[In-The-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild) accompanies [Does Audio Deepfake Detection Generalize?](https://arxiv.org/abs/2203.16263) by Nicolas Müller, Pavel Czempin, Franziska Dieckmann, Adam Froghyar and Konstantin Böttinger. The archive credits VocalSynthesis for contributing deepfakes. The two example recordings, derived features and annotated metadata are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- `data/clips.csv` lists the files in feature order. We kept the earlier speaker split, which used label counts to balance speaker contributions. There are 38 training, 8 validation and 8 test speakers.
- `data/features/` contains the original and simulated phone features for each clip. Each version has 8 time segments and 64 measurements per segment.
- `data/examples/` contains a genuine clip (31561.wav) and a fake clip (17692.wav) labelled Alec Guinness. Both are from the training set.

## Rebuild from the ZIP

The notebook runs with the prepared files. To reproduce their creation, run these commands from the repository root with the Python environment activated. The download is 8,161,489,023 bytes. Skip the first command if the ZIP is already present.

```bash
curl -fL 'https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/eee168f92c367f8c82ff2cf42b6f61e362fd6211/release_in_the_wild.zip' -o release_in_the_wild.zip
echo '46665f30a6758b45642c659c7e0e80da2ba3d121b064716824a56a010ddf9e1a  release_in_the_wild.zip' | sha256sum -c -
python prepare.py
```

This revision matches our local ZIP by size and SHA-256. The original download command was not recorded. Earlier notes compared the totals with a Kaggle copy. We used the metadata inside this ZIP for the experiment.

[prepare.py](prepare.py) reads the WAV files directly from the archive and writes a new `rebuilt/clips.csv` and eight files under `rebuilt/features/`. To train from those files, change `data = Path("data")` to `data = Path("rebuilt")` in the first notebook cell and run all cells. The two example WAVs remain under `data/examples/`. They are unmodified copies from the ZIP, chosen to show both labels for the same speaker at similar durations. To extract them again, use `unzip -jo release_in_the_wild.zip release_in_the_wild/31561.wav release_in_the_wild/17692.wav -d data/examples`.

To compare the new metadata and all feature rows with the included files, run this Python code from the project root. Compare the arrays themselves because compressed files can have different timestamps or compression settings.

```python
from pathlib import Path
import numpy as np
import pandas as pd

pd.testing.assert_frame_equal(pd.read_csv("data/clips.csv"), pd.read_csv("rebuilt/clips.csv"))
for file in sorted(Path("data/features").glob("*.npz")):
    saved = np.load(file)["features"]
    rebuilt = np.load(Path("rebuilt/features") / file.name)["features"]
    np.testing.assert_allclose(saved, rebuilt, atol=0.001)
print("Metadata and features match")
```

### How the files were made

1. **Check the recordings.** We matched filenames to metadata, checked the two labels for each speaker, decoded the samples and checked their rate, channel count, length and finite values. All 31,779 recordings passed. Durations ranged from 0.438 to 24.991 seconds. No two decoded waveforms had the same SHA-256 hash. The rebuild stops on inconsistent data instead of silently dropping clips.
2. **Choose speakers.** The first split used a shuffle of the sorted speaker names with seed 42. For validation and test, we counted each speaker's share of genuine clips and share of fake clips separately. We identified the most dominant speakers and tried all 38 × 37 ordered pairs of distinct training replacements. The pair with the smallest worst share across both sets and classes won. Ties follow the sorted speaker order. The exploratory notebook only previewed the swaps. The preparation step applied them before fitting.
3. **Keep the rows aligned.** WAVs are stored in a different order from the CSV. We used the filename to put each result back into its original metadata row. Each compressed file covers up to 4,000 rows. File `04000.npz` starts at row 4,000, counting from zero.
4. **Create both inputs.** We simulated the call with a fourth-order Butterworth bandpass, resampling, G.711 μ-law encoding and decoding, then resampling back to the original rate. For each version we applied a Hann window to 256-sample frames, discarded the zero-frequency bin and averaged every four remaining power bins. We converted power to dB with a floor of −100 dB. Each of the eight parts stores 32 means followed by 32 standard deviations. The notebook rebuilds both versions of two examples and checks them against the saved rows.
5. **Train and evaluate.** The notebook recomputes scaling from the training set and trains both Keras models in memory. Run the training cells before inference. No saved model from an earlier experiment is loaded. Each of the four test conditions uses exactly the same 2,694 clip IDs. The phone copy is a second observation of the same recording.

| Set | Initial dominant speaker | Replacement | Largest share before | Largest share after |
|---|---|---|---:|---:|
| Validation | Bill Clinton | 2Pac | 65.0% | 31.0% |
| Test | Barack Obama | Martin Luther King | 73.4% | 36.5% |

The two speakers who left validation and test moved into training. The shares describe the largest contribution by any speaker to either class within the set. They do not measure accuracy.

### Reading the model and results

The convolution has 32 filters, each with 3 × 64 weights and one bias. That gives 6,176 parameters. Average pooling has no weights. The hidden layer adds 528 parameters and the output adds 17, for 6,721 trainable parameters in total. The first two layers with weights use ReLU. The last uses a sigmoid. We used Keras Adam with its default learning rate of 0.001.

For example, the mixed model on simulated calls correctly classified 1,706 genuine clips and 748 fakes. Its accuracy was (1,706 + 748) / 2,694 = 91.1%. Of its 754 fake predictions, 748 were correct, giving 99.2% precision. It found 748 of 982 fakes, giving 76.2% recall. This difference is why we report the confusion matrices alongside accuracy.

## Earlier experiments

The [earlier project version](https://github.com/Abdallah-Dridi/Voice-DeepFake-Detection/tree/62dd58423d9eeeefbfecac9f02f84649f12ee953) contains the original preparation, training, inference, saved models and report. We kept its split and audio features. We simplified the training code and reran the experiment for the current notebook.

- We first checked that a small neural network and a CNN could learn 16 examples. We then compared both models using either the whole recording or the middle half on 4,096 training clips. The whole-clip CNN had the highest mean validation average precision across the two audio conditions (0.841). We also tested duration alone and logistic regression on spectral features. [Earlier runs](https://github.com/Abdallah-Dridi/Voice-DeepFake-Detection/blob/62dd58423d9eeeefbfecac9f02f84649f12ee953/results/runs.csv)
- The earlier NumPy CNN used seeds 17 and 43, 18 epochs and a fresh choice of original or phone audio each epoch for mixed training. We selected the epoch by validation average precision and chose each threshold using original validation balanced accuracy. The current Keras run uses seed 42, one fixed set of replacements, epoch 10 and a common threshold of 0.5. This is why the two versions have different results.
- We checked scores by speaker, duration and recording properties. In the earlier seed-17 run, mixed training improved phone average precision by 3.8 percentage points overall. Omitting Martin Luther King changed that difference to −0.6 points. Average precision measures ranking across thresholds. It is different from the accuracy and precision at 0.5 reported in the current notebook. [Earlier sensitivity analysis](https://github.com/Abdallah-Dridi/Voice-DeepFake-Detection/blob/62dd58423d9eeeefbfecac9f02f84649f12ee953/results/leave_one_out.csv)

The earlier work already evaluated these test speakers. The current results describe a repeat comparison on known data. A fresh evaluation would require new speakers or an independent dataset. Neither experiment tested real calls.

## Software used

The saved notebook ran on Linux with Python 3.14, TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, SoundFile 0.14.0, scikit-learn 1.10.0 and Matplotlib 3.11.2. The requirements file allows other compatible versions. Training results may vary across environments.
