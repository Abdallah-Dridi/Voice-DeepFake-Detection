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

To rebuild the features, place [the original ZIP](https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/eee168f92c367f8c82ff2cf42b6f61e362fd6211/release_in_the_wild.zip) in the project root and run `python prepare.py`. This optional step overwrites the feature files.

The test speakers were also used to evaluate an earlier version of this project. The comparison covers one simulated channel and one speaker split. Real phone calls may give different results.
