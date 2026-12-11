# Audio and derived features

The recordings and labels come from **In-the-Wild**, the collection accompanying *Does Audio Deepfake Detection Generalize?* by Nicolas Müller, Pavel Czempin, Franziska Dieckmann, Adam Froghyar and Konstantin Böttinger. The archive credits VocalSynthesis for contributing deepfakes. The dataset card lists CC BY-SA 4.0. The distributed sample recordings, derived feature arrays and annotated clip manifest carry the same attribution and license. [Dataset card](https://huggingface.co/datasets/mueller91/In-The-Wild) · [Paper](https://arxiv.org/abs/2203.16263) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Included files

| Path | Contents |
|---|---|
| [examples/31561.wav](examples/31561.wav) | Unmodified genuine training clip labelled Alec Guinness, 3.325 s. |
| [examples/17692.wav](examples/17692.wav) | Unmodified spoof training clip with the same speaker label, 3.323 s. |
| [features/](features/) | Eight compressed NumPy files containing the original and simulated-phone features for every retained clip, in manifest order. |
| [Feature index](features/index.json) | Array dimensions, per-file SHA-256 digests and the digest of the complete reconstructed float32 cache. |
| [Split manifest](../results/manifest.csv) | Original file name, speaker and label, with added split assignment, sample count, duration, decoded-sample hash and cache row. |

The dataset card describes 58 public figures. The supplied archive has 54 distinct speaker labels in its metadata. Every reported result uses the 54 verified labels. Each extracted array row has shape (2, 8, 64). Axis 0 holds original then simulated audio. Axis 1 holds consecutive segments. The first 32 entries on axis 2 are mean log-band powers and the final 32 are their population standard deviations. The release preserves the float32 values used for training.

## Rebuild from source audio

To repeat the full waveform audit and feature extraction, place the source ZIP at `data/release_in_the_wild.zip`. Run from the repository root:

```sh
curl -fL 'https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/eee168f92c367f8c82ff2cf42b6f61e362fd6211/release_in_the_wild.zip' -o data/release_in_the_wild.zip
make prepare
```

The archive is approximately 8.16 GB. The extractor reads WAVs directly from the ZIP. It writes the regenerated audit, manifest and raw feature cache under `runs/prepared/` and compares their manifest and array fingerprints to the published release. The four notebooks and `make reproduce` use the included features.
