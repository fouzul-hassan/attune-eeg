# TRUST-TSE

Official PyTorch implementation of the Interspeech 2026 long paper
*"Breaking Shortcut Learning for Cross-Trial EEG-Guided Target Speech Extraction via Two-Stage Training"*

[Published paper (ISCA)](https://doi.org/10.21437/Interspeech.2026-595)


## Requirements
- Python 3.12
- PyTorch 2.10.0
- Hardware: tested on a single NVIDIA RTX 3090 GPU (24 GB)

To install the dependencies, run:
```bash
pip install -r requirements.txt
```

## Datasets
The preprocessed datasets and the corresponding metadata files used in the paper are available on the Open Science Framework (OSF):

https://osf.io/8h3x5/overview?view_only=3e2dbf215eb547f7b2799e1c87588091

After downloading, place the files in your preferred local directories. You will need to point the configuration files to these locations before training (see [Usage](#usage)).

### Dataset Access and Attribution

This project uses the publicly available KUL and DTU auditory-attention EEG datasets. The OSF link above is provided solely as a convenience for running this code with the expected file structure, metadata, and configuration format.

We claim no ownership of the original datasets, including the EEG recordings, audio recordings, speech stimuli, and preprocessing pipelines released by the original dataset authors. The raw audio and preprocessed EEG/audio files used in this work are taken directly from the original dataset releases; this repository introduces no additional dataset-level preprocessing.

The datasets remain subject to their original licenses and terms:

- **KUL Auditory Attention Detection Dataset**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).
- **DTU EEG and audio dataset for auditory attention decoding**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).

Users are responsible for complying with the original dataset licenses, including their attribution and non-commercial-use requirements. When using these datasets, please cite the original dataset publications. In case of any conflict, the original dataset licenses and terms take precedence.

## Usage
Before running the code, update `log_dir`, `metadata_path`, `audio_dir`, and `eeg_dir` in the config `.yaml` files to match the paths where you saved the downloaded OSF data.

To reproduce the results reported in the paper (e.g., SI-SDR and accuracy), run the commands below. Note that these scripts train the models from scratch and run evaluation automatically once training finishes.

### KUL dataset
```bash
python train.py --config-name config_KUL
```
### DTU dataset
```bash
python train.py --config-name config_DTU
```

### A Note on Reproducibility
Our architecture uses `torch.nn.functional.interpolate` with `mode='linear'`, which currently lacks a fully deterministic implementation in PyTorch. As a result, bit-exact reproducibility cannot be guaranteed across different hardware or runs.

To account for this, the metrics reported in the paper are averaged over multiple cross-trial folds and random seeds, giving 8 independent runs per configuration. When reproducing these experiments, individual runs are expected to align closely with the reported means and standard deviations.

## Acknowledgments

This implementation builds upon the official NeuroHeed code, released as part of the
[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) toolkit by the
Speech Lab of the Institute for Intelligent Computing, Alibaba Group
(see `train/target_speaker_extraction`, Sub-Task 4: Neuro-steered Speaker Extraction
Conditioned on EEG Signals). We thank the authors for releasing their code.

NeuroHeed is described in:

> Z. Pan, M. Borsdorf, S. Cai, T. Schultz, and H. Li,
> "NeuroHeed: Neuro-steered speaker extraction using EEG signals,"
> *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 2024.

Portions of this repository are adapted from the ClearerVoice-Studio codebase, which is
licensed under the Apache License 2.0. Its original copyright notice and license are
retained in the `LICENSE` file, and files adapted from that codebase carry a notice
indicating the modifications made in this work.

## License

This repository is released under the Apache License 2.0 (see [`LICENSE`](LICENSE)).
Code adapted from ClearerVoice-Studio remains under its original Apache License 2.0; the
corresponding copyright and attribution notices are retained in the same `LICENSE` file.

## Citation
If you find this work useful, please consider citing our paper:

```bibtex
@inproceedings{shin2026trusttse,
  title     = {Breaking Shortcut Learning for Cross-Trial EEG-Guided Target Speech Extraction via Two-Stage Training},
  author    = {Shin, Wonchul and Choi, Inyong and Lee, Kyogu},
  booktitle = {Interspeech 2026 [Long Track]},
  year      = {2026},
  pages     = {4374--4383},
  doi       = {10.21437/Interspeech.2026-595}
}
```
