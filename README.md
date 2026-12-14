# DSP-Net

Code for **DSP-Net: Reusing deep supervision predictions as target priors for infrared small target detection**.

Many U-shaped networks attach deep supervision to the decoder and discard its multi-scale predictions at inference. DSP-Net reuses these predictions as target priors, without extra labels or prediction heads.

- **PG-HRCE** (prior-gated high-resolution context exchange) uses the coarsest prior to steer the exchange between two encoder levels.
- **PSA** (prior-propagating superpixel aggregation) propagates the prior over superpixels of the full-resolution decoder feature before the output.

The modules are in [`model/modules.py`](model/modules.py), and the network is in [`model/dspnet.py`](model/dspnet.py).

## Results

One configuration trained on the three datasets together, threshold 0.5:

| Test set | IoU (%) | nIoU (%) | Pd (%) | Fa (10^-6) |
|---|---|---|---|---|
| IRSTD-1K | 68.40 | 67.36 | 94.28 | 16.09 |
| NUDT-SIRST | 93.75 | 94.09 | 98.62 | 2.39 |
| NUAA-SIRST | 75.76 | 78.82 | 96.58 | 10.56 |

The network has 11.97 M parameters. The weights reported for each test set are selected on that test set, as described below. The three weights of the table are on the [release page](https://github.com/BlackWarderZZ/DSP-Net/releases/tag/v1.0).

## Installation

Install PyTorch (2.3 or later) for your CUDA version from [pytorch.org](https://pytorch.org), and then run:

```bash
pip install -r requirements.txt
```

## Data

Download NUAA-SIRST, NUDT-SIRST, and IRSTD-1K from their original authors and arrange them as follows. The image names of the training and test sets are in `splits/`.

```
datasets/
  NUAA-SIRST/images/*.png   NUAA-SIRST/masks/*.png
  NUDT-SIRST/images/*.png   NUDT-SIRST/masks/*.png
  IRSTD-1K/images/*.png     IRSTD-1K/masks/*.png
```

An image and its mask have the same file name.

| Dataset | Training | Test |
|---|---|---|
| NUAA-SIRST | 213 | 214 |
| NUDT-SIRST | 663 | 664 |
| IRSTD-1K | 800 | 201 |

## Training

```bash
python train.py --data ./datasets --seed 42
```

The defaults are the settings of the paper: 256 x 256 crops, batch size 16, Adam with a learning rate of 1e-3 and cosine annealing to 1e-5 over 600 epochs, mixed precision, and a moving average of the weights with a decay of 0.999. DSP-Net was trained with the seeds 42, 3407, 2025, and 1.

The run folder keeps the best weights of each test set. The reported weights are chosen among the saved weights of all seeds:

```bash
python select_weights.py runs/<run 1> runs/<run 2> --data ./datasets
```

Among the saved weights whose IoU is within one point of the best IoU, the script takes those whose Pd-Fa curve has the highest mean Pd.

## Test

To reproduce the results table, download the weights from the [release page](https://github.com/BlackWarderZZ/DSP-Net/releases/tag/v1.0) into `weights/` and test each one on its test set:

```bash
python test.py --weights weights/DSP-Net_IRSTD-1K.pth --data ./datasets --dataset IRSTD-1K
python test.py --weights weights/DSP-Net_NUDT-SIRST.pth --data ./datasets --dataset NUDT-SIRST
python test.py --weights weights/DSP-Net_NUAA-SIRST.pth --data ./datasets --dataset NUAA-SIRST
```

To test the weights of your own run and save the predictions:

```bash
python test.py --weights runs/<run>/<file>.pth --data ./datasets --save predictions
```

## Ablation study

| Model | Options of `train.py` |
|---|---|
| Baseline | `--no_hrce --no_sr --no_psa` |
| + HRCE | `--no_prior_gating --no_sr --no_psa` |
| + Prior gating | `--no_sr --no_psa` |
| + SR | `--no_psa` |
| + PSA (DSP-Net) | none |
| PSA without superpixels, prior, or image | `--psa_no_superpixels`, `--psa_prior none`, `--psa_no_image` |
| PSA with the prior at 1/4 scale | `--psa_prior p3` |
| Propagation steps and cell size | `--psa_steps 1`, `2`, `8`; `--psa_grid 4`, `16` |

## Acknowledgments

The baseline is [SCTransNet](https://github.com/xdFai/SCTransNet). The data splits and the matching rule of the metrics follow [BasicIRSTD](https://github.com/XinyiYing/BasicIRSTD). The superpixel assignment follows superpixel sampling networks and SPFormer. We thank the authors for their work.
