# DINO-WM: PushT Experimental Reproduction

An experimental reproduction and evaluation of an action-conditioned visual world model on the PushT robotic manipulation benchmark, based on the original [DINO-WM project](https://github.com/gaoyuezhou/dino_wm).

The project investigates whether a transformer-based predictor can forecast future visual representations using observation history, actions, and proprioceptive information.

## Project Overview

The model uses pretrained DINOv2 visual features and a transformer predictor to predict future latent representations.

### Architecture

- **Visual encoder:** DINOv2 ViT-S/14
- **Visual representation:** 384-dimensional patch features
- **Predictor:** Transformer-based ViT predictor
- **Action conditioning:** Learned action embeddings
- **Proprioception:** Learned proprioceptive embeddings
- **Input history:** 3 frames
- **Prediction horizon:** 1 step
- **Decoder:** Disabled; evaluation is performed in latent feature space.

The combined representation has 404 dimensions per patch: 384 visual, 10 proprioceptive, and 10 action dimensions.

## Experimental Setup

| Parameter | Value |
|---|---:|
| Environment | PushT |
| Training rollouts | 5,000 |
| Configured epochs | 5 |
| Completed epochs | 2 |
| Batch size | 16 |
| Frame skip | 5 |
| History frames | 3 |
| Prediction frames | 1 |
| Validation windows | 212 |
| Training encoder | Frozen |
| Training predictor | Enabled |
| Decoder | Disabled |

The trajectory dataset implementation was modified to randomly permute trajectory windows and retain every tenth window (`stride=10`).

## Results

### Visual latent prediction

| Metric | Result |
|---|---:|
| Model visual latent MSE | 0.137201 |
| Persistence baseline MSE | 0.335071 |
| Aggregate MSE improvement | 59.05% |
| Model cosine similarity | 0.987804 |
| Persistence cosine similarity | 0.970477 |

The predictor achieved approximately 59.05% lower visual latent MSE than the persistence baseline.

### Action ablation

| Condition | Visual latent MSE |
|---|---:|
| Actual actions | 0.137201 |
| Zero actions | 0.277683 |
| Shuffled actions | 0.292640 |

These experiments indicate that correctly matched action inputs are useful for prediction.

### Bootstrap analysis

Per-window bootstrap confidence intervals were calculated using 10,000 resamples across 212 validation windows.

| Comparison | Mean MSE improvement | 95% CI |
|---|---:|---:|
| Persistence vs actual actions | 0.197870 | [0.183443, 0.212810] |
| Zero actions vs actual actions | 0.140483 | [0.130375, 0.150992] |
| Shuffled actions vs actual actions | 0.155439 | [0.141694, 0.169562] |

The mean per-window percentage improvement over persistence was 57.71%, with a 95% bootstrap interval of [55.70%, 59.57%].

Note: These are window-level bootstrap intervals. Since windows may be correlated or overlap within trajectories, they should not be interpreted as trajectory-level uncertainty estimates.

## Repository Structure

```text
dino-wm-pusht-reproduction/
├── configs/
│   └── pusht_experiment.yaml
├── notebooks/
│   ├── 01_training.ipynb
│   └── 02_evaluation.ipynb
├── results/
│   └── validation_metrics.json
├── src/
│   └── traj_dset.py
├── figures/
├── LICENSE
└── README.md

