# Reproducing ResNet on CIFAR-10 (He et al., 2015)

![tests](https://github.com/SUBHAM09713/resnet-cifar10-reproduction/actions/workflows/tests.yml/badge.svg)

A from-scratch PyTorch reproduction of the CIFAR-10 experiments in [*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385) (He, Zhang, Ren & Sun, 2015, section 4.2). The paper's central claim: **plain deep networks get worse as they get deeper, even on training data, and residual (shortcut) connections fix this.** I trained the 20- and 56-layer networks with and without shortcuts, on the paper's exact training schedule, on a 4 GB laptop GPU.

## Results

| Network | Parameters | Test error (ours) | Test error (paper, Table 6) | Final training error | Training time (RTX 3050) |
|---|---|---|---|---|---|
| ResNet-20 | 0.27 M | **8.63%** | 8.75% | 0.6% | 27 min |
| ResNet-56 | 0.85 M | **6.74%** | 6.97% | 0.04% | 54 min |
| Plain-20 | 0.27 M | 9.21% | – | 1.2% | 20 min |
| Plain-56 | 0.85 M | 12.49% | – | **4.1%** | 49 min |

Both ResNet numbers land within 0.25 points of the paper, slightly better in each case. The parameter counts match the paper exactly (checked in the tests).

![error curves](assets/error_curves.png)

*Like the paper's Figure 6: thin lines are training error, bold lines test error. The drops at 32k and 48k iterations are the learning-rate cuts.*

What reproduces:

- **The degradation problem.** Going from 20 to 56 layers makes the plain network *worse*: 9.21% → 12.49% test error. The training error rises too, from 1.2% to 4.1%. Because the deeper plain network fits even its own training data worse, this isn't overfitting. It is harder to optimise, which is the paper's argument.
- **Shortcuts fix it.** With identity shortcuts, the same depth increase *helps*: 8.63% → 6.74% test, with training error falling from 0.6% to almost zero. The only difference between Plain-56 and ResNet-56 is the shortcut; they have exactly the same parameters.
- **The gap grows with depth**: at 20 layers, shortcuts help by 0.6 points; at 56 layers, by 5.8 points.

## Setup, and where it differs from the paper

Same as the paper:
- Architecture: 6n+2 layers (n = 3 and 9) with 16/32/64 filters, global average pooling and "option A" shortcuts (identity; when the size changes, subsample and pad the new channels with zeros, so no extra parameters).
- Training: SGD with momentum 0.9, weight decay 1e-4, batch 128, learning rate 0.1, divided by 10 at 32k and 48k iterations, stopped at 64k (about 164 epochs). He initialisation.
- Augmentation: pad 4 pixels, random 32×32 crop, random horizontal flip. Train on all 50k images, report error on the 10k test images.

Different:
- **Normalisation**: per-channel mean/std instead of per-pixel mean subtraction.
- **Mixed precision** (FP16 with loss scaling) to fit and speed up training on a 4 GB GPU. Data augmentation also runs on the GPU, so the whole run never waits for the CPU.
- **One run per network.** The paper's ResNet-20/56 numbers are also single runs, but the difference between our 6.74% and their 6.97% is within normal seed-to-seed variation (a few tenths of a point), so "slightly better" shouldn't be read as an improvement.
- The reported number is the error **after the last iteration**, not the best epoch, so there is no selection on the test set.

## How it works

- `rescifar/model.py`: the CIFAR networks with an on/off switch for the shortcuts.
- `rescifar/train.py`: the training loop. CIFAR-10 is kept on the GPU as uint8 and augmented there in batches. Checkpoints are saved every 10 epochs, and an interrupted run resumes where it stopped.
- `rescifar/run.py`: trains the four networks and writes `results/`.
- Tests check the parameter counts against the paper, the depth, that plain networks have no shortcuts, the zero-padding shortcut, the learning-rate schedule and the augmentation.

## Run it

```bash
pip install -r requirements.txt
python -m rescifar.run          # ~2.5 h on an RTX 3050; SMOKE=1 for a 2-minute check
pytest -q
```

## Not reproduced here

- ResNet-110 and the 1202-layer network: same code (`build("resnet110")`), but ~2 h and much longer to train on this GPU. ResNet-110 also needs the paper's 0.01 learning-rate warm-up.
- Results averaged over several seeds.
