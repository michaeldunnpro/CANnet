# U-Net spot segmentation in plain numpy

A small 2D U-Net, written from scratch in numpy (no deep-learning framework), trained on the
synthetic spot images from [`synthetic/`](../synthetic/README.md) to segment the half-max
region of each current spot. `predict.py` runs it on real `.ibw` images and overlays the spots it
finds.

```bash
pip install -r requirements.txt

# 0. Data (see synthetic/README.md). Hold out D2 entirely for validation.
python synthetic/sort_spots.py 1 2 3 4
python synthetic/make_synthetic.py --n 2000 --exclude D2 --out synthetic_output/train
python synthetic/make_synthetic.py --n 200 --include D2 --seed 1 --out synthetic_output/val

# 1. Check the backward passes (finite differences, float64)
python unet/test_gradients.py

# 2. Train (about 6 min per epoch of 2000 images on 4 CPU cores)
python unet/train.py --epochs 8

# 3. Use it on real images
python unet/predict.py 1 --bias 1.0             # dataset 1 at +1.0 V
python unet/predict.py 1 2                      # every bias of datasets 1 and 2
python unet/predict.py 3 --bin 4                # 10 nm zooms: bin harder (see "Scale")
```

Training writes `unet_output/run/` (`weights.npz`, `log.csv`, `curves.png`, `summary.json`),
and prediction writes `unet_output/predictions/` (per-image figures, overview grids and
`spots.csv`). Both folders are git-ignored.

## Files

| File | Contents |
|---|---|
| `layers.py` | `Conv2d` (im2col plus one matmul), `ConvTranspose2x2`, `GroupNorm`, `LeakyReLU`, `MaxPool2`, `Sequential`, and the conv block. Each has a forward and an explicit backward pass. |
| `model.py` | `UNet`: encoder, bottleneck, decoder with skip concatenation, 1x1 head; save and load to `.npz` |
| `losses.py` | BCE with logits, soft Dice, their sum, and hard Dice for evaluation |
| `optim.py` | AdamW, global gradient-norm clipping, warm-up plus cosine learning-rate schedule |
| `data.py` | loading shards, the shared input normalisation `prepare`, batching with flips |
| `train.py` | training loop with validation, checkpointing of the best epoch, logs and curves |
| `predict.py` | inference on `.ibw` images, spot table, overlays, IoU against the classical half-max borders |
| `test_gradients.py` | finite-difference checks of every layer, the loss and a whole small U-Net |

## The network

```
input 1 x 128 x 128 (256 px image binned 2x2, divided by its pixel noise)
enc0  [3x3 conv - GroupNorm - LeakyReLU] x2    16 ch  128 px  -------------- skip
enc1  maxpool, block                           32 ch   64 px  ---------- skip
enc2  maxpool, block                           64 ch   32 px  ------ skip
enc3  maxpool, block                          128 ch   16 px  -- skip
bottleneck  maxpool, block                    256 ch    8 px
dec3..dec0  2x2 transposed conv, concat skip, block (mirror of the encoder)
head  1x1 conv -> 1 logit per pixel (spot / background)
```

That is about 1.9 M parameters with the defaults (`--base 16 --depth 4`). The receptive field
is about 140 binned pixels, which covers the largest training spots plus their surroundings.
That matters because the half-max border is defined relative to the local background.

## Architecture survey and choices

| Architecture | Key idea | Relevance here |
|---|---|---|
| U-Net ([Ronneberger et al. 2015](https://arxiv.org/abs/1505.04597)) | Contracting and expanding paths with skip connections that concatenate encoder features into the decoder. Designed for small biomedical datasets with heavy augmentation. | The base design used here. |
| 3D U-Net / V-Net ([Milletari et al. 2016](https://arxiv.org/abs/1606.04797)) | Volumetric version with residual stages. Introduced the soft Dice loss for class imbalance. | Dice loss is used here, because spots are about 7 % of pixels. |
| Residual U-Net ([Zhang et al. 2017](https://arxiv.org/abs/1711.10684)) | Residual units inside each U-Net stage for easier optimisation of deeper nets. | Not needed at this depth. It is the first thing to try if the model is made deeper. |
| Attention U-Net ([Oktay et al. 2018](https://arxiv.org/abs/1804.03999)) | Attention gates on the skips suppress irrelevant background regions. | Could help against streaks, but adds parameters for a problem with one simple class. |
| UNet++ ([Zhou et al. 2018](https://arxiv.org/abs/1807.10165)) | Nested, dense skip pathways that narrow the semantic gap between encoder and decoder. Deep supervision. | Several times the compute of a U-Net, which is too costly in numpy. |
| UNet 3+ ([Huang et al. 2020](https://arxiv.org/abs/2004.08790)) | Full-scale skip connections from every encoder level to every decoder level. | Same trade-off as UNet++. |
| TransUNet ([Chen et al. 2021](https://arxiv.org/abs/2102.04306)) | Transformer encoder for global context plus a U-Net decoder. | Needs large datasets or pretraining. Our context needs are local. |
| nnU-Net ([Isensee et al. 2021](https://www.nature.com/articles/s41592-020-01008-z), [arXiv](https://arxiv.org/abs/1809.10486)) | No new architecture: a plain U-Net whose preprocessing, patch size, depth and training are configured by fixed rules. It won or placed highly across many segmentation challenges. | Source of most of the training choices below. |
| nnU-Net revisited ([Isensee et al. 2024](https://arxiv.org/abs/2404.09556)) | Under rigorous validation, CNN U-Nets (including residual and ConvNeXt encoders) still beat recent Transformer and Mamba models. | Supports staying with a plain CNN U-Net. |
| AtomAI ([Ziatdinov et al. 2022](https://arxiv.org/abs/2105.07485)) | U-Net-style fully convolutional nets trained on simulated or synthetic images for atom and defect finding in electron and scanning probe microscopy. | Closest application: microscopy segmentation trained on synthetic data, as done here. See also [Ziatdinov et al. 2017](https://arxiv.org/abs/1801.05860). |

The [nnU-Net paper](https://arxiv.org/abs/1904.08128) fixes these "blueprint" choices: instance
normalization, leaky ReLU (slope 0.01), cross-entropy plus Dice loss, SGD with Nesterov momentum
0.99 starting at 0.01 with poly decay, deep supervision, strided-conv downsampling, transposed-conv
upsampling, mirroring and other augmentation, and downsampling until feature maps reach 4 px.

What this implementation takes from that and why:

| Choice | Here | Reason |
|---|---|---|
| Block | (3x3 conv, norm, LeakyReLU 0.01) x2 | nnU-Net block |
| Normalisation | GroupNorm with 8 groups ([Wu & He 2018](https://arxiv.org/abs/1803.08494)); `--groups` equal to channels gives instance norm | Does not depend on batch size. Batch norm is poor with the small batches a CPU affords. |
| Downsampling | 2x2 max pooling | Original U-Net. It is cheaper than strided convolution in numpy and has no parameters. |
| Upsampling | 2x2 transposed conv, stride 2 | nnU-Net and U-Net. With kernel equal to stride there is no [checkerboard artefact](https://distill.pub/2016/deconv-checkerboard/). |
| Depth | 4 poolings (128 to 8 px) | Close to nnU-Net's "stop at about 4 px" rule, with a receptive field larger than the spots |
| Loss | BCE + soft Dice | nnU-Net. Dice handles the class imbalance. |
| Optimiser | AdamW ([Loshchilov & Hutter 2019](https://arxiv.org/abs/1711.05101)), learning rate 2e-3, weight decay 1e-4 on conv weights, warm-up then cosine decay, gradient-norm clip 12 | nnU-Net's SGD schedule assumes about 250,000 steps. With a few thousand CPU steps, Adam-type optimisers converge faster. The clip value is nnU-Net's. |
| Augmentation | Horizontal and vertical flips only | Transposes and 90 degree rotations would turn the horizontal scan-line streaks vertical, which never happens in real data. Shape, size, depth and noise variety comes from the generator itself. |
| Deep supervision | Not used | It mainly speeds up training of deep 3D nets. Left out to keep the code small. |
| Input | 2x2 binning, then divide by the pixel-scale noise (`data.prepare`) | Halves compute. The same function runs on synthetic and real images, so the network sees matching inputs. |

## Results of the bundled model

`unet/weights/unet_spots_v1.npz` (7 MB) comes from the command sequence above: 2000 training images
without D2, validation on 200 D2-only images, and 8 epochs that took 49 min on 4 CPU cores. Its
synthetic validation pixel Dice was 0.72 at epoch 3, the epoch kept. Later epochs had a slightly
lower validation loss but the same Dice. `predict.py` uses these weights unless you have trained
your own.

The synthetic Dice is held down by the deliberately faint spots in the generator, with depths
down to 1 times the pixel noise. On real images the model matches the classical half-max borders
well:

| Data | Good half-max spots | Median IoU | Missed |
|---|---|---|---|
| D1 (backgrounds and spots used in training) | 41 | 0.78 | 0 |
| D2 (held out entirely) | 46 | 0.73 | 0 |
| D3 zooms (`--bin 4`) | 10 | 0.93 | 0 |

It also outlines spots where the classical detector finds nothing, for example D2 at -0.7 V and
-1.6 V. It produces a few false regions, such as a broad bright patch in D2 at -2.0 and -1.9 V.
In D2, 11 of the 63 predicted regions have no classical counterpart. Some of those are real
spots and some are not, so check `overview_<dataset>.png`. The U-Net regions run slightly larger
than the half-max regions, which accounts for most of the IoU gap.

## Scale

The training spots are 9 to 115 px across at full resolution, which is 4.5 to 57 px after binning.
The 86 nm scans (D1, D2) fall well inside that range at `--bin 2`. The 10 nm zoom spots are about
140 px across, so use `--bin 4` for D3 and D4.

## Validation

Training reports the hard Dice on the synthetic validation set. With the commands above, that
set uses only D2 spots and D2 backgrounds, none of which were seen in training.

`predict.py` also compares the network on real images with the classical half-max regions from
`synthetic/sort_spots.py`. For every spot the sorter calls good, it reports the IoU between the
U-Net region and the half-max region, counting missed spots as 0. Because the model only ever saw
synthetic data, this real-data IoU (D2 in particular, since it was held out) is the honest
measure. Treat the synthetic Dice as an upper bound.
