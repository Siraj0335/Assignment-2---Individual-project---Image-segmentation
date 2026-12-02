# Does an exponential moving average of the weights give a better final segmenter?

Siraj. Five-class semantic segmentation of background, person, car, chair and clock on the course mix of ADE20K and COCO images.

## What is compared

`Siraj-weight-averaging.ipynb` trains one network, a ResNet-101 encoder with ImageNet weights and a light U-Net decoder (decoder channels 192, 128, 96, 64, 48), three times with seeds 2501, 2502 and 2503. Inside each run two exponential moving averages of the weights are kept beside the raw weights and updated after every optimiser step. All three versions come from the same run, so they share data, initialisation, batch order, augmentation, loss and budget, and are scored at the same update.

| Arm | Weights used for prediction | BatchNorm statistics |
|---|---|---|
| raw | the optimiser's current weights | the raw network's own running statistics |
| EMA 0.99 | average with decay 0.99 (horizon of roughly 100 updates) | recomputed on a fixed set of training batches before every evaluation |
| EMA 0.999 | average with decay 0.999 (horizon of roughly 1,000 updates) | recomputed in the same way |

The averages get BatchNorm statistics recomputed on a fixed set of training centre squares, while raw keeps its own running statistics. Because that treats the arms differently, a copy of the raw network with statistics recomputed in the same way is scored at the final update as a control, so the effect of averaging can be told apart from the effect of recalibration.

The primary comparison is EMA minus raw in four-class test mIoU at the final update, with a paired bootstrap over test images and a decision rule written before training. A validation-chosen update is tested as a secondary comparison, with all three arms again taken from the same update. A per-image change distribution shows whether any difference is broad or carried by a few images. torchvision's DeepLabV3 ResNet-101 (COCO with VOC labels) is scored on the same test images as an outside reference; it has no clock class.

## Data placement

The notebook needs `RMDS_segmentation_dataset_semA_2026.zip` (700 JPEG images and `annotations.json`). It looks in the working directory and in `/content` for the zip or for an extracted folder holding `annotations.json` and `images/`. On Colab it opens an upload prompt if neither is found.

The Gemini test images go in a `gemini/` folder (`01.png` to `10.png` with `prompts.txt`) or in `Gemini-images.zip`, in the working directory or in `/content`. On Colab the notebook asks for them at the start if they are missing. Without them the Gemini stage prints a message and everything else still runs.

## Running on Colab

1. Open `Siraj-weight-averaging.ipynb` in Google Colab and pick a T4 GPU under Runtime, Change runtime type.
2. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to `/content` with the file panel (or answer the upload prompts when they appear).
3. Choose Runtime, Run all.
4. Read the timing pilot (stage 10). If the projected total is above the budget it names the value of `EPOCHS` to use; change it in the run sheet and run again.
5. When the last cell finishes, `siraj_artifacts.zip` downloads. Save it at once, because an idle runtime is wiped.

`START_CLEAN = 1` in the run sheet removes earlier evidence and weights first. If the session disconnects while the runtime is still alive, set it to 0 and choose Run all again: each finished training run is found by a key built from the training settings and the split manifest, and is read back instead of trained again. Any line of the run sheet can also be set from the environment with the prefix `SJ_`, for example `SJ_EPOCHS=40`.

Runtime: on a Colab Tesla T4 GPU the timing pilot in stage 10 projected 83.449 min against the budget of 110 min, so EPOCHS stayed at 60. The whole notebook took 43.2 min (last line of stage 22), of which the three training runs took 13.6, 13.9 and 13.7 min. The pilot overestimated by about a factor of two, so the default settings fit one session comfortably.

## Run order

The notebook is organised in 22 stages; each heading starts with its stage number.

| Stage | What it does |
|---|---|
| 1 | Run sheet, parser with `SJ_` overrides, logging, colours |
| 2 | Locates the dataset and the Gemini images, uploads on Colab |
| 3 | Category name mapping, mask decoding, overlap rule, label maps |
| 4 | Block colour-variance hash, duplicate groups, stratified 70/15/15 split, per-split class table |
| 5 | Exploration of the training split and the design choices it drives |
| 6 | Input pipeline and transform check |
| 7 | Network and parameter counts |
| 8 | Scoring functions and self-check |
| 9 | Averaging callback, BatchNorm rule, logging and keeper callbacks, training loop, rules fixed before training, design limits |
| 10 | Timing pilot and projection |
| 11 | Three training runs; test scoring at the final and kept updates; BatchNorm check and refreshed raw control |
| 12 | Validation curves and run table |
| 13 | Selection on validation |
| 14 | Test tables at matched updates |
| 15 | Paired bootstrap, decision and the BatchNorm control contrast |
| 16 | Per-image change distribution |
| 17 | Per-class change, change by image type, helped and hurt examples |
| 18 | BatchNorm source check for every arm |
| 19 | Pretrained comparator |
| 20 | Segmenting any image |
| 21 | Gemini images |
| 22 | Evidence archive |

## What the run writes

`siraj_artifacts/` (zipped to `siraj_artifacts.zip`):

| Path | Content |
|---|---|
| `tables/*.csv` | every printed table: category mapping, mask formats, instances, split manifest, per-split classes, exploration tables, class weights, rules, timing, validation curves per seed (`curve_seed*_<run key>.csv`), run ledger, run table, selection, test scores (long form), bootstrap contrasts with the control rows, per-image changes, class changes, BatchNorm check per seed (`bn_check_seed*_<run key>.csv`) and combined, comparator, Gemini class shares |
| `counts/counts_seed*_<run key>.npz` | per-image 5 by 5 confusion counts for validation and test, every arm, final and kept update, plus the refreshed raw control at the final update |
| `counts/comparator_test.npz` | the comparator's per-image confusion counts on test |
| `figures/*.png` | every figure in the notebook |
| `segment_demo/`, `gemini/` | label maps (PNG, values 0 to 4) and overlays with a legend |

`siraj_weights/` holds the kept weights of every arm and seed and the final-update test predictions. It is not in the archive because of its size.

## Segmenting a new image

After the notebook has run:

```python
net = load_deployed()                      # deployed arm and seed chosen on validation
labels = segment_file("my_photo.jpg", net, "my_outputs")
```

`labels` has the original height and width, with values 0 background, 1 person, 2 car, 3 chair, 4 clock. The label map and an overlay with a legend are saved in `my_outputs/`. `load_deployed(arm="ema999", seed=2502)` loads another arm or seed.

## Reproducibility

The split, data order, initialisation of the decoder and the augmentation draws are fixed by the seeds in the run sheet, and the split manifest is saved. GPU convolution kernels are not bit-for-bit deterministic, so a rerun gives slightly different numbers; the three seeds and the bootstrap intervals are there to show how large that variation is. Package versions are in `requirements.txt`, and the notebook installs only what Colab lacks.
