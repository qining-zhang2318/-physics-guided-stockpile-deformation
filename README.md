## Dataset and pretrained weights

The simulation dataset and pretrained model weights are available
on [Zenodo](https://doi.org/10.5281/zenodo.25404139).



# Physics-guided learning for predicting stockpile deformation induced by wheel loader excavation

PyTorch implementation of the two-stage excavation model, main experiments and ablations. The model predicts a signed change in terrain height from the initial surface, initial pose and bucket trajectory.

## Quick start

Use Python 3.10 and run commands from the directory containing this README. Download `simulation_data.zip` and `weights_main.zip` from the accompanying Zenodo dataset. Extract them into this directory, preserving their internal paths.

```bash
python -m pip install -r requirements.txt
python -m zipfile -e simulation_data.zip .
python -m zipfile -e weights_main.zip .
python -m stockpile.evaluate --variant full --seed 42
```

Skip the two extraction commands if the archives have already been unpacked. The default paths are `data/dirt/test.csv` and `weights/main/index.json`. Use `--data` and `--weights` to specify other roots. CUDA is selected when available. Pass `--device cpu` to run on the CPU.

## Experiments

The command-line interfaces share the model definitions and preprocessing. Each weight archive includes an index of its variants, checkpoint epochs and seeds. Extract additional archives at the same level as the first two.

| Archive | Variants | Experiment |
|---|---|---|
| `weights_main.zip` | `full`, `nfd` | Full scene, proposed model and matched neural field dynamics baseline |
| `weights_main.zip` | `local`, `trajectory4`, `trajectory64` | Matched local windows, proposed model and two trajectory-conditioned world models |
| `weights_ablations.zip` | `A0` through `A6` | No heatmap, learned only, geometry, geometry with contact, geometry with material, fixed prior, full model |
| `weights_ablations.zip` | `S0` through `S3` | Both fusion and gate, gate only, fusion only, neither |
| `weights_ablations.zip` | `C0`, `C3`, `N0`, `N1` | FP32 controls, auxiliary mask and height-only architectures |
| `weights_sand.zip`, `weights_iron.zip` | `full_ft`, `scratch` | Target-material fine-tuning and training from scratch |

The baselines are task-specific implementations. The local comparison uses a 52 × 52 window aligned with the initial heading. The full-scene grid is 256 × 256.

```bash
python -m stockpile.evaluate --group main --output main.json
python -m stockpile.evaluate --group ablations --output ablations.json
python -m stockpile.evaluate --variant A3 --seed 43
python -m stockpile.evaluate --material sand --variant full_ft --k 5 --seed 42
python -m stockpile.evaluate --material iron --variant scratch --k 56 --seed 44
python -m stockpile.evaluate --group all --output results.json
```

The seeds are 42, 43 and 44. For sand and iron, K is the length of the ordered training prefix and can be 5, 10, 20, 40 or 56. All K values share the same 14 validation passes per material. Groups `sand` and `iron` also evaluate the frozen seed-42 dirt model with the dirt or target physics profile. These two conditions use `weights_main.zip`. The `all` group requires all archives.

## Training

Choose a fresh directory for each run. A run writes `model.safetensors` and `run.json`. The training commands use the development split. The test split is reserved for evaluation.

```bash
python -m stockpile.train --variant full --seed 42 --output runs/full42
python -m stockpile.evaluate --variant full --seed 42 --trained runs/full42
python -m stockpile.train --variant A6 --seed 43 --output runs/a6_43
python -m stockpile.train --variant full_ft --material sand --k 5 --seed 42 --output runs/sand5
```

Fine-tuning initializes from the released seed-42 full-scene model. For a short installation check, add `--smoke-test` to a training command. It uses one small training batch and one validation batch.

## Measurements

Positive change denotes excavation. The normalized target is the initial height minus the final height, divided by 255 when starting from PNG values. The observed change region uses an absolute normalized change above 0.02. Dice and IoU are averaged over passes. Foreground MAE and RMSE pool the observed changed cells and report metres.

Full-scene models with a mask decoder use a probability cutoff of 0.5, except for the matched FP32 panel. The FP32 and local comparisons derive masks from absolute predicted changes above 0.02. The field baseline uses its validation-selected threshold. The sweep analysis splits the observed change region at a geometric sweep score of 0.5.

The source tree contains the model and loss in `stockpile/model`, task-specific baselines in `stockpile/baselines` and interventions in `stockpile/ablations`. The training and evaluation entry points share the experiment configuration in `stockpile/config.json`.
