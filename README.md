# MacroE-Net: Domain-Adapted Zero-Reference Illumination Enhancement for Macroscopic Skin Lesion Images

This repository contains the code to reproduce the results of the paper *"MacroE-Net: Domain-Adapted Zero-Reference Illumination Enhancement for Macroscopic Skin Lesion Images"*.

MacroE-Net adapts Zero-DCE to macroscopic skin lesion images through:
1. **Layer-selective transfer learning**: DCE-Net is initialized with the Zero-DCE weights pretrained on SICE, and only its final convolutional layer is trained (13,848 of 79,416 parameters).
2. **A dermatology-oriented no-reference loss**: the Zero-DCE losses (spatial consistency, exposure control, color constancy, and illumination smoothness) are extended with the luminance ordinal distortion (LOD, differentiable surrogate), MUSIQ, and IL-NIQE.
3. **Bayesian optimization** of the seven loss weights and the learning rate with Optuna (TPE, 50 trials of 5 epochs).

Enhancement is evaluated with 13 no-reference image quality assessment (NR-IQA) metrics on Waterloo, PAD-UFES-20, and Derm7pt, and through lesion segmentation with five U-Net-based architectures on Waterloo.

## Repository structure

```
MacroENet_code/
  make_waterloo_splits.py            # five Waterloo train/test partitions
  lowlight_train_optimized_plus.py   # Bayesian search + training of MacroE-Net
  lowlight_test.py                   # enhancement with a trained model
  nriqa_eval.py                      # 13 NR-IQA metrics + Wilcoxon/FDR tests (Table 4)
  lesion_aware_analysis.py           # CIELAB spatial analysis of the correction (Fig. 4)
  inference_time.py                  # inference time per image
  util/                              # DCE-Net, loss functions, training utilities
  snapshots/                         # place Epoch99.pth here (see Installation)
U-Net_segmentation/
  skin_lesion_segmentation.py        # training and evaluation of the U-Net-based models (Table 5)
  generate_mask.py                   # predicted lesion masks
  util/                              # models, data loading, metrics
```

## Installation

```console
git clone https://github.com/ai4healthurjc/MacroENet-LLIE-Segmentation.git
cd MacroENet-LLIE-Segmentation
pip install -r requirements.txt
```
Main versions: PyTorch 2.4.1 (CUDA 12.1), Optuna 4.1.0, pyiqa 0.1.13, TensorFlow/Keras 2.13.1.

MacroE-Net is initialized with the Zero-DCE weights pretrained on SICE. Download `Epoch99.pth` from the [official Zero-DCE repository](https://github.com/Li-Chongyi/Zero-DCE) (`Zero-DCE_code/snapshots/Epoch99.pth`) and place it in `MacroENet_code/snapshots/`.

## Data

All datasets are publicly available:
- [Waterloo skin cancer dataset](https://vip.uwaterloo.ca/skin-cancer-detection/): 206 images with expert lesion masks (training of MacroE-Net, NR-IQA evaluation, and segmentation).
- [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1): 2,298 smartphone images (external validation, NR-IQA only).
- [Derm7pt](https://derm.cs.sfu.ca/): 1,011 macroscopic images (external validation, NR-IQA only).

## 1. Waterloo partitions

Five hold-out partitions (80% training / 20% test, `random_state = 0..4`), identical to those used for segmentation:
```console
python MacroENet_code/make_waterloo_splits.py --waterloo_dir <waterloo_images> --out_dir <splits_dir>
```

## 2. Training MacroE-Net

For each partition `k` (20% of the training images are used for validation):
```console
python MacroENet_code/lowlight_train_optimized_plus.py --lowlight_images_path <splits_dir>/split_k/train \
    --snapshots_folder MacroENet_code/snapshots/split_k --pretrain_dir MacroENet_code/snapshots/Epoch99.pth \
    --num_trials 50 --num_epochs 250 --early_stopping_threshold 80 --train_batch_size 8 --weight_decay 0.0001
```
The Bayesian search selects the loss weights and the learning rate on the validation set. The selected values are saved in `best_params.json`, and all Optuna trials in `optuna_trials.csv`.

## 3. Enhancement

```console
python MacroENet_code/lowlight_test.py --zero_dce_model <trained_model.pth>
```
Images in `MacroENet_code/data/test_data` are enhanced and saved in `MacroENet_code/data/result`. PAD-UFES-20 and Derm7pt are enhanced with each of the five partition-specific models, and image-level scores are averaged across models.

## 4. NR-IQA evaluation (Table 4)

All images are resized to 256x256. The 13 metrics (LOD, BRISQUE, CLIP-IQA, HYPER-IQA, IL-NIQE, LIQE, MANIQA, MUSIQ, NIQE, NRQM, PI, Q-Align, and entropy) are computed with pyiqa 0.1.13, and LOD with the exact permutation-based formulation of Eq. 3 (3x3 windows, 27 RGB values). Every method is compared with MacroE-Net with the Wilcoxon signed-rank test and Benjamini-Hochberg FDR correction.
```console
python MacroENet_code/nriqa_eval.py --dataset waterloo --originals <original_images> \
    --methods MacroE-Net=<dir> Zero-DCE=<dir> IECET=<dir> EMST=<dir> ... \
    --include_dir <splits_dir> --out_dir <results_dir>
```
For Waterloo, `--include_dir` keeps only the images that belong to the test set of at least one partition.

## 5. Spatial analysis of the correction (Fig. 4)

CIELAB analysis of the correction: change in lightness (Delta L*), correction index, lesion versus skin brightening (Waterloo masks), chromatic shift (Delta a*b*), and lesion-skin color contrast (CIE76).
```console
python MacroENet_code/lesion_aware_analysis.py --waterloo_dir <waterloo_images_and_masks> \
    --methods MacroE-Net=<dir> Zero-DCE=<dir> --out_dir <analysis_dir>
```
Run `python MacroENet_code/lesion_aware_analysis.py -h` for all options (external datasets, examples).

## 6. Lesion segmentation (Table 5)

Place the images (original images, or images enhanced by one method) together with their masks in `U-Net_segmentation/data`. The five partitions are generated automatically (80% training / 20% test, with 20% of the training images used for validation; `random_state = 0..4`):
```console
python U-Net_segmentation/skin_lesion_segmentation.py --model=Attention-Dense-U-Net --resize=True --img_size=256 \
    --color_space=ycrcb --n_seeds=5 --epochs_early_stopping=80 --epochs_lr_adaptative=25 --batch_size=16 --num_epochs=600
```
Available models: `U-Net`, `Attention-U-Net`, `Dense-U-Net`, `Attention-Dense-U-Net`, and `U-Net3+`. Models, training histories, and metrics (mean and standard deviation across partitions) are saved in `U-Net_segmentation/reports`.

To generate lesion masks with a trained model:
```console
python U-Net_segmentation/generate_mask.py --model=Attention-Dense-U-Net --color_space=ycrcb --seed=0
```

## 7. Inference time

```console
python MacroENet_code/inference_time.py --model <trained_model.pth> --size 256 256 [--cpu]
```

## License

See `LICENSE`.
