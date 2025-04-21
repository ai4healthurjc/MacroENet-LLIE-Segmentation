# MacroSkin-LLIE-Segmentation
This repository contains reproducibility results for the paper 'MacroE-Net: Unsupervised deep learning-based illumination network for enhancing segmentation of skin lesions in macroscopic images'. The study proposes MacroE-Net, a modified version of the unsupervised zero-reference deep curve estimation model for low-light image enhancement on macroscopic images to improve segmentation performance. Five U-Net-based architectures were evaluated: U-Net, Attention U-Net, Dense U-Net, Dense Attention U-Net, and U-Net 3+. 

## Installation and setup

To download the source code, you can clone it from the Github repository.
```console
git@github.com:ai4healthurjc/MacroENet-LLIE-Segmentation.git
```

Before installing libraries, ensuring that a Python virtual environment is activated (using conda o virtualenv). To install Python libraries run: 

```console
pip install -r requirements.txt
```
## Download macroscopic images for low-light enhancement and skin lesion segmentation from public dataset

Dataset with macroscopic images are publicly available in the following website:

1. [Link to Waterloo dataset](https://data.mendeley.com/datasets/j5ywpd2p27/2](https://uwaterloo.ca/vision-image-processing-lab/research-demos/skin-cancer-detection )

To replicate the results, download images from dataset. After downloading data, you have to put images in data folder. Specifically:

- `MacroENet_code/data/train_data` (skin lesion macroscopic images from the train subset), `MacroENet_code/data/test_data` (skin lesion macroscopic images from the test subset). (Waterloo dataset used for training MacroE-Net for low-light enhancement.);
- `U-Net_segmentation/data` (skin lesion macroscopic images and their corresponding skin lesion masks) (Waterloo dataset for skin lesions segmentation);

It is important to note that, for low-light image enhancement, we trained MacroE-Net using five different train-test splits. When running the procedure, the user should ensure that the macroscopic images are updated with the appropriate training sets for each split. The correct test set should be used during evaluation, and the user must adjust the training and testing partitions accordingly. For skin lesion segmentation, in the `U-Net_segmentation/data` folder, you should include the entire dataset of images you wish to use for training and testing. The partitioning into train-test sets will be handled automatically based on the number of splits you specify. For example, if you want to train and test with enhanced images, place the enhanced images along with their corresponding masks. If you want to use the original images, place the original images with their masks and remove the enhanced ones. Similar to the MacroE-Net process, five partitions were used, but the number of partitions will be determined by the user's specifications.

## To obtain different results of data-driven models

To train MacroE-Net-based model for low-light enhancement in macroscopic images:
    
```console
python MacroENet_code/lowlight_train_optimized_plus.py --lowlight_images_path=[path to macroscopics image of train subset] --lr=0.0001 --weight_decay=0.0001 --grad_clip_norm=0.1 --num_epochs=250 --train_batch_size=8 --val_batch_size=4 --early_stopping_threshold=80 --num_trials=50 --snapshots_folder=[path to save trained MacroE-Net model] --pretrain_dir=True --pretrain_dir=[path of the pre-trained model]
```
The MacroE-Net models are saved in: `MacroENet_code/snapshots`

By default, the following paths are set:
```console
--lowlight_images_path=MacroENet_code/data/train_data
--snapshots_folder=MacroENet_code/snapshots
--pretrain_dir=MacroENet_code/snapshots/Epoch99.pth
```

To enhance macroscopic images with the trained MacroE-Net model, the images to be enhanced should be placed in the `MacroENet_code/data/test` folder. Then, you can use the following command:

```console
python MacroENet_code/lowlight_test.py --zero_dce_model=[path to trained MacroE-Net model] 
```
The enhanced macroscopic images are saved in: `MacroENet_code/data/result`

To train U-Net-based model for skin lesion segmentation:
    
```console
python U-Net_segmentation/skin_lesion_segmentation.py --model=Attention-Dense-U-Net --resize=True --img_size=128 --color_space=ycrcb --n_seeds=5 --epochs_early_stopping=80 --epochs_lr_adaptative=25 --batch_size=16 --num_epochs=600 
```
The U-Net-based models are saved in `U-Net_segmentation/reports/models`, the metrics (mean and standard deviation) obtained from the different test sets are stored in `U-Net_segmentation/reports/metrics`, and the training history of the models can be found in `U-Net_segmentation/reports/history`.

To generate skin lesions masks with U-Net-based models trained:

```console
python U-Net_segmentation/generate_mask.py --model=Attention-Dense-U-Net --color_space=ycrcb --seed=0 
```
The skin lesions masks are saved in: `reports/segmentation`.

