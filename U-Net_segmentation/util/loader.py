import os
import cv2
import numpy as np
from util.models_unet import *
from tensorflow.keras.models import load_model
from keras_unet_collection import models

def load_data_segmentation(img_folder, img_row=256, img_col=256, mask_chan=3, color_spc='rgb'):
    images_orig, images_orig_rgb, masks_contour = [], [], []
    img_names, mask_names, img_paths, mask_paths = [], [], [], []

    for root, dirs, files in os.walk(img_folder):
        for filename in files:
            img_path = os.path.join(root, filename)
            if "_contour" in filename:
                mask_paths.append(img_path)
                mask_names.append(filename)
            else:
                img_paths.append(img_path)
                img_names.append(filename)

    mask_paths, img_paths = sorted(mask_paths), sorted(img_paths)

    for mask_path, img_path in zip(mask_paths, img_paths):
        mask = cv2.resize(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), (img_row, img_col)).astype(np.float32) / 255.0
        img = cv2.resize(cv2.imread(img_path), (img_row, img_col)).astype(np.float32) / 255.0

        masks_contour.append(mask)
        images_orig_rgb.append(img)
        
        if color_spc == 'ycrcb':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)

        images_orig.append(img)

    return np.array(images_orig), np.array(masks_contour), images_orig[0].shape, img_names, mask_names, np.array(images_orig_rgb)

def load_unet_model (model_name, num_channel, input_size):

    if model_name == 'U-Net':
        model = Network()
    
    if model_name == 'Dense-U-Net':
        model = DenseUNet(input_size, channel=num_channel, use_l2_reg=False)

    if model_name == 'Attention-U-Net':
        model = models.att_unet_2d(input_size, filter_num=[64, 128, 256, 512, 1024], n_labels=num_channel, stack_num_down=2, stack_num_up=1, activation='ReLU', atten_activation='ReLU', attention='add', output_activation='Sigmoid', batch_norm=True, pool='max', unpool=False, name='attunet')

    if model_name == 'Attention-Dense-U-Net':
        model = DenseUNet_AttGate(input_size, channel=num_channel)

    if model_name == 'U-Net3+':
        model = models.unet_3plus_2d(input_size, n_labels=num_channel, filter_num_down=[64, 128, 256, 512], 
                             filter_num_skip='auto', filter_num_aggregate='auto', 
                             stack_num_down=2, stack_num_up=1, activation='ReLU', output_activation='Sigmoid',
                             batch_norm=True, pool='max', unpool=False, deep_supervision=False, name='unet3plus')

    return model

def apply_mask(img, mask):
    """Applies a binary mask to an image."""
    background = np.zeros_like(img)
    mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    masked_image = np.where(mask_resized[..., np.newaxis] > 0, img, background)
    return masked_image

def preprocess_image(img, input_size):
    """Preprocesses an image for prediction."""
    img_ycbcr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)  
    img_resized = cv2.resize(img_ycbcr, input_size)
    img_normalized = img_resized / 255.0  
    return img_normalized

def load_segmentation_model(model_path, custom_objects):
    """Loads a segmentation model from a given path."""
    model = load_model(model_path, custom_objects=custom_objects, compile=False)
    return model

def predict_mask(model, img):
    """Predicts a binary mask for a given image using the model."""
    img_expanded = np.expand_dims(img, axis=0) 
    predicted_mask = model.predict(img_expanded)
    return (predicted_mask[0] > 0.5).astype(np.uint8)  


def create_directory(directory):
    """Creates a directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)

def get_output_paths(file_name, mask_dir, overlay_dir):
    """Generates paths for saving mask and overlay."""
    base_name = os.path.splitext(file_name)[0]
    mask_path = os.path.join(mask_dir, f'{base_name}_mask.png')
    overlay_path = os.path.join(overlay_dir, f'{base_name}_segmented.png')
    return mask_path, overlay_path