import os
import cv2
import argparse
from util.metrics import dsc, dice_loss, iou
import util.consts as consts
from utils.image_processing import apply_mask, preprocess_image
from utils.model_utils import load_segmentation_model, predict_mask
from utils.file_utils import create_directory, get_output_paths

def parse_arguments(parser):
    parser.add_argument('--model', default='U-Net', type=str)
    parser.add_argument('--color_space', default='ycrcb', type=str)
    parser.add_argument('--seed', default=0, type=int)
    return parser.parse_args()

parser = argparse.ArgumentParser(description='Skin lesion segmentation in macroscopic images')
args = parse_arguments(parser)

model_path = os.path.join(consts.PATH_PROJECT_SEGMENTATION_MODELS, args.model, f'{args.model}-{args.color_space}-model-opt-enhanced-{args.seed}.keras')
image_root_dir = consts.PATH_PROJECT_DATA_SEGMENTATION
output_mask_dir = consts.PATH_PROJECT_DATA_SEGMENTATION_MASK
output_overlay_dir = os.path.join(output_mask_dir, "overlays")

create_directory(output_mask_dir)
create_directory(output_overlay_dir)

custom_objs = {'dice_loss': dice_loss, 'dsc': dsc, 'iou': iou}
model = load_segmentation_model(model_path, custom_objs)

input_size_pred = (128, 128)
final_size = (224, 224)

for root, dirs, files in os.walk(image_root_dir):
    for file in files:
        if file.endswith(('jpg', 'png', 'jpeg')):
            full_path = os.path.join(root, file)
            print(f"Processing {full_path}")

            img = cv2.imread(full_path, cv2.IMREAD_COLOR)
            preprocessed_img = preprocess_image(img, input_size_pred)

            predicted_mask = predict_mask(model, preprocessed_img)

            predicted_mask_resized = cv2.resize(predicted_mask, final_size, interpolation=cv2.INTER_LINEAR)

            mask_path, overlay_path = get_output_paths(file, output_mask_dir, output_overlay_dir)
            cv2.imwrite(mask_path, predicted_mask_resized * 255)

            img_resized = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), final_size)
            result_img = apply_mask(img_resized, predicted_mask_resized)
            cv2.imwrite(overlay_path, cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))

print("All images processed and saved.")
