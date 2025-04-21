import torch
import torch.nn as nn
import torchvision
import torch.backends.cudnn as cudnn
import torch.optim
import os
import sys
import argparse
import time
import util.dataloader
import util.model as model_utils
import numpy as np
from torchvision import transforms
from PIL import Image
import glob
import time
from pathlib import Path
import util.consts as consts



def lowlight(image_path, model):
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    # Load image and convert to RGB
    data_lowlight = Image.open(image_path).convert('RGB')
    data_lowlight = (np.asarray(data_lowlight) / 255.0)
    data_lowlight = torch.from_numpy(data_lowlight).float()
    data_lowlight = data_lowlight.permute(2, 0, 1)
    data_lowlight = data_lowlight.cuda().unsqueeze(0)

    # Initialize the model
    DCE_net = model_utils.enhance_net_nopool().cuda()

    # Load the saved model
    state_dict = torch.load(model)
    new_state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    DCE_net.load_state_dict(new_state_dict)

    print("Model loaded:")
    print(DCE_net)

    start = time.time()
    _, enhanced_image, _ = DCE_net(data_lowlight)
    end_time = time.time() - start
    print(f"Processing time: {end_time:.4f} seconds")

    result_path = image_path.replace('test_data', 'result')
    result_path = result_path.replace('.jpg', '_enhanced.jpg')
    result_path = result_path.replace('.JPG', '_enhanced.jpg')

    print(f"Saving result to: {result_path}")
    result_dir = os.path.dirname(result_path)
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # Save the enhanced image
    torchvision.utils.save_image(enhanced_image, result_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    default_model_path = consts.PATH_PROJECT_MODELS_ZERODCE / 'Best_Model_Epoch_0_MacroENet-opt.pth'
    parser.add_argument('--zero_dce_model', type=str, default=str(default_model_path), help="Path to the pre-trained Zero-DCE model")
    args = parser.parse_args()

    with torch.no_grad():
        filePath = Path(consts.PATH_PROJECT_DATA_TEST_ZERODCE)
        print(f"Test image directory: {filePath}")
        file_list = os.listdir(filePath)

        valid_extensions = ('.jpg', '.jpeg', '.png')

        for file_name in file_list:
            if file_name.lower().endswith(valid_extensions):
                test_list = glob.glob(str(filePath / file_name))
                for image in test_list:
                    print(f"Processing image: {image}")
                    lowlight(image, model=args.zero_dce_model)
            else:
                print(f"Invalid file (not an image): {file_name}, skipping.")