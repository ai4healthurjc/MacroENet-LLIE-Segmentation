import torch
import torch.optim
import os
import argparse
import json
import optuna
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import util.consts as consts
from pathlib import Path
import util.model 
from util.train_utils import freeze_layers, compute_loss, objective, load_pretrained
import util.dataloader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(config):

    DCE_net = util.model.enhance_net_nopool().to(device)
    pretrain_path = args.pretrain_dir if args.load_pretrain else None
    if pretrain_path is not None:
        load_pretrained(DCE_net, pretrain_path, device)
    else:
        DCE_net.apply(util.model.weights_init)

    freeze_layers(DCE_net)

    dataset = util.dataloader.lowlight_loader(Path(args.lowlight_images_path))
    train_dataset, val_dataset = train_test_split(dataset, test_size=0.2, random_state=0)
    train_loader = DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler())
    study.optimize(lambda trial: objective(trial, train_loader, val_loader, config, args.weight_decay, pretrain_path), n_trials=args.num_trials, catch=(RuntimeError, ValueError))

    # Save the selected loss weights and learning rate
    with open(args.snapshots_folder / 'best_params.json', 'w') as f:
        json.dump({'best_trial': study.best_trial.number, 'best_value': study.best_value, **study.best_params}, f, indent=4)
    study.trials_dataframe().to_csv(args.snapshots_folder / 'optuna_trials.csv', index=False)
    print(f"Best parameters: {study.best_params}")

    optimizer = torch.optim.AdamW(DCE_net.parameters(), lr=study.best_params['lr'], weight_decay=args.weight_decay)

    best_val_loss = float('inf')
    early_stopping_counter = 0
    early_stopping_threshold = args.early_stopping_threshold
    DCE_net.train()

    for epoch in range(args.num_epochs):
        print('Epoch:', epoch)
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)
            enhanced_image_1, enhanced_image, A = DCE_net(img_lowlight.to(device))

            loss = compute_loss(enhanced_image, img_lowlight, A, study.best_params['factor_tv'], study.best_params['factor_spa'],
                                study.best_params['factor_col'], study.best_params['factor_exp'], study.best_params['factor_lod'],
                                study.best_params['factor_musiq'], study.best_params['factor_ilniqe'])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if iteration % args.display_iter == 0:
                print(f"Epoch {epoch}, Iteration {iteration}, Loss: {loss.item()}")

        val_loss = validate(DCE_net, val_loader, study)
        print(f"Validation loss after epoch {epoch}: {val_loss}")

        torch.save(DCE_net.state_dict(), args.snapshots_folder / f"Epoch_{epoch}_MacroENet-opt.pth")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print("Mejora en la pérdida de validación.")
            torch.save(DCE_net.state_dict(), args.snapshots_folder / f"Best_Model_Epoch_{epoch}_MacroENet-opt.pth")

            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_threshold:
                print("Early stopping triggered.")
                break

def validate(model, val_loader, study):
    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for img_lowlight in val_loader:
            img_lowlight = img_lowlight.to(device)
            enhanced_image_1, enhanced_image, A = model(img_lowlight.to(device))
            
            loss = compute_loss(enhanced_image, img_lowlight, A, study.best_params['factor_tv'], study.best_params['factor_spa'],
                                study.best_params['factor_col'], study.best_params['factor_exp'], study.best_params['factor_lod'],
                                study.best_params['factor_musiq'], study.best_params['factor_ilniqe'])
 
            total_val_loss += loss.item()

    return total_val_loss / len(val_loader)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--lowlight_images_path', type=str, default=Path(consts.PATH_PROJECT_DATA_TRAIN_ZERODCE))
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--num_epochs', type=int, default=250)
    parser.add_argument('--train_batch_size', type=int, default=8)
    parser.add_argument('--val_batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--display_iter', type=int, default=100)
    parser.add_argument('--early_stopping_threshold', type=int, default=80)
    parser.add_argument('--num_trials', type=int, default=50)
    parser.add_argument('--snapshots_folder', type=str, default=Path(consts.PATH_PROJECT_MODELS_ZERODCE))
    parser.add_argument('--load_pretrain', type=lambda v: str(v).lower() in ('true', '1', 'yes'), default=True)
    parser.add_argument('--pretrain_dir', type=str, default=Path(consts.PATH_PROJECT_MODELS_PRETRAIN))
    
    args = parser.parse_args()
    args.snapshots_folder = Path(args.snapshots_folder)
    args.snapshots_folder.mkdir(parents=True, exist_ok=True)

    train(args)