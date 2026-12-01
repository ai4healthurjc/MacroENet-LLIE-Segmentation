
import torch
import util.Myloss as Myloss
import util.model

L_color = Myloss.L_color()
L_spa = Myloss.L_spa()
L_exp = Myloss.L_exp(16, 0.6)
L_TV = Myloss.L_TV()
L_LOD = Myloss.LOD_Loss()
L_musiq = Myloss.Musiq_Loss()
L_ilnique = Myloss.ilniqe_Loss()

def freeze_layers(model):
    for param in model.parameters():
        param.requires_grad = False 

    start_layer = model.e_conv6 
    trainable_layers = [start_layer]
    trainable = False
    for name, param in model.named_parameters():
        if name.startswith('e_conv7'): 
            trainable = True
        if trainable:
            param.requires_grad = True
            trainable_layers.append(param)
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"Parameter {name} is NOT frozen.")
        else:
            print(f"Parameter {name} is frozen.")
    
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total number of trainable parameters: {num_trainable_params}")

def load_pretrained(model, pretrain_path, device):
    """Loads the Zero-DCE weights pretrained on SICE into DCE-Net."""
    state_dict = torch.load(pretrain_path, map_location=device)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    print(f"Pretrained weights loaded from: {pretrain_path}")


def compute_loss(enhanced_image, img_lowlight, A, factor_tv, factor_spa, factor_col, factor_exp, factor_lod, factor_musiq, factor_ilniqe):
    Loss_TV = factor_tv * L_TV(A)
    loss_spa = factor_spa * torch.mean(L_spa(enhanced_image, img_lowlight))
    loss_col = factor_col * torch.mean(L_color(enhanced_image))
    loss_exp = factor_exp * torch.mean(L_exp(enhanced_image))
    lod_loss = factor_lod * L_LOD(original_image=img_lowlight, corrected_image=enhanced_image, window_size=3)
    musiq_loss = factor_musiq * -torch.mean(L_musiq(enhanced_image))
    ilnique_loss = factor_ilniqe * torch.mean(L_ilnique(enhanced_image))

    total_loss = Loss_TV + loss_spa + loss_col + loss_exp + lod_loss + musiq_loss + ilnique_loss

    return total_loss

def objective(trial, train_loader, val_loader, config, weight_decay, pretrain_path=None):
    factor_tv = trial.suggest_int('factor_tv', 1, 300)
    factor_spa = trial.suggest_float('factor_spa', 0.1, 10)
    factor_col = trial.suggest_float('factor_col', 0.1, 10)
    factor_exp = trial.suggest_float('factor_exp', 0.1, 10)
    factor_lod = trial.suggest_float('factor_lod', 0.1, 10.0)
    factor_musiq = trial.suggest_float('factor_musiq', 0.1, 10.0)
    factor_ilniqe = trial.suggest_float('factor_ilniqe', 0.1, 10.0)
    lr = trial.suggest_float('lr', 1e-6, 1e-1, log=True)
    
    print(f"\nTrial parameters:")
    print(f"factor_tv: {factor_tv}, factor_spa: {factor_spa}, factor_col: {factor_col}, factor_exp: {factor_exp}")
    print(f"factor_lod: {factor_lod}, factor_musiq: {factor_musiq}, factor_ilniqe: {factor_ilniqe}, lr: {lr}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DCE_net = util.model.enhance_net_nopool().to(device)
    if pretrain_path is not None:
        load_pretrained(DCE_net, pretrain_path, device)
    else:
        DCE_net.apply(util.model.weights_init)

    freeze_layers(DCE_net)

    optimizer = torch.optim.AdamW(DCE_net.parameters(), lr=lr, weight_decay=weight_decay)
    
    for epoch in range(5):
        print(f"\nEpoch {epoch + 1}")
        epoch_loss = 0  
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)
            enhanced_image_1, enhanced_image, A = DCE_net(img_lowlight)

            loss = compute_loss(enhanced_image, img_lowlight, A, factor_tv, factor_spa, factor_col, factor_exp, factor_lod, factor_musiq, factor_ilniqe)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch + 1} finished. Epoch Loss: {epoch_loss / len(train_loader)}")

    # The trial is scored with the total MacroE-Net loss on the validation set
    DCE_net.eval()
    val_loss = 0.0
    with torch.no_grad():
        for img_lowlight in val_loader:
            img_lowlight = img_lowlight.to(device)
            enhanced_image_1, enhanced_image, A = DCE_net(img_lowlight)
            # Weight-independent criterion: unit weights, MUSIQ and IL-NIQE rescaled to [0, 1]
            loss = compute_loss(enhanced_image, img_lowlight, A, 1.0, 1.0, 1.0, 1.0, 1.0, 0.01, 0.01)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)
    print(f"\nValidation loss for the trial: {avg_val_loss}")

    return avg_val_loss