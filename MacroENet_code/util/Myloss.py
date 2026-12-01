import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.vgg import vgg16
import pyiqa
from torch.utils.checkpoint import checkpoint


class L_color(nn.Module):

    def __init__(self):
        super(L_color, self).__init__()

    def forward(self, x ):

        b,c,h,w = x.shape

        mean_rgb = torch.mean(x,[2,3],keepdim=True)
        mr,mg, mb = torch.split(mean_rgb, 1, dim=1)
        Drg = torch.pow(mr-mg,2)
        Drb = torch.pow(mr-mb,2)
        Dgb = torch.pow(mb-mg,2)
        k = torch.pow(torch.pow(Drg,2) + torch.pow(Drb,2) + torch.pow(Dgb,2),0.5)


        return k

			
class L_spa(nn.Module):

    def __init__(self):
        super(L_spa, self).__init__()
        kernel_left = torch.FloatTensor( [[0,0,0],[-1,1,0],[0,0,0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_right = torch.FloatTensor( [[0,0,0],[0,1,-1],[0,0,0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_up = torch.FloatTensor( [[0,-1,0],[0,1, 0 ],[0,0,0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_down = torch.FloatTensor( [[0,0,0],[0,1, 0],[0,-1,0]]).cuda().unsqueeze(0).unsqueeze(0)
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        self.pool = nn.AvgPool2d(4)
    def forward(self, org , enhance ):
        b,c,h,w = org.shape

        org_mean = torch.mean(org,1,keepdim=True)
        enhance_mean = torch.mean(enhance,1,keepdim=True)

        org_pool =  self.pool(org_mean)			
        enhance_pool = self.pool(enhance_mean)	

        weight_diff =torch.max(torch.FloatTensor([1]).cuda() + 10000*torch.min(org_pool - torch.FloatTensor([0.3]).cuda(),torch.FloatTensor([0]).cuda()),torch.FloatTensor([0.5]).cuda())
        E_1 = torch.mul(torch.sign(enhance_pool - torch.FloatTensor([0.5]).cuda()) ,enhance_pool-org_pool)


        D_org_letf = F.conv2d(org_pool , self.weight_left, padding=1)
        D_org_right = F.conv2d(org_pool , self.weight_right, padding=1)
        D_org_up = F.conv2d(org_pool , self.weight_up, padding=1)
        D_org_down = F.conv2d(org_pool , self.weight_down, padding=1)

        D_enhance_letf = F.conv2d(enhance_pool , self.weight_left, padding=1)
        D_enhance_right = F.conv2d(enhance_pool , self.weight_right, padding=1)
        D_enhance_up = F.conv2d(enhance_pool , self.weight_up, padding=1)
        D_enhance_down = F.conv2d(enhance_pool , self.weight_down, padding=1)

        D_left = torch.pow(D_org_letf - D_enhance_letf,2)
        D_right = torch.pow(D_org_right - D_enhance_right,2)
        D_up = torch.pow(D_org_up - D_enhance_up,2)
        D_down = torch.pow(D_org_down - D_enhance_down,2)
        E = (D_left + D_right + D_up +D_down)
        # E = 25*(D_left + D_right + D_up +D_down)

        return E
    
class L_exp(nn.Module):

    def __init__(self,patch_size,mean_val):
        super(L_exp, self).__init__()
        # print(1)
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = mean_val
    def forward(self, x ):

        b,c,h,w = x.shape
        x = torch.mean(x,1,keepdim=True)
        mean = self.pool(x)

        d = torch.mean(torch.pow(mean- torch.FloatTensor([self.mean_val] ).cuda(),2))
        return d
        
class L_TV(nn.Module):
    def __init__(self,TVLoss_weight=1):
        super(L_TV,self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h =  (x.size()[2]-1) * x.size()[3]
        count_w = x.size()[2] * (x.size()[3] - 1)
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
        return self.TVLoss_weight*2*(h_tv/count_h+w_tv/count_w)/batch_size

class perception_loss(nn.Module):
    def __init__(self):
        super(perception_loss, self).__init__()
        features = vgg16(pretrained=True).features
        self.to_relu_1_2 = nn.Sequential() 
        self.to_relu_2_2 = nn.Sequential() 
        self.to_relu_3_3 = nn.Sequential()
        self.to_relu_4_3 = nn.Sequential()

        for x in range(4):
            self.to_relu_1_2.add_module(str(x), features[x])
        for x in range(4, 9):
            self.to_relu_2_2.add_module(str(x), features[x])
        for x in range(9, 16):
            self.to_relu_3_3.add_module(str(x), features[x])
        for x in range(16, 23):
            self.to_relu_4_3.add_module(str(x), features[x])
        
        # don't need the gradients, just want the features
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        h = self.to_relu_1_2(x)
        h_relu_1_2 = h
        h = self.to_relu_2_2(h)
        h_relu_2_2 = h
        h = self.to_relu_3_3(h)
        h_relu_3_3 = h
        h = self.to_relu_4_3(h)
        h_relu_4_3 = h
        # out = (h_relu_1_2, h_relu_2_2, h_relu_3_3, h_relu_4_3)
        return h_relu_4_3

class LOD_Metric(nn.Module):
    """Luminance ordinal distortion used for evaluation (Eq. 3 in the paper).

    For every non-overlapping window (window_size x window_size pixels x 3 RGB channels),
    it compares the permutations that sort the original and the enhanced intensities.
    It is zero only when the intensity ordering is preserved. Not differentiable.
    """
    def __init__(self):
        super(LOD_Metric, self).__init__()

    @staticmethod
    def _windows(image, window_size):
        b, c, h, w = image.shape
        h, w = (h // window_size) * window_size, (w // window_size) * window_size
        x = image[:, :, :h, :w]
        x = x.reshape(b, c, h // window_size, window_size, w // window_size, window_size)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, -1, c * window_size * window_size)

    def forward(self, original_image, corrected_image, window_size=3):
        v = self._windows(original_image, window_size)
        v_hat = self._windows(corrected_image, window_size)
        perm = torch.argsort(v, dim=-1).float()
        perm_hat = torch.argsort(v_hat, dim=-1).float()
        return torch.norm(perm_hat - perm, dim=-1).mean()


class LOD_Loss(nn.Module):
    """Differentiable surrogate of LOD used as a training loss.

    For every pair of intensities within each window, it penalizes pairs whose order in the
    enhanced image is inverted with respect to the original image, using a sigmoid relaxation
    of the order indicator. Pairs with equal original intensities are ignored.
    """
    def __init__(self, temperature=100.0):
        super(LOD_Loss, self).__init__()
        self.temperature = temperature

    def forward(self, original_image, corrected_image, window_size=3):
        v = LOD_Metric._windows(original_image, window_size)
        v_hat = LOD_Metric._windows(corrected_image, window_size)
        sign = torch.sign(v.unsqueeze(-1) - v.unsqueeze(-2))
        diff_hat = v_hat.unsqueeze(-1) - v_hat.unsqueeze(-2)
        inversion = torch.sigmoid(-self.temperature * sign * diff_hat)
        mask = (sign != 0).float()
        return (inversion * mask).sum() / mask.sum().clamp(min=1.0)


class Musiq_Loss(nn.Module):
    def __init__(self):
        super(Musiq_Loss, self).__init__()
        # as_loss=True keeps the computational graph so that gradients reach DCE-Net
        self.metric = pyiqa.create_metric('musiq', as_loss=True)

    def forward(self, image):
        # One MUSIQ score per image in the batch (range ~0-100, higher is better)
        return self.metric(image)
    
class ilniqe_Loss(nn.Module):
    def __init__(self):
        super(ilniqe_Loss, self).__init__()
        # as_loss=True keeps the computational graph so that gradients reach DCE-Net
        self.metric = pyiqa.create_metric('ilniqe', as_loss=True)
        self.n_failed = 0

    def forward(self, image):
        # IL-NIQE is computed image by image with gradient checkpointing to bound GPU memory;
        # gradients are identical to computing it on the whole batch at once.
        scores = []
        for i in range(image.shape[0]):
            try:
                sc = checkpoint(self.metric, image[i:i + 1], use_reentrant=False)
            except torch.linalg.LinAlgError:
                # Degenerate (e.g., saturated) images make IL-NIQE ill-conditioned: skip them
                self.n_failed += 1
                print(f"IL-NIQE failed on a degenerate image (total skipped: {self.n_failed})")
                continue
            if torch.isfinite(sc).all():
                scores.append(sc.reshape(1))
        if not scores:
            return torch.zeros(1, device=image.device)
        return torch.cat(scores)
