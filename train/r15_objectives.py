"""R15 objectives. No model architecture changes; use Corrida14 for inference."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import uniform_filter


def wind_band_mask(latitudes, longitudes):
    """Cosine modes with wavelengths from 20 to 60 km on the target grid."""
    dy = 111.2 * abs(np.diff(latitudes).mean())
    dx = 111.2 * np.cos(np.deg2rad(np.mean(latitudes))) * abs(np.diff(longitudes).mean())
    height, width = len(latitudes), len(longitudes)
    frequency = np.hypot(np.arange(height)[:, None] / (2 * height * dy),
                         np.arange(width)[None, :] / (2 * width * dx))
    return (frequency > 1 / 60) & (frequency <= 1 / 20)


def wind_band_operator(latitudes, longitudes, device):
    mask = wind_band_mask(latitudes, longitudes)
    north, east = np.nonzero(mask)
    if not len(north):
        raise ValueError("La grilla no representa longitudes de onda de 20 a 60 km")
    rows, columns = int(north.max()) + 1, int(east.max()) + 1

    def basis(size, count):
        modes = np.arange(count)[:, None]
        pixels = np.arange(size)[None, :] + .5
        values = np.sqrt(2 / size) * np.cos(np.pi / size * modes * pixels)
        values[0] /= np.sqrt(2)
        return torch.tensor(values, dtype=torch.float32, device=device)

    return (basis(mask.shape[0], rows), basis(mask.shape[1], columns),
            torch.tensor(mask[:rows, :columns], dtype=torch.float32, device=device))


def wind_band_rmse(normalized_uv_error, sample_weight, operator):
    north, east, mask = operator
    residual = normalized_uv_error.permute(0, 3, 1, 2)
    modes = north @ residual @ east.T
    energy = (modes.square() * mask * sample_weight).sum((0, 2, 3))
    pixels = residual.shape[0] * residual.shape[2] * residual.shape[3]
    return (energy / pixels).add(1e-8).sqrt().mean()


def distill_target(y, teacher, alpha, band='all', k=9):
    """All tensors NHWC, physical units, finite train rows only.
    low/high select a complementary part of the teacher minus label residual.
    Moving average is not an orthogonal spectral decomposition.
    """
    d=np.asarray(teacher,dtype=np.float32)-y
    if band!='all':
        low=uniform_filter(d,size=(1,k,k,1),mode='nearest')
        d=low if band=='low' else d-low
    return (y+(1-np.asarray(alpha,dtype=np.float32))*d).astype(np.float32)


def masked_loss(encoder, decoder, x, L, C):
    b,_,h,w=x.shape
    x=x.reshape(b,L,C,h,w)
    # Spatial patches hide all features and all times, temporal slots hide all variables.
    spatial=F.interpolate((torch.rand(b,1,5,4,device=x.device)<.25).float(),size=(h,w),mode='nearest').bool()[:,None]
    temporal=(torch.rand(b,L,1,1,1,device=x.device)<.15)
    mask=spatial|temporal
    # Ensure a nonempty reconstruction objective.
    mask[:,:, :,0,0]=True
    inp=x.masked_fill(mask,0).flatten(1,2)
    pred=decoder(encoder(inp)).reshape(b,L,4,h,w)
    target=x[:,:,:4]
    return ((pred-target).square()*mask).sum()/mask.sum().clamp_min(1)/4


def pretrain(model, X, epochs, bs, lr):
    """X contains only fit-period GFS context; discard decoder after SSL."""
    assert X.ndim==4 and len(X)>0
    decoder=nn.Sequential(nn.Conv2d(model.w,model.w,3,padding=1),nn.GELU(),nn.Conv2d(model.w,model.L*4,1)).to(X.device)
    opt=torch.optim.AdamW(list(model.enc.parameters())+list(decoder.parameters()),lr=lr)
    model.enc.train(); decoder.train()
    for ep in range(epochs):
        order=torch.randperm(len(X),device=X.device); total=0.
        for i in range(0,len(X),bs):
            loss=masked_loss(model.enc,decoder,X[order[i:i+bs]],model.L,model.C)
            if not torch.isfinite(loss):raise FloatingPointError('SSL no finita')
            opt.zero_grad();loss.backward();opt.step();total+=loss.item()*len(order[i:i+bs])
        print(f'SSL {ep+1}/{epochs} masked MSE {total/len(X):.5f}',flush=True)
