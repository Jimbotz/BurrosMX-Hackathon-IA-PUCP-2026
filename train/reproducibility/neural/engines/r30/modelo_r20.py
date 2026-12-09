"""A temperature and vapor-pressure output parameterization for RH prediction."""
import numpy as np
import torch


def humidity_extra(base, scale):
    thermodynamics = np.asarray(base[..., :2], dtype=np.float32)
    scales = np.broadcast_to(np.asarray(scale[:2], dtype=np.float32), thermodynamics.shape)
    return np.concatenate((thermodynamics, scales), axis=-1)


def log_saturation_vapor_pressure(temperature_k):
    celsius = (temperature_k - 273.15).clamp(-100., 100.)
    return 17.67 * celsius / (243.5 + celsius)


def decode_humidity(prediction, base, scales):
    """Replace the RH output with a log vapor pressure residual, in physical units."""
    perturbation = prediction.float()
    rh, temp = base.unbind(-1)
    rh_scale, temp_scale = scales.unbind(-1)
    temperature = temp + perturbation[..., 1] * temp_scale
    log_rh = (rh / 100).clamp(.005, 1.5).log()
    log_rh = (log_rh + log_saturation_vapor_pressure(temp) + .20 * perturbation[..., 0]
              - log_saturation_vapor_pressure(temperature))
    # Leave the standard 100% submission clamp to inference while bounding extreme train gradients.
    humidity = 100 * log_rh.clamp(-7., .4054651081).exp()
    residual = (humidity - rh) / rh_scale.clamp_min(1e-6)
    return torch.cat((residual.unsqueeze(-1), perturbation[..., 1:]), dim=-1)
