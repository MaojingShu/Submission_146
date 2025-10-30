# -*- coding: utf-8 -*-
import sys
import numpy as np
from typing import Optional
import torch
from torch.utils.data import DataLoader, TensorDataset

from uncond_ts_diff.utils import extract


def ddim_inversion(
        x0,
        model,
        timesteps,
        num_inference_steps=20,
        batch_size=64,
):
    step_ratio = timesteps // num_inference_steps
    timestep_list = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
    timestep_list = torch.from_numpy(timestep_list).to(x0.device)
    dataset = TensorDataset(x0)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    x_inv_all = []
    for (batch,) in dataloader:
        latents = batch.transpose(1, 2)
        num_samples = latents.shape[0]
        for i, t_index in enumerate(timestep_list.flip(0)[1:-1]):
            with torch.no_grad():
                t = torch.full((num_samples,), t_index, device=x0.device, dtype=torch.long)
                t_prev = torch.full((num_samples,), t_index + step_ratio, device=x0.device, dtype=torch.long)
                # compute the previous noisy sample x_tau_t -> x_tau_t+1
                latents = p_sample_genddim(model, latents, t, t_index, t_prev)

        x_inv_all.append(latents.detach().clone())

    x_inv = torch.cat(x_inv_all, dim=0)
    return x_inv


def p_sample_genddim(
    model,
    x: torch.Tensor,
    t: torch.Tensor,
    t_index: int,
    t_prev: Optional[torch.Tensor],
    features=None,
) -> torch.Tensor:

    alphas_cumprod_t = extract(model.alphas_cumprod, t, x.shape)
    alphas_cumprod_prev_t = (
        extract(model.alphas_cumprod, t_prev, x.shape)
        if t_index > 0
        else torch.ones_like(alphas_cumprod_t)
    )
    sqrt_one_minus_alphas_cumprod_t = extract(
        model.sqrt_one_minus_alphas_cumprod, t, x.shape
    )
    sqrt_alphas_cumprod_t = extract(model.sqrt_alphas_cumprod, t, x.shape)

    noise_pred = model.backbone(x, t, features)
    x0_pred = (x - sqrt_one_minus_alphas_cumprod_t * noise_pred) / sqrt_alphas_cumprod_t

    c1 = alphas_cumprod_prev_t.sqrt()
    c2 = (1 - alphas_cumprod_prev_t).sqrt()
    return c1 * x0_pred + c2 * noise_pred