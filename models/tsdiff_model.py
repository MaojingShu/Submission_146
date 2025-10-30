import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
from uncond_ts_diff.model import TSDiff
import uncond_ts_diff.configs as diffusion_configs
from uncond_ts_diff.utils import (
    extract,
)


def load_model(config, target_dim):
    exp_config = getattr(diffusion_configs, config["diffusion_config"])
    exp_config['backbone_parameters']['input_dim'] = target_dim
    exp_config['backbone_parameters']['output_dim'] = target_dim
    model = TSDiff(
        **exp_config,
        use_features=config["use_features"],
        use_lags=config["use_lags"],
        context_length=config["context_length"],
        prediction_length=config["prediction_length"],
        init_skip=config["init_skip"],
    )
    ckpt = torch.load(config["ckpt"], map_location="cpu")
    if "state_dict" in list(ckpt.keys()):
        model.load_state_dict(ckpt["state_dict"], strict=True)
    else:
        model.load_state_dict(
            torch.load(config["ckpt"], map_location="cpu"),
            strict=True,
        )
    model = model.to(config["device"])
    return model


@torch.no_grad()
def gen_aug_data(x_labeled, y_labeled, x_unlabeled, tsdiff, config, model, use_guidance=True, batch_size=256):
    class CustomDataset(Dataset):
        def __init__(self, data, label, data_u):
            label_u = np.full(data_u.shape[0], -1, dtype=np.int64)
            self.x = np.concatenate([data, data_u], axis=0).astype(np.float32)
            self.y = np.concatenate([label, label_u], axis=0)
            if len(self.x.shape) == 2:
                self.x = np.expand_dims(self.x, axis=2)

        def __len__(self):
            return len(self.x)

        def __getitem__(self, idx):
            return self.x[idx], self.y[idx]

    device = config["device"]
    timesteps, strength, num_synthetic = config["timesteps"], config["strength"], config["num_synthetic"]
    tsdiff.backbone.eval()
    model.eval()
    dataset = CustomDataset(x_labeled, y_labeled, x_unlabeled)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    sT_list = [int(timesteps * strength[i]) for i in range(len(strength))]
    sT_list = [sT_list[i % len(strength)] for i in range(num_synthetic)]
    x_aug_all = []
    for sT in sT_list:
        x_aug = []
        for (batch_x, batch_y) in dataloader:
            batch_x = batch_x.to(device)
            latents = batch_x
            t = torch.full((latents.shape[0],), sT-1, dtype=torch.long).to(device)
            latents = tsdiff.q_sample(latents, t)
            num_samples = latents.shape[0]
            for i in reversed(range(0, sT)):
                t = torch.full((num_samples,), i, dtype=torch.long).to(device)
                latents = p_sample(tsdiff, latents, t, i)
            x_aug.append(latents.detach().clone().cpu())
        x_aug = torch.cat(x_aug, dim=0).numpy().transpose(0, 2, 1).astype(np.float32)
        x_aug_all.append(x_aug)
    aug_data_l = [item[:x_labeled.shape[0]] for item in x_aug_all]
    aug_data_u = [item[x_labeled.shape[0]:] for item in x_aug_all]
    return aug_data_l, aug_data_u


def p_sample(tsdiff, x, t, t_index, features=None):
    noise_pred = tsdiff.backbone(x, t, features)

    betas_t = extract(tsdiff.betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = extract(
        tsdiff.sqrt_one_minus_alphas_cumprod, t, x.shape
    )
    sqrt_recip_alphas_t = extract(tsdiff.sqrt_recip_alphas, t, x.shape)

    model_mean = sqrt_recip_alphas_t * (
            x - betas_t * noise_pred / sqrt_one_minus_alphas_cumprod_t
    )
    posterior_variance_t = extract(tsdiff.posterior_variance, t, x.shape)

    if t_index == 0:
        return model_mean
    else:
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise

