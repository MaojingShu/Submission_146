# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import torch
from pytorch_lightning import Callback
from gluonts.dataset.loader import Batch
from gluonts.transform import AdhocTransform
from gluonts.torch.batchify import batchify


class EvaluateCallback(Callback):
    def __init__(
        self,
        context_length,
        prediction_length,
        sampler,
        model,
        transformation,
        val_dataset,
        batch_size,
        eval_every=50,
    ):
        super().__init__()
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.sampler = sampler
        self.model = model
        self.transformation = transformation
        self.val_data = val_dataset
        self.original_state_dict = {}
        self.eval_every = eval_every

        self.transformation += Batch(batch_size=batch_size) + AdhocTransform(batchify)
        self.val_loader = self.transformation.apply(
            val_dataset, is_train=False
        )


    def on_train_epoch_end(self, trainer, pl_module):
        if (pl_module.current_epoch + 1) % self.eval_every == 0:
            device = next(pl_module.backbone.parameters()).device
            self.original_state_dict = deepcopy(
                pl_module.backbone.state_dict()
            )
            pl_module.eval()
            assert pl_module.training is False
            for label, state_dict in zip(
                [""] + [str(rate) for rate in pl_module.ema_rate],
                [pl_module.backbone.state_dict()] + pl_module.ema_state_dicts,
            ):
                pl_module.backbone.load_state_dict(state_dict, strict=True)
                pl_module.to(device)

                loss_list = []
                with torch.no_grad():
                    for batch in self.val_loader:
                        loss = pl_module(batch).mean(dim=(1, 2))
                        loss_list.append(loss.detach().cpu())
                val_loss = torch.cat(loss_list).mean()

                if val_loss < pl_module.best_crps:
                    pl_module.best_crps = val_loss
                    ckpt_path = (
                        Path(trainer.logger.log_dir) / "best_checkpoint.ckpt"
                    )
                    torch.save(
                        pl_module.state_dict(),
                        ckpt_path,
                    )
                ckpt_path = (
                    Path(trainer.logger.log_dir)
                    / f"checkpoint_epoch_{pl_module.current_epoch+1}.ckpt"
                )
                torch.save(
                    pl_module.state_dict(),
                    ckpt_path,
                )
                pl_module.log_dict(
                    {
                        f"val_loss{label}": val_loss
                    }
                )
            pl_module.backbone.load_state_dict(
                self.original_state_dict, strict=True
            )
            pl_module.train()