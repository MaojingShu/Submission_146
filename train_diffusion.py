# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import argparse

import os
import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar

from gluonts.dataset.loader import TrainDataLoader
from gluonts.dataset.common import ListDataset
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify

import uncond_ts_diff.configs as diffusion_configs
from uncond_ts_diff.model.callback import EvaluateCallback
from uncond_ts_diff.model import TSDiff
from uncond_ts_diff.utils import (
    create_transforms,
    create_splitter,
    add_config_to_argparser,
)

from dataloader.dataset_loader import load_ucr_data, normalize_ucr_data


def create_model(config):
    model = TSDiff(
        **getattr(diffusion_configs, config["diffusion_config"]),
        use_features=config["use_features"],
        use_lags=config["use_lags"],
        context_length=config["context_length"],
        prediction_length=config["prediction_length"],
        lr=config["lr"],
        init_skip=config["init_skip"],
    )
    model.to(config["device"])
    return model


def main(config, log_dir):
    # Load parameters
    dataset_name = config["dataset"]

    # Setup dataset and data loading
    x_train, y_train, x_val, y_val, x_test, y_test, num_classes = load_ucr_data(config["data_dir"], dataset_name, 0)
    x_train, x_val, x_test = normalize_ucr_data(x_train, x_val, x_test)
    config["context_length"] = x_train.shape[1] // 2
    config["prediction_length"] = x_train.shape[1] - config["context_length"]
    dummy_freq = 'H'
    dummy_start = '2018-01-01'
    x_train = [{'target': x, 'start': dummy_start} for x in x_train]
    training_data = ListDataset(data_iter=x_train, freq=dummy_freq)
    x_val = [{'target': x, 'start': dummy_start} for x in x_val]
    val_data = ListDataset(data_iter=x_val, freq=dummy_freq)

    # Create model
    model = create_model(config)

    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=model.time_features,
        prediction_length=config["prediction_length"],
    )

    training_splitter = create_splitter(
        past_length=config["context_length"] + max(model.lags_seq),
        future_length=config["prediction_length"],
        mode="train",
    )

    callbacks = [
        EvaluateCallback(
            context_length=config["context_length"],
            prediction_length=config["prediction_length"],
            sampler=config["sampler"],
            model=model,
            transformation=transformation,
            val_dataset=val_data,
            batch_size=config["batch_size"],
            eval_every=config["eval_every"],
        )
    ]
    transformed_data = transformation.apply(training_data, is_train=True)

    log_monitor = "train_loss"
    filename = dataset_name + "-{epoch:03d}-{train_loss:.3f}"

    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=config["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=config["num_batches_per_epoch"],
        shuffle_buffer_length=1000
    )

    checkpoint_callback = ModelCheckpoint(
        save_top_k=3,
        monitor=f"{log_monitor}",
        mode="min",
        filename=filename,
        save_last=True,
        save_weights_only=True,
    )

    callbacks.append(checkpoint_callback)
    # callbacks.append(RichProgressBar())

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(config["device"])],
        max_epochs=config["max_epochs"],
        enable_progress_bar=True,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        default_root_dir=log_dir,
        gradient_clip_val=config.get("gradient_clip_val", None),
    )
    logger.info(f"Logging to {trainer.logger.log_dir}")
    trainer.fit(model, train_dataloaders=data_loader)
    logger.info("Training completed.")


if __name__ == "__main__":
    # Setup Logger
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)

    # Setup argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./datasets', help='Dataset directory')
    parser.add_argument("--dataset", type=str, default="MixedShapesSmallTrain", help="Dataset name")
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="Path to yaml config"
    )
    parser.add_argument(
        "--out_dir", type=str, default="./lightning_logs", help="Path to results dir"
    )
    parser.add_argument('--device', type=int, default=0, help='Specify the GPU device to use')
    args, _ = parser.parse_known_args()

    with open(args.config, "r") as fp:
        config = yaml.safe_load(fp)

    # Update config from command line
    parser = add_config_to_argparser(config=config, parser=parser)
    args = parser.parse_args()
    config_updates = vars(args)
    for k in config.keys() & config_updates.keys():
        orig_val = config[k]
        updated_val = config_updates[k]
        if updated_val != orig_val:
            logger.info(f"Updated key '{k}': {orig_val} -> {updated_val}")
    config.update(config_updates)

    args.out_dir = os.path.join(args.out_dir, args.dataset)
    main(config=config, log_dir=args.out_dir)
