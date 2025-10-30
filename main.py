# -*- coding: utf-8 -*-
import os
import time
import argparse
import math
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from dataloader.dataset_loader import load_ucr_data, normalize_ucr_data, TSINCDataset, TSINCDatasetAug, stft_transform
from models.model import Backbone1d, ClassificationHead, TSINC
from models.tsdiff_model import load_model, gen_aug_data
from criterions.cross_entropy import CELoss
from criterions.consistency import consistency_loss
from utils.pytorchtools import EarlyStopping, Bn_Controller
from utils.utils import set_seed, get_cosine_schedule_with_warmup
from uncond_ts_diff.utils import add_config_to_argparser
import uncond_ts_diff.configs as diffusion_configs


import warnings
warnings.filterwarnings("ignore")


def evaluate(data_loader, model, device, config):
    model.eval()

    prediction_eval_list = []
    target_eval_list = []

    sf_n, sf_c_num = config["sf_n"], config["sf_c_num"]
    with torch.no_grad():
        for _, (input_t, _, target) in enumerate(data_loader):
            input_t = input_t.to(device)
            target = target.to(device)
            input_sf = stft_transform(input_t, sf_n, sf_c_num)

            logit_t, logit_sf, logit_tf = model(input_t, input_sf)
            prob_t = torch.softmax(logit_t, dim=-1)
            prob_sf = torch.softmax(logit_sf, dim=-1)
            prob1 = (prob_t + prob_sf) / 2
            prob2 = torch.softmax(logit_tf, dim=-1)
            prob1_max, prob1_idx = torch.max(prob1, dim=-1)
            prob2_max, prob2_idx = torch.max(prob2, dim=-1)
            prediction = torch.where((prob1_max >= prob2_max), prob1_idx, prob2_idx)
            prediction_eval_list.extend(prediction.detach().cpu().numpy())
            target_eval_list.extend(target.detach().cpu().numpy())
        eval_acc = accuracy_score(target_eval_list, prediction_eval_list)

    return eval_acc


def gen_pseudo_label(logit_u, ema_p, time_p, p_model, label_hist):
    probs_u = torch.softmax(logit_u.detach(), dim=-1)
    max_probs, max_idx = torch.max(probs_u, dim=-1, keepdim=True)
    time_p = time_p * ema_p + (1 - ema_p) * max_probs.mean()
    p_model = p_model * ema_p + (1 - ema_p) * probs_u.mean(dim=0)
    hist = torch.bincount(max_idx.reshape(-1), minlength=p_model.shape[0]).to(p_model.dtype)
    label_hist = label_hist * ema_p + (1 - ema_p) * (hist / hist.sum())
    max_probs, max_idx = torch.max(probs_u, dim=-1)
    mod = p_model / torch.max(p_model, dim=-1)[0]
    mask = max_probs.ge(time_p * mod[max_idx]).to(max_probs.dtype)
    pseudo_label = torch.argmax(logit_u.detach(), dim=-1)

    return pseudo_label, mask, p_model, label_hist, time_p


def main():
    parser = argparse.ArgumentParser('PyTorch TSINC Training')

    parser.add_argument('--data_dir', type=str, default='./datasets', help='the directory containing datasets')
    parser.add_argument('--dataset', type=str, default='MixedShapesSmallTrain', help='the dataset to use')
    parser.add_argument('--log', default='exp', type=str, help='the directory name for storing experiment results')
    parser.add_argument('--label_ratio', type=float, default=0.1, help='the ratio of labeled data in the training set')

    parser.add_argument('--epochs', default=5000, type=int, help='the maximum number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lambda_u', type=int, default=3, help='the ratio of unlabeled data to labeled data in each mini-batch')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--num_warmup_iter', type=int, default=300, help='cosine linear warmup iterations')

    parser.add_argument('--optim', type=str, default='SGD')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-4)

    parser.add_argument('--trans_ratio', default=0.2, type=float, help='the ratio of augmented samples in each iteration')
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to yaml config")

    parser.add_argument('--ema_p', type=float, default=0.99, help='the EMA decay factor')
    parser.add_argument('--weight_unsup', type=float, default=0.1, help='the weight of unsupervised loss')
    parser.add_argument('--bn_controller', action='store_true', default=False, help='whether to use a BN controller')

    opt, _ = parser.parse_known_args()

    with open(opt.config, "r") as fp:
        config = yaml.safe_load(fp)

    parser = add_config_to_argparser(config=config, parser=parser)
    opt = parser.parse_args()
    opt.ckpt = os.path.join(opt.ckpt, opt.dataset + '.ckpt')
    assert os.path.exists(opt.ckpt)
    config_updates = vars(opt)
    for k in config.keys() & config_updates.keys():
        orig_val = config[k]
        updated_val = config_updates[k]
        if updated_val != orig_val:
            print(f"Updated key '{k}': {orig_val} -> {updated_val}")
    config.update(config_updates)

    device = torch.device('cuda:{}'.format(opt.device))

    print('Training on the dataset "{}" with {}% of samples labeled...'.format(opt.dataset, int(opt.label_ratio*100)))

    for run in range(1, 6):
        print('Run {}'.format(run))
        start = time.time()
        set_seed(run)

        torch.use_deterministic_algorithms(True, warn_only=True)

        x_train, y_train, x_val, y_val, x_test, y_test, num_classes = load_ucr_data(opt.data_dir, opt.dataset, run)
        x_train, x_val, x_test = normalize_ucr_data(x_train, x_val, x_test)

        x_unlabeled, x_labeled, y_unlabeled, y_labeled = train_test_split(x_train, y_train, test_size=opt.label_ratio, random_state=run)

        config["context_length"] = x_train.shape[1] // 2  # dummy value
        config["prediction_length"] = x_train.shape[1] - config["context_length"]  # dummy value
        config["timesteps"] = getattr(
            diffusion_configs,
            config.get("diffusion_config", "diffusion_small_config"),
        )["timesteps"]
        tsdiff = load_model(config, target_dim=x_train.shape[-1] if x_train.ndim == 3 else 1)

        total_iters = math.ceil(len(x_labeled) / opt.batch_size)

        out_channels = [16, 32, 64, 128]

        if opt.dataset == 'HAR':
            in_channels = 9
        else:
            in_channels = x_train.shape[-1] if x_train.ndim == 3 else 1

        sf_n = min(64, x_train.shape[1] // 4)
        sf_c_num = ((x_train.shape[1] // sf_n // 2 + 1) * 2) * in_channels
        config["sf_n"] = sf_n
        config["sf_c_num"] = sf_c_num

        pyr_level = [1, 2, 3]
        feat_num = 0
        for i in pyr_level:
            feat_num += (i ** 2)
        feat_num += out_channels[-1]

        encoder_t = Backbone1d(in_channels=in_channels, out_channels=out_channels)
        encoder_sf = Backbone1d(in_channels=sf_c_num, out_channels=out_channels)
        classification_head_t = ClassificationHead(num_classes, out_channels[-1])
        classification_head_sf = ClassificationHead(num_classes, out_channels[-1])
        classification_head_tf = ClassificationHead(num_classes, out_channels[-1])

        opt.n_embed = out_channels[-1]
        seq_len = x_train.shape[1]
        sample = x_train[0]
        if len(sample.shape) == 1:
            sample = np.expand_dims(sample, axis=1)
        seq_len_sf = stft_transform(torch.from_numpy(sample).transpose(0, 1).unsqueeze(0), sf_n, sf_c_num).shape[2]
        model = TSINC(opt, encoder_t, encoder_sf, classification_head_t, classification_head_sf, classification_head_tf, num_classes, seq_len, seq_len_sf, n_embed=opt.n_embed)
        model = model.to(device)

        aug_data_l, aug_data_u = gen_aug_data(x_labeled, y_labeled, x_unlabeled, tsdiff, config, model)
        labeled_dataset = TSINCDatasetAug(x_labeled, y_labeled, aug_data_l, config["num_synthetic"])
        unlabeled_dataset = TSINCDatasetAug(x_unlabeled, y_unlabeled, aug_data_u, config["num_synthetic"])

        val_dataset = TSINCDataset(x_val, y_val)
        test_dataset = TSINCDataset(x_test, y_test)

        labeled_loader = DataLoader(labeled_dataset, sampler=RandomSampler(labeled_dataset), batch_size=opt.batch_size, num_workers=opt.num_workers)
        unlabeled_loader = DataLoader(unlabeled_dataset, sampler=RandomSampler(unlabeled_dataset), batch_size=opt.batch_size * opt.lambda_u, num_workers=opt.num_workers)
        labeled_loader_iter = iter(labeled_loader)
        unlabeled_loader_iter = iter(unlabeled_loader)

        val_loader = DataLoader(val_dataset, batch_size=opt.batch_size, num_workers=opt.num_workers)
        test_loader = DataLoader(test_dataset, batch_size=opt.batch_size, num_workers=opt.num_workers)


        stop_patience = 800 // total_iters
        early_stopping = EarlyStopping(patience=stop_patience, verbose=False)

        if opt.optim == 'SGD':
            optimizer = torch.optim.SGD(model.parameters(), lr=opt.lr, momentum=opt.momentum, weight_decay=opt.weight_decay)
        elif opt.optim == 'Adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
        else:
            optimizer = torch.optim.SGD(model.parameters(), lr=opt.lr, momentum=opt.momentum, weight_decay=opt.weight_decay)

        num_train_iter = total_iters * opt.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_train_iter, num_warmup_steps=opt.num_warmup_iter)

        bn_controller = Bn_Controller()
        ema_p = opt.ema_p
        p_model_t = torch.ones(num_classes, device=device) / num_classes
        label_hist_t = torch.ones(num_classes, device=device) / num_classes
        time_p_t = p_model_t.mean()
        p_model_sf = torch.ones(num_classes, device=device) / num_classes
        label_hist_sf = torch.ones(num_classes, device=device) / num_classes
        time_p_sf = p_model_sf.mean()

        best_val_acc = 0
        for epoch in range(1, opt.epochs + 1):
            model.train()

            prediction_l_list = []
            target_l_list = []

            for batch_idx in range(total_iters):
                optimizer.zero_grad()

                try:
                    input_l_t, diff_l_t, target_l_t = next(labeled_loader_iter)
                except:
                    labeled_loader_iter = iter(labeled_loader)
                    input_l_t, diff_l_t, target_l_t = next(labeled_loader_iter)

                try:
                    input_u_t, diff_u_t, target_u_t = next(unlabeled_loader_iter)
                except:
                    unlabeled_loader_iter = iter(unlabeled_loader)
                    input_u_t, diff_u_t, target_u_t = next(unlabeled_loader_iter)

                num_augment_l = int(opt.trans_ratio * input_l_t.shape[0])
                num_augment_u = int(opt.trans_ratio * input_u_t.shape[0])
                assert num_augment_l <= input_l_t.shape[0] - num_augment_l
                input_l_t = torch.cat([diff_l_t[num_augment_l:num_augment_l * 2], input_l_t[num_augment_l:]], dim=0)
                target_l_t = torch.cat([target_l_t[num_augment_l:num_augment_l * 2], target_l_t[num_augment_l:]], dim=0)
                input_u_t = torch.cat([diff_u_t[num_augment_u:num_augment_u * 2], input_u_t[num_augment_u:]], dim=0)

                input_l_t = input_l_t.to(device)
                target_l_t = target_l_t.to(device)
                input_u_t = input_u_t.to(device)

                input_l_sf = stft_transform(input_l_t, sf_n, sf_c_num)
                input_u_sf = stft_transform(input_u_t, sf_n, sf_c_num)

                if opt.bn_controller:
                    output_l = model(input_l_t, input_l_sf)
                    bn_controller.freeze_bn(model)
                    output_u = model(input_u_t, input_u_sf)
                    bn_controller.unfreeze_bn(model)
                else:
                    output_l = model(input_l_t, input_l_sf)
                    output_u = model(input_u_t, input_u_sf)

                logit_l_t, logit_l_sf, logit_l_tf = output_l
                logit_u_t, logit_u_sf, logit_u_tf = output_u

                loss_sup = CELoss()(logit_l_t, target_l_t, reduction='mean') + CELoss()(logit_l_sf, target_l_t, reduction='mean')
                loss_sup += CELoss()(logit_l_tf, target_l_t, reduction='mean')

                pseudo_label_t, mask_t, p_model_t, label_hist_t, time_p_t = gen_pseudo_label(logit_u_t, ema_p, time_p_t, p_model_t, label_hist_t)
                pseudo_label_sf, mask_sf, p_model_sf, label_hist_sf, time_p_sf = gen_pseudo_label(logit_u_sf, ema_p, time_p_sf, p_model_sf, label_hist_sf)

                loss_unsup = consistency_loss(logit_u_sf, pseudo_label_t, 'ce', mask=mask_t)
                loss_unsup += consistency_loss(logit_u_t, pseudo_label_sf, 'ce', mask=mask_sf)

                combined_mask = (mask_t * mask_sf).float()
                loss_unsup += consistency_loss(logit_u_tf, pseudo_label_t, 'ce', mask=combined_mask)

                loss_total = loss_sup + opt.weight_unsup * loss_unsup

                loss_total.backward()
                optimizer.step()
                scheduler.step()

                prediction_l = logit_l_t.argmax(-1)

                prediction_l_list.extend(prediction_l.detach().cpu().numpy())
                target_l_list.extend(target_l_t.detach().cpu().numpy())

            val_acc = evaluate(val_loader, model, device, config)

            if epoch * total_iters < opt.num_warmup_iter:
                continue

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                test_acc = evaluate(test_loader, model, device, config)
                print('[Epoch:{}] Test ACC: {:.4f}, Val ACC: {:.4f}'.format(epoch, test_acc, val_acc))

            early_stopping(val_acc, model)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        end = time.time()
        print(
            '[Run:{}]:[Test:{}] Best Test ACC: {:.4f}, Best Val ACC:{:.4f} in Epoch {}, time elapsed: {:.4f}\n'
            .format(run, epoch, test_acc, best_val_acc, best_epoch, end - start))


if __name__ == '__main__':
    main()

