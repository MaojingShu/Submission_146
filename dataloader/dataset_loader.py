# -*- coding: utf-8 -*-
import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


class TSINCDataset(Dataset):
    def __init__(self, data, target, transform_list=None, num_synthetic=3):
        self.data = data
        self.target = target
        self.transform_list = transform_list
        num_synthetic = int(num_synthetic)

        if len(self.data.shape) == 2:
            self.data = np.expand_dims(self.data, axis=2)

        self.origin_data = self.data.transpose(0, 2, 1).astype(np.float32)

        if transform_list is not None:
            all_data = []
            self.transform_list = [transform_list[i % len(transform_list)] for i in range(num_synthetic)]
            for transform in self.transform_list:
                trans_data = []
                for i in range(self.origin_data.shape[0]):
                    trans_data.append(transform(self.origin_data[i].transpose(1, 0)))
                trans_data = np.array(trans_data).transpose(0, 2, 1).astype(np.float32)
                all_data.append(trans_data)
            self.aug_data = all_data
            self.num_synthetic = num_synthetic


    def __getitem__(self, index):
        if self.transform_list is not None:
            synthetic_index = random.randint(0, self.num_synthetic-1)
            return self.origin_data[index], self.aug_data[synthetic_index][index], self.target[index]
        else:
            return self.origin_data[index], self.origin_data[index], self.target[index]


    def __len__(self):
        return len(self.target)


class TSINCDatasetAug(Dataset):
    def __init__(self, data, target, aug_data, num_synthetic):
        self.data = data
        self.target = target
        num_synthetic = int(num_synthetic)

        if len(self.data.shape) == 2:
            self.data = np.expand_dims(self.data, axis=2)

        self.origin_data = self.data.transpose(0, 2, 1).astype(np.float32)
        self.aug_data = aug_data

        self.num_synthetic = num_synthetic

    def __getitem__(self, index):
        synthetic_index = random.randint(0, self.num_synthetic-1)
        return self.origin_data[index], self.aug_data[synthetic_index][index], self.target[index]

    def __len__(self):
        return len(self.target)


def load_ucr_data(data_dir, dataset, seed):
    train_file_path = os.path.join(data_dir, dataset, dataset + '_TRAIN.tsv')
    test_file_path = os.path.join(data_dir, dataset, dataset + '_TEST.tsv')

    train_dataset = pd.read_csv(train_file_path, sep='\t', header=None)
    test_dataset = pd.read_csv(test_file_path, sep='\t', header=None)

    y_train = train_dataset.iloc[:, 0]
    x_train = train_dataset.iloc[:, 1:]

    y_test = test_dataset.iloc[:, 0]
    x_test = test_dataset.iloc[:, 1:]

    x_all = pd.concat([x_train, x_test])
    y_all = pd.concat([y_train, y_test])
    num_classes = y_all.nunique()

    x_all = x_all.values.astype(np.float32)
    y_all = y_all.values.astype(np.int64)

    # label encoding
    le = LabelEncoder()
    le.fit(y_all)
    y_all = le.transform(y_all)

    # split train, val and test set
    x_train_val, x_test, y_train_val, y_test = train_test_split(x_all, y_all, test_size=0.2, random_state=0)
    x_train, x_val, y_train, y_val = train_test_split(x_train_val, y_train_val, test_size=0.25, random_state=seed)

    return x_train, y_train, x_val, y_val, x_test, y_test, num_classes


def normalize_ucr_data(data_train, data_val, data_test):
    shape_train, shape_val, shape_test = data_train.shape, data_val.shape, data_test.shape
    scaler = StandardScaler()
    scaler.fit(data_train.reshape((-1, 1)))
    data_train = scaler.transform(data_train.reshape((-1, 1))).reshape(shape_train)
    data_val = scaler.transform(data_val.reshape((-1, 1))).reshape(shape_val)
    data_test = scaler.transform(data_test.reshape((-1, 1))).reshape(shape_test)
    return data_train, data_val, data_test


def stft_loop(input_sf, sf_n):
    input_sf_all = []
    for k in range(0, input_sf.shape[0], 5000):
        input_sf_part = torch.stft(input_sf[k:k + 5000], n_fft=input_sf.shape[1] // sf_n, return_complex=False)
        input_sf_all.append(input_sf_part)
    input_sf = torch.cat(input_sf_all, dim=0)
    return input_sf


def stft_transform(input_t, sf_n, sf_c_num):
    input_sf = input_t.reshape(input_t.shape[0] * input_t.shape[1], -1)
    try:
        input_sf = torch.stft(input_sf, n_fft=input_sf.shape[1] // sf_n, return_complex=False)
    except:  # split the batch and make stft again, avoiding pytorch error for DuckDuckGeese Dataset
        input_sf = stft_loop(input_sf, sf_n)
    input_sf = input_sf.transpose(2, 3)
    input_sf = input_sf.reshape(input_t.shape[0], sf_c_num, input_sf.shape[-1])
    return input_sf





