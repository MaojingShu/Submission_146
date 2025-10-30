# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class Backbone1d(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.):
        super(Backbone1d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = dropout

        self.layer1 = nn.Sequential(
            nn.Conv1d(self.in_channels, self.out_channels[0], kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(self.out_channels[0]),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )

        self.layer2 = nn.Sequential(
            nn.Conv1d(self.out_channels[0], self.out_channels[1], kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(self.out_channels[1]),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )

        self.layer3 = nn.Sequential(
            nn.Conv1d(self.out_channels[1], self.out_channels[2], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(self.out_channels[2]),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )

        self.layer4 = nn.Sequential(
            nn.Conv1d(self.out_channels[2], self.out_channels[3], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(self.out_channels[3]),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )

        self.adaptive_pool = torch.nn.AdaptiveAvgPool1d(1)
        self.flatten = torch.nn.Flatten()

    def forward(self, x):
        h_1 = self.layer1(x)  # (B, 1, D)->(B, 8, D/2)
        h_2 = self.layer2(h_1)  # (B, 8, D/2)->(B, 16, D/4)
        h_3 = self.layer3(h_2)  # (B, 16, D/4)->(B, 32, D/4)
        h_4_1 = self.layer4(h_3)  # (B, 32, D/4)->(B, 64, D/4)
        h_4 = self.flatten(self.adaptive_pool(h_4_1))
        return h_1, h_2, h_3, h_4_1, h_4


class ClassificationHead(nn.Module):
    def __init__(self, num_classes, hidden_dim):
        super(ClassificationHead, self).__init__()

        self.layer = nn.Sequential(
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = self.layer(x)
        return x


class ECA(nn.Module):
    def __init__(self, k_size=3):
        super(ECA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, L)
        y = self.avg_pool(x)  # (B, C, 1)
        y = self.conv(y.transpose(-1, -2))  # (B, 1, C)
        y = self.sigmoid(y).transpose(-1, -2)  # (B, C, 1)
        return x * y.expand_as(x)


class TSINC(nn.Module):
    def __init__(self, opt, encoder_t, encoder_sf, head_t, head_sf, head_tf, num_classes, seq_len, seq_len_sf, n_embed=128):
        super(TSINC, self).__init__()
        self.encoder_t = encoder_t
        self.encoder_sf = encoder_sf
        self.head_t = head_t
        self.head_sf = head_sf
        self.head_tf = head_tf
        self.seq_len = min((seq_len + 3) // 4, (seq_len_sf + 3) // 4)
        self.proj_t = nn.Conv1d(n_embed, n_embed // 2, kernel_size=1, bias=False)
        self.proj_sf = nn.Conv1d(n_embed, n_embed // 2, kernel_size=1, bias=False)
        self.bn_t = nn.BatchNorm1d(n_embed // 2)
        self.bn_sf = nn.BatchNorm1d(n_embed // 2)
        self.mix = nn.Conv1d(n_embed, n_embed, kernel_size=1, bias=False)
        self.eca = ECA(k_size=3)
        self.init_weights()

    def forward(self, input_t, input_sf):
        output_t_list = self.encoder_t(input_t)
        output_sf_list = self.encoder_sf(input_sf)
        output_t = output_t_list[-1]
        output_sf = output_sf_list[-1]
        logit_t = self.head_t(output_t)
        logit_sf = self.head_sf(output_sf)

        feat_t = output_t_list[-2]
        feat_sf = output_sf_list[-2]
        feat_t = self.bn_t(self.proj_t(feat_t))
        feat_sf = self.bn_sf(self.proj_sf(feat_sf))
        feat_t = F.normalize(feat_t, p=2, dim=1)
        feat_sf = F.normalize(feat_sf, p=2, dim=1)
        if feat_t.shape[-1] != self.seq_len:
            feat_t = F.interpolate(feat_t, size=self.seq_len, mode='linear', align_corners=False)
        if feat_sf.shape[-1] != self.seq_len:
            feat_sf = F.interpolate(feat_sf, size=self.seq_len, mode='linear', align_corners=False)
        feat_tf = torch.cat((feat_t, feat_sf), dim=1)
        feat_tf = self.mix(feat_tf)
        feat_tf = self.eca(feat_tf)
        logit_tf = self.head_tf(F.adaptive_avg_pool1d(feat_tf, 1).squeeze(-1))
        return logit_t, logit_sf, logit_tf

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, torch.nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)
