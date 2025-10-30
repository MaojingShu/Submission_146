# Cross-View Interaction and Collaboration for Semi-supervised Time Series Classification
This is the code for the paper "Cross-View Interaction and Collaboration for Semi-supervised Time Series Classification". For the complete results of the comparative experiments in the paper, please refer to [appendix](./appendix.pdf).

### Setup

The datasets used are from UCR Time Series Classification Archive. Unzip the package and put all datasets into `./datasets`.

- [UCRArchive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCRArchive_2018.zip)

### Run Experiment

1. Please prepare a pre-trained diffusion model for data augmentation, or train one from scratch as follows.

```
python train_diffusion.py --data_dir ./datasets/ --dataset xxx -c ./configs/train_diff.yaml
python save_diff_models.py
```

2. To conduct the semi-supervised experiment, run

```
python main.py --data_dir ./datasets/ --dataset xxx --label_ratio 0.1  -c ./configs/diffaug_config.yaml --ckpt ./diffusion_model
```

## Acknowledgements

Our implementation uses the source code from the following repositories:

TSDiff: https://github.com/amazon-science/unconditional-time-series-diffusion

TSTFC: https://github.com/qianlima-lab/TS-TFC
