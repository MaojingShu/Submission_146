import os
import shutil

# Define source and target directories
logs_dir = "./lightning_logs"
models_dir = "./diffusion_model"

# Ensure the target directory exists
os.makedirs(models_dir, exist_ok=True)


# Function to extract loss from the checkpoint filename
def extract_loss(filename):
    try:
        epoch = int(filename.split("epoch=")[1].split("-")[0])
        loss = float(filename.split("train_loss=")[1].split(".ckpt")[0])
        return epoch, loss
    except IndexError:
        return 800, float("inf")  # Assign a high value if loss cannot be parsed


# Traverse through each dataset folder
for dataset in os.listdir(logs_dir):
    dataset_path = os.path.join(logs_dir, dataset, "lightning_logs")
    if not os.path.isdir(dataset_path):
        continue
    if not os.path.isfile(os.path.join(logs_dir, dataset, "lightning_logs/version_0/checkpoint_epoch_800.ckpt")):
        print(f"Skipping {dataset}")
        continue

    # Search for checkpoints across all versions
    saved_epoch = 1
    smallest_loss = float("inf")
    smallest_ckpt = None

    version = "version_0"
    checkpoints_dir = os.path.join(dataset_path, version, "checkpoints")
    if not os.path.isdir(checkpoints_dir):
        continue

    target_ckpt_name = f"{dataset}.ckpt"
    target_ckpt_path = os.path.join(models_dir, target_ckpt_name)
    checkpoints_dir = os.path.join(dataset_path, version)
    best_ckpt = os.path.join(checkpoints_dir, "best_checkpoint.ckpt")
    shutil.copy(best_ckpt, target_ckpt_path)
    print(f"Copied: {best_ckpt} -> {target_ckpt_path}")
