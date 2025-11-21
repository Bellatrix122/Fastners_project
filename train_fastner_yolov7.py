# train_fastener_yolov7.py
import os
from pathlib import Path

# Paths
DATA_YAML = "../dataset_clean/data.yaml"        # dataset path
CFG = "cfg/training/yolov7.yaml"                # model config
WEIGHTS_INIT = "yolov7.pt"                      # pretrained COCO model
RUN_NAME = "fastener_full_gpu"                  # folder inside runs/train/

def main():
    cmd = (
        f"python train.py "
        f"--workers 0 "               # Windows-safe
        f"--device 0 "                # GPU
        f"--batch-size 8 "            # adjust based on GPU
        f"--data {DATA_YAML} "
        f"--img 640 640 "
        f"--cfg {CFG} "
        f"--weights {WEIGHTS_INIT} "
        f"--name {RUN_NAME} "
        f"--epochs 50"
    )

    print("🔵 Running training command:\n", cmd, "\n")
    os.system(cmd)

if __name__ == "__main__":
    main()
