# Cross-modal IMU–video learning for human activity recognition

PyTorch code to recognise human activities from motion sensors (accelerometer and gyroscope), using video during pre-training.

## Idea

1. **Pre-training:** an IMU encoder and a video encoder learn to match windows recorded at the same time.
2. **Classification:** the video encoder is dropped. The IMU encoder is used alone to classify 32 activities.

| Part | Choice |
|---|---|
| IMU encoder | Patch-based Transformer inspired by PatchTST (4 layers, 128 dimensions) |
| Video encoder | VideoMAE, pre-trained on Something-Something V2 |
| Pre-training loss | Sigmoid contrastive loss (as in SigLIP) |
| Classification | Small MLP head on a frozen encoder, or full fine-tuning |
| Few-shot tests | 10, 20, 50 and 100 windows per class, 5 runs |

## Data

[UESTC-MMEA-CL](https://ivipclab.github.io/publication_uestc-mmea-cl/mmea-cl/): video, accelerometer and gyroscope, 32 activities. Sensor signals are cut into 5-second windows at 50 Hz with 50% overlap.

Put the dataset in `data/UESTC-MMEA-CL/` with `train.txt`, `val.txt`, `test.txt`, `sensor/` and `video/`.

## Run

```bash
pip install -r requirements.txt

python main.py --mode preprocess
python main.py --mode pretrain
python main.py --mode classify --classify-mode both
python main.py --mode evaluate
```

`python main.py --mode all` runs every step. Settings are in `configs/config.py`.

## Status

- Results are not reported yet: the experiments must be run again after the latest corrections to the loss and the IMU encoder.
- In the few-shot tests, early stopping still uses the test set. A validation set should be used instead.
- Evaluation on other datasets (out-of-distribution) is not implemented yet.

## Author

Younes Elbouknify, personal project based on a published cross-modal approach.
