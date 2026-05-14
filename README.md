# Coin Detection, Classification, and Counting

**Image Processing and Computer Vision - Assignment Module #1**  
University of Bologna

## Setup

This project requires the `coin_dataset.zip` file, which is **not included in the repository** (excluded via `.gitignore`).

### On Google Colab

1. Upload `coin_dataset.zip` to your Google Drive under `MyDrive/AssignmentsIPCV/`
2. Run the setup cell at the top of the notebook to mount Drive and extract the dataset:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')

   !cp -r /content/drive/MyDrive/AssignmentsIPCV/coin_dataset.zip ./
   !unzip -o coin_dataset.zip
   ```

### Locally

Place `coin_dataset.zip` in the project root and extract it:
```bash
unzip -o coin_dataset.zip -x "__MACOSX/*" "*.DS_Store"
```

## Dataset structure

```
coin_dataset/
├── reference_set/   # 8 images, one per coin denomination (filename = value)
└── target_set/      # images with multiple coins, no labels
```
