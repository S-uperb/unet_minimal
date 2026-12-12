# Minimal U-Net for Photoacoustic Imaging

A PyTorch U-Net that predicts simulated photoacoustic images from optical absorption maps.

## Quick Start

From the `unet_minimal` directory, install the dependencies:

```sh
python -m pip install torch numpy scipy matplotlib
```

Place the MATLAB `.mat` files in `PAI_DataZZZ/`. Each file must contain `phantom_input` (the absorption map) and `das_img` (the target image).

```sh
python train.py
```

To train with Huber and SSIM loss and a learning-rate scheduler, run `python train_ssim_scheduler.py` instead. Training outputs are saved in `results_*` directories.
