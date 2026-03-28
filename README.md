# CycleGAN Training Pipeline

This project implements a modular pipeline for training a CycleGAN model on unpaired images, specifically using the FLIR ADAS dataset for thermal-to-RGB image translation.

## Project Structure

- `data/`: Directory for datasets
- `src/`: Source code
  - `models/`: CycleGAN model definitions
  - `utils/`: Utility functions
  - `data/`: Data loading and preprocessing
- `requirements.txt`: Python dependencies

## Setup

1. Download FLIR ADAS dataset from https://www.flir.com/oem/adas/adas-dataset-form/ (requires registration)
2. Extract to `data/flir_adas/` with structure:
   - `data/flir_adas/images_rgb_train/data/`
   - `data/flir_adas/images_rgb_val/data/`
   - `data/flir_adas/images_thermal_train/data/`
   - `data/flir_adas/images_thermal_val/data/`
3. Install dependencies: `pip install -r requirements.txt`
4. Run training: `python src/train.py`

## Usage

- Modify `src/config.py` for hyperparameters
- Run `python src/train.py` to start training
- Checkpoints saved in `checkpoints/`