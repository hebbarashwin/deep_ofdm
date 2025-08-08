# Deep OFDM Neural Modulation

Neural modulation for robust OFDM in high-mobility scenarios using deep learning.

## Overview

This repository implements neural modulation and receiving techniques for OFDM systems, focusing on robust performance in high-mobility wireless environments. The system combines traditional OFDM with deep learning-based modulation and receiving to improve performance under challenging channel conditions.

## Key Features

- **Neural Modulation**: End-to-end learning of optimal modulation strategies
- **Neural Receiving**: Deep learning-based signal detection and decoding
- **High-Mobility Support**: Robust performance across various Doppler scenarios (0-60 m/s)
- **Flexible Modulation**: Support for both traditional QAM and neural modulation schemes
- **Multiple Channel Models**: CDL, TDL, and AWGN channel support

## Quick Start

### Dependencies

Install the required packages:

```bash
pip install sionna tensorflow einops dataclasses-json numpy matplotlib tqdm
```

### Basic Usage

1. **Training** (Neural Precoder with Neural Modulation):
```bash
python main.py \
    --min_speed 0.0 --max_speed 40.0 --inf_speed 60.0 \
    -ncc 48 -txcc 36 \
    --precoder_mode nm --modulation neural --models end \
    --num_subcarriers 128 \
    --training y -nsteps 300000 \
    -id "run1" --gpu 0 --overwrite y
```

2. **Inference** at different speeds:
```bash
# Test at 0 m/s (static)
python inference.py -id "run1" --gpu 0 --inf_speed 0.0

# Test at 10 m/s (low mobility)
python inference.py -id "run1" --gpu 0 --inf_speed 10.0

# Test at 40 m/s (high mobility)
python inference.py -id "run1" --gpu 0 --inf_speed 40.0

# Test at 60 m/s (very high mobility)
python inference.py -id "run1" --gpu 0 --inf_speed 60.0
```

## Key Parameters

### System Configuration
- `--precoder_mode`: Processing scheme
  - `nrx`: Neural receiver only  
  - `nm`: Neural modulation + neural receiver
- `--modulation`: Modulation type (`qam`, `neural`, `custom`)
- `--models`: Neural architecture (`cnn`, `attention`, `end`)

### OFDM Parameters
- `--num_subcarriers`: Number of OFDM subcarriers (default: 128)
- `--num_ofdm_symbols`: OFDM symbols per frame (default: 14)
- `--cyclic_prefix_length`: CP length (default: 6)
- `--subcarrier_spacing`: Subcarrier spacing in Hz (default: 15e3)

### Neural Network Architecture
- `-ncc, --num_conv_channels`: RX neural network channels (default: 64)
- `-txcc, --tx_num_conv_channels`: TX neural network channels
- `--num_layers`: Number of residual blocks (default: 4)
- `--kernel_size`: Convolution kernel size

### Training Parameters
- `--training`: Enable training mode (`y`/`n`)
- `-nsteps, --num_training_iterations`: Training iterations (default: 100000)
- `--training_batch_size`: Batch size for training (default: 128)
- `-lr, --initial_learning_rate`: Learning rate (default: 1e-3)

### Channel & Mobility
- `--min_speed`, `--max_speed`: Training speed range (m/s)
- `--inf_speed`: Inference/test speed (m/s)
- `--channel_model`: Channel type (`cdl`, `tdl`, `awgn`)
- `--channel_type`: Specific channel profile (e.g., `C`)

### Simulation Parameters
- `--inference_ebno_min/max/step`: Eb/N0 range for testing
- `--inference_batch_size`: Inference batch size
- `--max_mc_iter`: Maximum Monte Carlo iterations

## Output Structure

Results are saved in `results_precoding2/<experiment_id>/`:
```
run1/
├── config.json          # Configuration used
├── args.txt            # Command line arguments
├── logs/               # Training and inference logs
├── weights/            # Trained model weights
└── *.pdf, *.txt       # Performance plots and results
```

## Example Configurations

### High-Mobility Neural Modulation
```bash
python main.py --precoder_mode nm --modulation neural \
    --min_speed 20.0 --max_speed 60.0 --training y \
    -ncc 64 -txcc 48 --num_layers 6 \
    -id "high_mobility_np" --gpu 0
```

### Baseline Neural Receiver Only
```bash
python main.py --precoder_mode nrx --modulation qam \
    --num_bits_per_symbol 6 --training y \
    -ncc 48 --num_layers 4 \
    -id "baseline_nrx" --gpu 0
```

## Performance Evaluation

The system evaluates performance using:
- **BER** (Bit Error Rate)
- **BLER** (Block Error Rate) 
- Comparisons against baseline methods:
  - Perfect CSI
  - LS channel estimation
  - LMMSE estimation

Results are automatically plotted and saved as PDF files with detailed performance curves across different Eb/N0 values and mobility scenarios.

## File Structure

- `main.py`: Training script and main entry point
- `inference.py`: Inference and evaluation script
- `neural_mod.py`: Core OFDM simulation framework
- `models.py`, `models_end.py`: Neural network architectures
- `models_attention_renamed.py`: Attention-based models
- `utils.py`: Utility functions for tensor operations

## Citation

If you use this code in your research, please cite our paper:

[Deep-OFDM: Neural Modulation for High Mobility](https://arxiv.org/abs/2506.17530)