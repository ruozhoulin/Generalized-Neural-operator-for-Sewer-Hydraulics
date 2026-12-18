# Generalized Neural operator for Sewer Hydraulics

This repository contains the code, trained model parameters, and example data accompanying a manuscript currently under submission.

## Contents

- `tutorial.ipynb`: tutorial notebook for model prediction, performance evaluation, runtime measurement, and visualization.
- `operators.py`: neural operator implementations.
- `utilities.py`: data processing, evaluation, and plotting helpers.
- `input/`: trained model parameters, example dataset, and sewer network file.

## Data sources

- **Sewer network data:** https://data.gov.hk/en-datasets
- **Rainfall data:** https://data.weather.gov.hk/weatherAPI/opendata/hourlyRainfall.php?lang=en

## Setup and execution

### Tested configuration

- Operating system: Ubuntu 24.04.4 LTS
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU
- Python: 3.12.9
- PyTorch: 2.7.0 with CUDA 12.8

[requirements.txt](requirements.txt) lists the tested Python package versions. The appropriate PyTorch build depends on your platform.

### Installation

Create and activate a Python 3.12.9 environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

**Estimated installation time:** Less than one hour to download and install the dependencies in a clean Python environment, depending on internet connection speed.

## License

The source code is distributed under the [MIT License](https://opensource.org/license/mit).

## Citation

Citation information will be updated upon publication.
