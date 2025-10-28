#  Project Overview

This project implements the TL-VAR (Transfer Learning Vector Autoregression) model proposed in the paper *"Improving Time Series Estimation and Prediction via Transfer Learning"* by Yuchang Lin, Qianqian Zhu, and Guodong Li (2025).

TL-VAR addresses the challenge of **estimating high-dimensional VAR models** with **limited observations** by transferring shared representations from related but richer source datasets. It achieves **enhanced estimation efficiency and forecasting accuracy**, especially in settings like macroeconomic forecasting where sample size mismatches are common across datasets.


## 📁 Project Structure

- **`TL_VAR.py`**: Core implementation of the TL-VAR algorithm.
- **`TL_VAR_initial.py`**: Initialization functions for tensors and latent factor models.
- **`tensorOp.py`**: Tensor operations (e.g., unfold, fold).
- **`basic_function.py`**: Utility functions for modeling and training.
- **`VARlasso.py`**, **`nuclear_VAR.py`**: Alternative VAR approaches with Lasso or nuclear norm regularization.
- **`analysis.ipynb`**: Jupyter notebook with experiments and visualizations.
- **`realdata/`**: Contains multivariate time series data:
  - `classify/`: Original CSV files per country.
  - `transformed/`: Preprocessed (e.g., differenced or normalized) versions.

## 🚀 Key Features

- Implements transfer learning via shared latent components across domains.
- Supports low-rank tensor factorization for efficient parameterization.
- Modular and extensible structure for experimenting with different regularizations (e.g., Lasso, nuclear norm).
- Includes time series cross-validation (`TimeSeriesSplit`) for robust evaluation.
