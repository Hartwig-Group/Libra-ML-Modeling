# Libra-ML-Modeling

## Overview

This repository contains a collection of Python scripts, Jupyter notebooks, datasets, and XYZ files that were used to train the models for the paper "A 3D, Structure-Based, Deep Learning Approach for Predicting the Regioselectivity of Transition-Metal Catalysis" by Hadler et al. 

**Paper DOI:** 

[!NOTE]
This repository is intended for users who wish to **reproduce** the model training presented in the paper. If you just want to use the trained models to predict selectivity or generate catalyst geometries, please refer to the main [Libra-ML repository](https://github.com/Hartwig-Group/Libra-ML)!*

**Main Libra-ML Repository/Package:** [https://github.com/Hartwig-Group/Libra-ML](https://github.com/Hartwig-Group/Libra-ML)

**Zenodo Archive:** 

## Installation

This repository uses [uv](https://github.com/astral-sh/uv) to manage and install the dependencies.

1.  **Clone the repository:**
    ```bash
    $ git clone git@github.com:nhadler/Libra-ML-Modeling.git
    $ cd Libra-ML-Modeling
    ```

2.  **Install most dependencies using `uv`:**
    Run the following command. This will install most project dependencies listed in `pyproject.toml`.

    ```bash
    $ uv sync
    ```

3.  **Manually Install CUDA-enabled PyTorch and PyTorch Geometric:**
    Due to the variability of CUDA versions and configurations across different systems, you need to install PyTorch and PyTorch Geometric (and their dependencies like `torch_scatter`, `torch_sparse`, etc.) manually to ensure they are compatible with your specific CUDA environment (or if you need a CPU-only build).

    *   **Install PyTorch:** Visit the official PyTorch installation page ([https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)). Select your operating system, package manager (`pip`), CUDA version (or CPU), and copy the generated installation command. Run this command using `uv pip install`, adding `--force-reinstall` to ensure it replaces any previous installation.
        ```bash
        # Example (replace with the command from the PyTorch website for your setup)
        $ uv pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu118
        ```

    *   **Install PyTorch Geometric (PyG) and dependencies:** Visit the PyTorch Geometric installation instructions page ([https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)). Find the command corresponding to the *specific versions* of PyTorch and CUDA you just installed. Run this command using `uv pip install`, again adding `--force-reinstall`.
        ```bash
        # Example (replace with the command from the PyG website for your setup)
        $ uv pip install --force-reinstall torch_geometric torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.6.0+cu118.html # Adjust URL based on PyTorch/CUDA version
        ```

4.  **Running Code:**
    To run any Python script within the isolated environment created by `uv`:
    ```bash
    $ uv run python your_script.py
    ```
    To run Jupyter Lab/Notebook:
    ```bash
    $ uv run --with jupyter jupyter lab # or jupyter notebook
    ```
    The `--with jupyter` flag tells `uv` to include the `jupyter` executable, which might not be in the base environment but is necessary to launch Jupyter Lab.

