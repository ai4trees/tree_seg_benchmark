## Get Started

### Installation

First you have to install the Python package and its dependencies:

1. Install [PyTorch](https://pytorch.org/get-started/locally).
2. Install [torch-scatter](https://github.com/rusty1s/pytorch_scatter).
3. Install [torch-cluster](https://pypi.org/project/torch-cluster).
4. Install pointtorch:
    ```bash
    python -m pip install --upgrade git+https://github.com/ai4trees/pointtorch.git
    ```
5. Install pointtree:
    ```bash
    python -m pip install --upgrade git+https://github.com/ai4trees/pointtree.git
    ```
7. Install our Python package by running the following command inside root directory:
    ```bash
    cd tree_seg_benchmark
    python -m pip install .
    ```

### Dataset Preparation

To download and preprocess the benchmarking datasets, run:

```bash
python .\scripts\1_prepare_datasets.py
```

If you only want to use some of the datasets, you can use the `--datasets` option to select those datasets:

```bash
python .\scripts\1_prepare_datasets.py --datasets TreeLearn,LAUTx
```
