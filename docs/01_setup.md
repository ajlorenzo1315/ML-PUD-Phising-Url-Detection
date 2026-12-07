## Python Package Installation

ML-PUD follows a modular Python architecture using the `src` layout.

The project is configured through `pyproject.toml`, which defines its metadata, dependencies and
package discovery rules.

### Editable installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Editable installation allows developers to modify the source code without reinstalling the package
after every change.

### Common Dataset Reader

The `phishing.datasets` module provides a unified interface for loading CSV, Excel and Parquet
datasets.

This abstraction ensures that dataset acquisition, inspection, standardization and feature
extraction modules can reuse the same data-loading implementation.

### Import validation

```bash
python -c "from phishing.datasets import read_dataset"
```

Using an installable Python package avoids manual `PYTHONPATH` configuration and improves
portability, maintainability and reproducibility.
