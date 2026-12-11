# Student Performance Predictor

A machine learning system that predicts student academic outcomes, including pass/fail status, from academic and student profile data. The project provides data preprocessing, offline model training, evaluation metrics, and a local web interface for course and student predictions.

> **Warning:** The datasets included in this repository are mock datasets created for demonstration and testing purposes. Replace them with your own authorized, validated datasets before using the system for real academic decisions.

## Features

- Predicts student pass/fail outcomes from CAT scores and demographic or study factors
- Searches for students by name or student ID
- Supports course-level pass/fail result summaries
- Saves trained model and evaluation metrics locally
- Runs through a lightweight Python web interface

## Project Files

- `train.py` - trains and evaluates the pass/fail model
- `pass_fail_data.py` - loads and prepares student performance records
- `model.py` - runs the local prediction web interface
- `docs/` - contains the source and integrated datasets
- `pass_fail_model.pkl` - generated trained model
- `pass_fail_metrics.json` - generated training and evaluation metrics

## Requirements

- Python 3
- NumPy
- Pandas

Install the Python dependencies:

```bash
pip install numpy pandas
```

## Usage

Place the integrated dataset at `docs/integrated_dataset.csv`, then train the model:

```bash
python train.py
```

Start the local web interface:

```bash
python model.py
```

Open `http://127.0.0.1:8000` in a browser.

---

**World Changer Technologies**
