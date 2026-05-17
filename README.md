# 5G Beam Prediction Project

This project implements machine learning models for predicting the best 5G beam SSB (Synchronization Signal Block) index using temporal sequences of LTE and NR KPIs (Key Performance Indicators). The models utilize historical data windows to forecast optimal beam selection for improved network performance.

## Features

- **Multiple Model Architectures**: LSTM, CNN, and TCN implementations
- **Temporal Sequence Prediction**: Uses sliding windows of historical data (context length: 10 time steps)
- **Feature Engineering**: Combines continuous and categorical features from LTE/NR signals
- **Top-N Beam Classification**: Focuses on the most frequent beam indices for practical deployment

## Dataset

The project uses the `CHI-JA-WLOOP-ATT-PING-MERGED.csv` dataset containing:
- **Time Series Data**: Timestamped measurements
- **Target Variable**: `5G KPI PCell RF Best Beam SSB Idx` (beam index to predict)
- **Continuous Features**: Signal strengths (RSRP, RSRQ, SINR), power measurements, geometry (lat/lon, speed), etc.
- **Categorical Features**: PCI (Physical Cell ID), EARFCN, bandwidth values for serving and neighbor cells

## Models

### LSTM Model (`model_lstm.py`)
- Bidirectional LSTM with embedding layers for categorical features
- Concatenates average pooling and last hidden state for classification
- Configurable hidden size, layers, and dropout

### CNN Model (`model_cnn.py`)
- Convolutional layers for temporal feature extraction
- Followed by fully connected layers for classification

### TCN Model (`model_tcn.py`)
- Temporal Convolutional Network with dilated convolutions
- Captures long-range dependencies in time series

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd fyp-beam-prediction
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   # Activate the environment
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage



### Training

Train any of the models using the provided scripts:

```bash
# Train LSTM model
python train_lstm.py

# Train CNN model
python train_cnn.py

# Train TCN model
python train_tcn.py
```

Each training script will:
- Load and preprocess the data
- Filter to top 10 most frequent beams
- Split data into train/validation sets
- Train the model with early stopping
- Save the best model checkpoint
- Generate evaluation metrics and confusion matrix

### Configuration

Modify `config.py` to adjust:
- Data paths and column names
- Model hyperparameters (epochs, batch size, learning rate)
- Feature selections (continuous and categorical)
- Context window size

### Data Loading

The `data_loader.py` handles:
- CSV loading with datetime parsing
- Feature separation (continuous vs categorical)
- Temporal window creation
- Missing value handling
- Categorical encoding

## Model Evaluation

The training scripts output:
- Training/validation accuracy (top-1 and top-3)
- Confusion matrix visualization
- Best model saved as `.pt` file

## Dependencies

- numpy
- pandas
- torch (PyTorch)
- scikit-learn
- matplotlib
- seaborn
- tqdm
- shap (for potential interpretability)
- config

## Project Structure

```
├── config.py              # Configuration settings
├── data_loader.py         # Data loading and preprocessing
├── model_lstm.py          # LSTM model implementation
├── model_cnn.py           # CNN model implementation
├── model_tcn.py           # TCN model implementation
├── train_lstm.py          # LSTM training script
├── train_cnn.py           # CNN training script
├── train_tcn.py           # TCN training script
├── requirements.txt       # Python dependencies
├── label_map.json         # Beam index mapping
├── best_lstm_model.pt     # Trained LSTM model
├── best_model.pt          # Trained model (generic)
└── CHI-JA-WLOOP-ATT-PING-MERGED.csv  # Dataset
```

## Results

The models achieve beam prediction accuracy on the validation set. Performance varies by model architecture and hyperparameter tuning.


## Acknowledgments

- Dataset provided by Narayanan, Zhang & Andrews 2022
- Based on research in 5G beam management and temporal prediction