"""
Task 3 - Univariate forecasting (UL and DL trained separately)
==============================================================
Models:
  - LSTM             : input (L, 1) -> output (H, 1) - standard recurrent network.
  - GRU              : input (L, 1) -> output (H, 1) - lightweight RNN variant.
  - CNN (1D-CNN)     : convolutional approach offering significantly faster inference
                       time, making it highly suitable for real-time 5G Edge Computing.

Notes:
  - Forecasts UL_bitrate and DL_bitrate completely independently.
  - Utilizes on-the-fly 1st-order differencing (detrending) to aid convergence.
  - Evaluates models using RMSE, MAE, MAPE, and sMAPE for extreme scale differences.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error
from keras.models import Sequential
from keras.layers import LSTM, GRU, Dense, Input, Dropout, Conv1D, Flatten
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping

from preprocessing import preprocess, inverse, COLS

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def build_model(lookback, model_type='LSTM'):
    """
    Dynamic model construction (LSTM, GRU, or 1D-CNN) for comparative evaluation.
    """
    model = Sequential([Input(shape=(lookback, 1))])
    
    if model_type == 'LSTM':
        model.add(LSTM(64, activation='tanh', return_sequences=False))
    elif model_type == 'GRU':
        model.add(GRU(64, activation='tanh', return_sequences=False))
    elif model_type == 'CNN':
        # 1D-CNN addition: Offers faster inference time, 
        # which is crucial for real-time applications in 5G Edge Computing.
        model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
        model.add(Flatten())
        
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.1))
    model.add(Dense(1))
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

def evaluate_metrics(y_true, y_pred, name, model_type, train_time, infer_time):
    """
    Calculate RMSE, MAE, MAPE (as requested), and sMAPE.
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    epsilon = 1e-8
    # Calculate the standard MAPE
    mape = 100 * np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon)))
    # Calculate sMAPE for a fairer comparison on near-zero values
    smape = 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + epsilon))
    
    print(f"--- Results {model_type} for {name} ---")
    print(f"Training Time: {train_time:.2f}s | Inference Time: {infer_time:.4f}s")
    print(f"RMSE : {rmse:.4f} | MAE : {mae:.4f} | MAPE : {mape:.2f}% | sMAPE : {smape:.2f}%\n")
    return rmse, mae, mape, smape

def plot_comparative_results(y_true, preds_dict, title, filename, zoom_limit=200):
    """
    Comparative plot of ground truth values versus predictions.
    Generates both a full-test-set plot and a zoomed-in plot.
    """
    # 1. Full plot
    plt.figure(figsize=(14, 6))
    plt.plot(y_true, label='Ground Truth', linewidth=1.5, color='black', alpha=0.8)
    
    colors = {'LSTM': 'orange', 'GRU': 'blue', 'CNN': 'green'}
    for model_type, y_pred in preds_dict.items():
        plt.plot(y_pred, label=f'Prediction ({model_type})', linewidth=1.2, alpha=0.7, color=colors.get(model_type, 'red'))
        
    plt.title(title)
    plt.xlabel('Time (Minutes in Test Set)')
    plt.ylabel('Bitrate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=130)
    plt.close()

    # 2. Zoomed plot
    plt.figure(figsize=(14, 6))
    zs = slice(0, min(zoom_limit, len(y_true)))
    
    plt.plot(y_true[zs], label='Ground Truth', linewidth=1.5, color='black', alpha=0.8)
    for model_type, y_pred in preds_dict.items():
        plt.plot(y_pred[zs], label=f'Prediction ({model_type})', linewidth=1.2, alpha=0.7, color=colors.get(model_type, 'red'))
        
    plt.title(title + f" (Zoom: First {zoom_limit} mins)")
    plt.xlabel('Time (Minutes in Test Set)')
    plt.ylabel('Bitrate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    zoom_filename = filename.replace(".png", "_zoom.png")
    plt.savefig(zoom_filename, dpi=130)
    plt.close()

def main():
    data = preprocess()
    lookback = data['uni_UL_bitrate']['Xtr'].shape[1]
    
    model_types = ['LSTM', 'GRU', 'CNN']
    
    out_dir = "univariate_results"
    os.makedirs(out_dir, exist_ok=True)
    
    # Enable 1st-order differencing for stationarity.
    # This method performs detrending and is ideal for short-term 
    # forecasts (horizon=1). It is not strict deseasonalization 
    # (e.g., removing a 24-hour pattern), but it significantly aids 
    # the convergence of neural networks.
    use_differencing = True 
    
    for col in COLS:
        print(f"\n{'='*70}")
        print(f"Training & Comparing Models for: {col}")
        if col == 'DL_bitrate':
            print("NOTE: DL_bitrate operates on a much larger scale compared to UL_bitrate.")
            print("Consequently, absolute errors (RMSE/MAE) will appear exceptionally high.")
            print("Percentage-based metrics (MAPE/sMAPE) are the appropriate indicators for comparison here.")
        print(f"{'='*70}")
        
        X_train, y_train = data[f'uni_{col}']['Xtr'], data[f'uni_{col}']['ytr']
        X_test, y_test = data[f'uni_{col}']['Xte'], data[f'uni_{col}']['yte']
        scaler = data['scalers'][col]
        
        y_train_2d = y_train.reshape(-1, 1)
        y_test_2d = y_test.reshape(-1, 1)
        y_test_real = inverse(scaler, y_test_2d)
        
        # Apply on-the-fly differencing to the scaled data
        if use_differencing:
            last_X_train = X_train[:, -1, :] 
            y_train_target = y_train_2d - last_X_train
        else:
            y_train_target = y_train_2d
            
        all_preds = {}
        
        for m_type in model_types:
            print(f"-> Starting training for {m_type}...")
            model = build_model(lookback, model_type=m_type)
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            start_train = time.time()
            model.fit(
                X_train, y_train_target, 
                epochs=50, 
                batch_size=32, 
                validation_split=0.15, 
                callbacks=[early_stop], 
                shuffle=True, 
                verbose=0
            )
            train_time = time.time() - start_train
            
            start_infer = time.time()
            preds_raw = model.predict(X_test, verbose=0)
            infer_time = time.time() - start_infer
            
            # Reverse the differencing
            if use_differencing:
                last_X_test = X_test[:, -1, :]
                preds_scaled = preds_raw + last_X_test
            else:
                preds_scaled = preds_raw
                
            # Inverse transform to the original scale (actual bitrates)
            preds_real = inverse(scaler, preds_scaled)
            all_preds[m_type] = preds_real
            
            evaluate_metrics(y_test_real, preds_real, col, m_type, train_time, infer_time)
            
        # Export comparative plot
        plot_comparative_results(
            y_test_real, 
            all_preds, 
            f"Univariate Forecasting - {col} (LSTM vs GRU vs CNN)", 
            f"{out_dir}/plot_compare_{col}.png"
        )

if __name__ == "__main__":
    main()