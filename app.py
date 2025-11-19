from flask import Flask, render_template, request, send_file, url_for
import os
import tempfile
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import pywt
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis

app = Flask(__name__)

# -----------------------
# Preprocessing Functions
# -----------------------
def bandpass(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return filtfilt(b, a, data)

def wavelet_denoise(data, wavelet='db4', level=5):
    coeffs = pywt.wavedec(data, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(data)))
    denoised_coeffs = [pywt.threshold(c, uthresh, mode='soft') if i > 0 else c 
                       for i, c in enumerate(coeffs)]
    return pywt.waverec(denoised_coeffs, wavelet)[:len(data)]

def preprocess(file_stream, output_filename):
    if not output_filename.lower().endswith('.csv'):
        output_filename = os.path.splitext(output_filename)[0] + '.csv'

    all_sheets = pd.read_excel(file_stream, sheet_name=None)
    fs = 500
    cleaned_sheets = {}

    for sheet_name, df in all_sheets.items():
        timestamp_col = df.columns[0]
        timestamps = df[timestamp_col].reset_index(drop=True)
        df_numeric = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').dropna(axis=1, how='all')
        eeg_data = np.nan_to_num(df_numeric.values.T)

        filtered_data = np.array([bandpass(chan, 1, 40, fs) for chan in eeg_data])
        denoised_data = np.array([wavelet_denoise(chan) for chan in filtered_data])

        ica = FastICA(n_components=min(denoised_data.shape), random_state=42)
        sources = ica.fit_transform(denoised_data.T)
        kurt_vals = kurtosis(sources)
        artifact_indices = [i for i, k in enumerate(kurt_vals) if k > 10]
        for idx in artifact_indices:
            sources[:, idx] = 0

        cleaned = ica.inverse_transform(sources).T
        cleaned_df = pd.DataFrame(cleaned.T, columns=df_numeric.columns)
        cleaned_df.insert(0, timestamp_col, timestamps[:len(cleaned_df)])
        cleaned_sheets[sheet_name] = cleaned_df

    # Merge sheets if multiple
    final_df = pd.concat(cleaned_sheets.values(), ignore_index=True)
    output_path = os.path.join(tempfile.gettempdir(), output_filename)
    final_df.to_csv(output_path, index=False)

    return output_path

# -----------------------
# Transfer Learning Function
# -----------------------
def perform_transfer(file_stream, output_filename, method):
    if not output_filename.lower().endswith('.csv'):
        output_filename = os.path.splitext(output_filename)[0] + '.csv'

    # Read CSV, keep all columns
    new_data = pd.read_csv(file_stream, encoding='utf-8', dtype=str)

    # Separate numeric columns for EEG processing
    numeric_cols = new_data.columns.drop('Time', errors='ignore')
    eeg_data_numeric = new_data[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    num_channels = eeg_data_numeric.shape[1]

    # Normalize and convert to tensor
    scaler = StandardScaler()
    new_data_scaled = scaler.fit_transform(eeg_data_numeric)
    X_raw = torch.tensor(new_data_scaled, dtype=torch.float32).unsqueeze(1).unsqueeze(2)

    # ----------------------- Models -----------------------
    class ConvAutoencoder(nn.Module):
        def __init__(self, input_channels):
            super(ConvAutoencoder, self).__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=(1,3), padding=(0,1)),
                nn.BatchNorm2d(8),
                nn.ReLU(),
                nn.Conv2d(8, 16, kernel_size=(1,3), padding=(0,1)),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=(1,3), padding=(0,1)),
                nn.BatchNorm2d(32),
                nn.ReLU()
            )
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(32, 16, kernel_size=(1,3), padding=(0,1)),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.ConvTranspose2d(16, 8, kernel_size=(1,3), padding=(0,1)),
                nn.BatchNorm2d(8),
                nn.ReLU(),
                nn.ConvTranspose2d(8, 1, kernel_size=(1,3), padding=(0,1)),
                nn.Sigmoid()
            )
        def forward(self, x):
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
            return decoded, encoded

    def create_EEGNet(input_channels):
        class EEGNet(nn.Module):
            def __init__(self):
                super(EEGNet, self).__init__()
                self.feature_extractor = nn.Sequential(
                    nn.Conv2d(input_channels, 8, kernel_size=(1,3), padding=(0,1)),
                    nn.BatchNorm2d(8),
                    nn.ReLU(),
                    nn.Conv2d(8, 16, kernel_size=(1,3), padding=(0,1)),
                    nn.BatchNorm2d(16),
                    nn.ReLU(),
                    nn.Conv2d(16, 32, kernel_size=(1,3), padding=(0,1)),
                    nn.BatchNorm2d(32),
                    nn.ReLU()
                )
            def forward(self, x):
                return self.feature_extractor(x)
        return EEGNet()

    def create_DeepConvNet(input_channels):
        class DeepConvNet(nn.Module):
            def __init__(self):
                super(DeepConvNet, self).__init__()
                self.feature_extractor = nn.Sequential(
                    nn.Conv2d(input_channels, 8, kernel_size=(1,3), padding=(0,1)),
                    nn.BatchNorm2d(8),
                    nn.ReLU(),
                    nn.Conv2d(8, 16, kernel_size=(1,3), padding=(0,1)),
                    nn.BatchNorm2d(16),
                    nn.ReLU(),
                    nn.Conv2d(16, 32, kernel_size=(1,3), padding=(0,1)),
                    nn.BatchNorm2d(32),
                    nn.ReLU()
                )
            def forward(self, x):
                return self.feature_extractor(x)
        return DeepConvNet()

    # Load pretrained models
    base_path = os.path.join(os.path.dirname(__file__), "saved_models")
    autoencoder = ConvAutoencoder(num_channels)
    autoencoder.load_state_dict(torch.load(os.path.join(base_path, "conv_autoencoder.pth"), map_location='cpu'))
    autoencoder.eval()

    if method == "raw":
        eegnet = create_EEGNet(input_channels=1)
        deepconvnet = create_DeepConvNet(input_channels=1)
        eegnet.load_state_dict(torch.load(os.path.join(base_path, "eegnet.pth"), map_location='cpu'), strict=False)
        deepconvnet.load_state_dict(torch.load(os.path.join(base_path, "deepconvnet.pth"), map_location='cpu'), strict=False)
    else:  # encoded
        eegnet = create_EEGNet(input_channels=32)
        deepconvnet = create_DeepConvNet(input_channels=32)

    eegnet.eval()
    deepconvnet.eval()
    reduce_layer = nn.Linear(32 * 1 * num_channels, num_channels)
    reduce_layer.eval()

    # Transform EEG
    with torch.no_grad():
        _, encoded_auto = autoencoder(X_raw)
        if method == "raw":
            eeg_features = eegnet(X_raw).view(X_raw.size(0), -1)
            deep_features = deepconvnet(X_raw).view(X_raw.size(0), -1)
        else:
            eeg_features = eegnet(encoded_auto).view(encoded_auto.size(0), -1)
            deep_features = deepconvnet(encoded_auto).view(encoded_auto.size(0), -1)

        encoded_flat = encoded_auto.view(encoded_auto.size(0), -1)
        auto_reduced = reduce_layer(encoded_flat)
        eeg_reduced = reduce_layer(eeg_features)
        deep_reduced = reduce_layer(deep_features)
        final_active = (auto_reduced + eeg_reduced + deep_reduced) / 3.0

    # Rebuild DataFrame preserving columns
    final_df = pd.DataFrame(final_active.numpy(), columns=numeric_cols)
    if 'Time' in new_data.columns:
        final_df.insert(0, 'Time', new_data['Time'].values)

    output_path = os.path.join(tempfile.gettempdir(), output_filename)
    final_df.to_csv(output_path, index=False)
    return output_path

# -----------------------
# Flask Routes
# -----------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload/preprocess', methods=['POST'])
def upload_preprocess():
    try:
        file = request.files['eeg_file']
        filename = request.form.get('filename', 'cleaned_eeg.csv')
        output_path = preprocess(file, filename)
        return render_template('success.html', download_link=url_for('download_file', path=os.path.basename(output_path)))
    except Exception as e:
        return f"Error: {e}", 500

@app.route('/upload/transfer', methods=['POST'])
def upload_transfer():
    try:
        file = request.files['eeg_file']
        filename = request.form.get('filename', 'final_active_eeg.csv')
        method = request.form.get('method', 'encoded')
        output_path = perform_transfer(file, filename, method)
        return render_template('success.html', download_link=url_for('download_file', path=os.path.basename(output_path)))
    except Exception as e:
        return f"Error: {e}", 500

@app.route('/download/<path:path>')
def download_file(path):
    full_path = os.path.join(tempfile.gettempdir(), path)
    return send_file(full_path, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
