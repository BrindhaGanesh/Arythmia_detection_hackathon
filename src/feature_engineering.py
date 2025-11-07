"""
Shared feature engineering utilities for PPG arrhythmia ML models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from scipy.signal import welch
from tqdm import tqdm


def extract_features(signal_data: np.ndarray) -> pd.DataFrame:
    """
    Extract the same comprehensive feature set used during training.

    Parameters
    ----------
    signal_data : np.ndarray
        Array of shape (n_samples, n_timesteps) containing PPG signals.

    Returns
    -------
    pd.DataFrame
        Feature matrix with deterministic column order.
    """
    features = []

    for sig in tqdm(signal_data, desc="Extracting features"):
        feat_dict = {}

        # ===== TIME-DOMAIN FEATURES =====
        feat_dict['mean'] = np.mean(sig)
        feat_dict['std'] = np.std(sig)
        feat_dict['median'] = np.median(sig)
        feat_dict['min'] = np.min(sig)
        feat_dict['max'] = np.max(sig)
        feat_dict['range'] = feat_dict['max'] - feat_dict['min']
        feat_dict['iqr'] = np.percentile(sig, 75) - np.percentile(sig, 25)
        feat_dict['skewness'] = stats.skew(sig)
        feat_dict['kurtosis'] = stats.kurtosis(sig)

        # Percentiles
        for p in [10, 25, 50, 75, 90]:
            feat_dict[f'percentile_{p}'] = np.percentile(sig, p)

        # Signal energy
        feat_dict['energy'] = np.sum(sig ** 2)
        feat_dict['rms'] = np.sqrt(np.mean(sig ** 2))

        # Zero-crossing rate
        feat_dict['zero_crossings'] = np.sum(np.diff(np.sign(sig)) != 0)

        # ===== PEAK DETECTION (Heart Rate Variability) =====
        peaks, _ = signal.find_peaks(sig, distance=50, prominence=0.1)

        if len(peaks) > 1:
            peak_intervals = np.diff(peaks)
            feat_dict['n_peaks'] = len(peaks)
            feat_dict['mean_peak_interval'] = np.mean(peak_intervals)
            feat_dict['std_peak_interval'] = np.std(peak_intervals)
            feat_dict['peak_interval_cv'] = (
                feat_dict['std_peak_interval'] / (feat_dict['mean_peak_interval'] + 1e-8)
            )

            feat_dict['rmssd'] = np.sqrt(np.mean(np.diff(peak_intervals) ** 2))
            feat_dict['sdnn'] = np.std(peak_intervals)

            nn50 = np.sum(np.abs(np.diff(peak_intervals)) > 5)
            feat_dict['pnn50'] = (
                nn50 / (len(peak_intervals) - 1) if len(peak_intervals) > 1 else 0
            )

            feat_dict['estimated_hr'] = len(peaks) * 6  # beats per 10s * 6 = bpm
        else:
            feat_dict['n_peaks'] = 0
            feat_dict['mean_peak_interval'] = 0
            feat_dict['std_peak_interval'] = 0
            feat_dict['peak_interval_cv'] = 0
            feat_dict['rmssd'] = 0
            feat_dict['sdnn'] = 0
            feat_dict['pnn50'] = 0
            feat_dict['estimated_hr'] = 0

        # ===== FREQUENCY-DOMAIN FEATURES (FFT) =====
        sig_detrended = sig - np.mean(sig)

        fft_vals = np.abs(fft(sig_detrended))
        freqs = fftfreq(len(sig_detrended), d=1 / 100)  # 100 Hz sampling rate

        fft_vals = fft_vals[:len(fft_vals) // 2]
        freqs = freqs[:len(freqs) // 2]

        feat_dict['dominant_freq'] = freqs[np.argmax(fft_vals)] if len(fft_vals) > 0 else 0

        vlf_band = (freqs >= 0.003) & (freqs < 0.04)
        lf_band = (freqs >= 0.04) & (freqs < 0.15)
        hf_band = (freqs >= 0.15) & (freqs < 0.4)

        feat_dict['vlf_power'] = np.sum(fft_vals[vlf_band] ** 2)
        feat_dict['lf_power'] = np.sum(fft_vals[lf_band] ** 2)
        feat_dict['hf_power'] = np.sum(fft_vals[hf_band] ** 2)
        feat_dict['lf_hf_ratio'] = feat_dict['lf_power'] / (feat_dict['hf_power'] + 1e-8)
        feat_dict['total_power'] = np.sum(fft_vals ** 2)

        psd = fft_vals ** 2
        psd_norm = psd / (np.sum(psd) + 1e-8)
        feat_dict['spectral_entropy'] = -np.sum(psd_norm * np.log2(psd_norm + 1e-8))

        # Welch PSD feature
        freqs_welch, psd_welch = welch(sig_detrended, fs=100, nperseg=256)
        feat_dict['welch_peak_freq'] = (
            freqs_welch[np.argmax(psd_welch)] if len(psd_welch) > 0 else 0
        )

        # ===== DERIVATIVE FEATURES =====
        first_diff = np.diff(sig)
        second_diff = np.diff(first_diff)

        feat_dict['first_diff_mean'] = np.mean(np.abs(first_diff))
        feat_dict['first_diff_std'] = np.std(first_diff)
        feat_dict['second_diff_mean'] = np.mean(np.abs(second_diff))
        feat_dict['second_diff_std'] = np.std(second_diff)

        features.append(feat_dict)

    return pd.DataFrame(features)
