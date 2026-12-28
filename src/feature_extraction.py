"""Audio feature extraction functions used by the project notebooks.

Feature-set definitions:

V1: basic spectral/audio features
V2: V1 plus mean MFCCs
V3: V2 plus rhythm features
V4: V3 plus three-second windowed frequency-band statistics
V5: epsilon-complexity features only
V6: V4 plus V5
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from .complexity import extract_complexML20_c_features


BANDS = {
    "sub_bass": (20, 60),
    "bass": (60, 250),
    "low_mid": (250, 500),
    "mid": (500, 2000),
    "upper_mid": (2000, 4000),
    "presence": (4000, 6000),
    "high": (6000, 20000),
}


def _load_audio(audio_path: str | Path) -> tuple[np.ndarray, int]:
    return librosa.load(audio_path, sr=None, mono=True)


def _basic_features(y: np.ndarray, sr: int) -> dict[str, float]:
    features = {
        "rms": float(np.mean(librosa.feature.rms(y=y))),
        "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(y))),
        "spectral_centroid": float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
        "spectral_bandwidth": float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))),
        "spectral_rolloff": float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))),
    }

    fft_values = np.fft.rfft(y)
    frequencies = np.fft.rfftfreq(len(y), d=1 / sr)
    power = np.abs(fft_values) ** 2
    band_power = {
        name: np.sum(power[(frequencies >= low) & (frequencies < high)])
        for name, (low, high) in BANDS.items()
    }
    total_power = sum(band_power.values())
    for name, value in band_power.items():
        features[f"{name}_power"] = float(value / total_power) if total_power else 0.0
    return features


def _add_mfcc_features(features: dict[str, float], y: np.ndarray, sr: int) -> None:
    mfcc_means = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1)
    for index, value in enumerate(mfcc_means, start=1):
        features[f"mfcc_{index}_mean"] = float(value)


def _add_rhythm_features(features: dict[str, float], y: np.ndarray, sr: int) -> None:
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    beat_strength = np.mean(onset_env[beat_frames]) if len(beat_frames) else 0.0
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    beat_intervals = np.diff(beat_times)
    features["tempo"] = float(np.asarray(tempo).squeeze())
    features["beat_strength_mean"] = float(beat_strength)
    features["beat_interval_std"] = float(np.std(beat_intervals)) if len(beat_intervals) else 0.0


def _add_windowed_band_features(
    features: dict[str, float], y: np.ndarray, sr: int, window_seconds: int = 3
) -> None:
    window_size = int(window_seconds * sr)
    window_band_power = {name: [] for name in BANDS}

    for start in range(0, len(y), window_size):
        y_window = y[start : start + window_size]
        if len(y_window) < window_size:
            continue
        fft_values = np.fft.rfft(y_window)
        frequencies = np.fft.rfftfreq(len(y_window), d=1 / sr)
        power = np.abs(fft_values) ** 2
        band_power = {
            name: np.sum(power[(frequencies >= low) & (frequencies < high)])
            for name, (low, high) in BANDS.items()
        }
        total_power = sum(band_power.values())
        if total_power:
            for name, value in band_power.items():
                window_band_power[name].append(value / total_power)

    for name, values in window_band_power.items():
        features[f"{name}_power_mean"] = float(np.mean(values)) if values else 0.0
        features[f"{name}_power_std"] = float(np.std(values)) if values else 0.0


def extract_features_v1(audio_path: str | Path) -> dict[str, float]:
    """Extract basic audio and spectral-band features."""
    y, sr = _load_audio(audio_path)
    return _basic_features(y, sr)


def extract_features_v2(audio_path: str | Path) -> dict[str, float]:
    """Extract V1 features plus mean MFCCs."""
    y, sr = _load_audio(audio_path)
    features = _basic_features(y, sr)
    _add_mfcc_features(features, y, sr)
    return features


def extract_features_v3(audio_path: str | Path) -> dict[str, float]:
    """Extract V2 features plus tempo and beat-strength features."""
    y, sr = _load_audio(audio_path)
    features = _basic_features(y, sr)
    _add_mfcc_features(features, y, sr)
    _add_rhythm_features(features, y, sr)
    return features


def extract_features_v4(audio_path: str | Path) -> dict[str, float]:
    """Extract V3 features plus three-second windowed band statistics."""
    y, sr = _load_audio(audio_path)
    features = _basic_features(y, sr)
    _add_mfcc_features(features, y, sr)
    _add_rhythm_features(features, y, sr)
    _add_windowed_band_features(features, y, sr)
    return features


def extract_features_v5(audio_path: str | Path) -> dict[str, float]:
    """Extract epsilon-complexity features from the signal and differences."""
    y, sr = _load_audio(audio_path)
    signals = {
        "original": y,
        "first_diff": np.diff(y),
        "second_diff": np.diff(y, n=2),
    }
    features = {}
    for label, signal in signals.items():
        complexity = extract_complexML20_c_features(
            signal,
            sr=sr,
            complexity_sr=500,
        )
        features[f"complexity_{label}_a"] = complexity["complexML20_a_mean"]
        features[f"complexity_{label}_b"] = complexity["complexML20_b_mean"]
    return features


def extract_features_v6(audio_path: str | Path) -> dict[str, float]:
    """Extract the combined V4 windowed and V5 complexity features."""
    features = extract_features_v4(audio_path)
    features.update(extract_features_v5(audio_path))
    return features

def extract_entropy_features(audio_path):
    y, sr = _load_audio(audio_path)

    stft = librosa.stft(
        y,
        n_fft=2048,
        hop_length=512
    )

    power = np.abs(stft) ** 2

    probabilities = power / (
        power.sum(axis = 0, keepdims=True) + 1e-12
    )

    probabilities = np.clip(probabilities, 1e-12, 1.0)
    n_bins = power.shape[0]
    normalizer = np.log2(n_bins)

    # Hartley entropy, alpha = 0
    support = np.sum(probabilities > 1e-8, axis=0)
    hartley = np.log2(np.maximum(support,1))

    # Shannon entropy, alpha = 1
    shannon = -np.sum(
        probabilities * np.log2(probabilities + 1e-12),
        axis = 0
    )

    # Collision Entropy, alpha = 2
    collision = -np.log2(
        np.sum(probabilities ** 2, axis = 0)
    )

    # Min entropy, alpha = infinity
    min_entropy = -np.log2(
        np.max(probabilities, axis = 0)
    )

    return {
        "spectral_entropy_hartley_mean": float(np.mean(hartley / normalizer)),
        "spectral_entropy_hartley_std": float(np.std(hartley / normalizer)),
        "spectral_entropy_shannon_mean": float(np.mean(shannon / normalizer)),
        "spectral_entropy_shannon_std": float(np.std(shannon / normalizer)),
        "spectral_entropy_collision_mean": float(np.mean(collision / normalizer)),
        "spectral_entropy_collision_std": float(np.std(collision / normalizer)),
        "spectral_entropy_min_mean": float(np.mean(min_entropy / normalizer)),
        "spectral_entropy_min_std": float(np.std(min_entropy / normalizer)),
    }


# Backwards-compatible descriptive aliases used during the notebook cleanup.
extract_windowed_features_v4 = extract_features_v4
extract_complexity_features_v5 = extract_features_v5
extract_windowed_features_v4_medium = extract_features_v4
