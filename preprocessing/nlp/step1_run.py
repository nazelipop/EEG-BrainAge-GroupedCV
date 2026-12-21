import os, matplotlib
matplotlib.use("Agg")
import sys

#!{sys.executable} -m pip install numpy pandas scipy tqdm matplotlib librosa PyWavelets

# ----- cell -----
import os
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from tqdm import tqdm

# numpy>=2.0 renamed np.trapz to np.trapezoid; provide a compatibility alias
if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz

print("Libraries loaded successfully!")

# ----- cell -----
# PATHS
INPUT_PATH = r"C:\Users\Nazeli\EEG_work\archive\data_eeg_age_v1\data2kaggle\train"
EVAL_PATH = r"C:\Users\Nazeli\EEG_work\archive\data_eeg_age_v1\data2kaggle\eval"
common_channels_file = r"C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\preprocessing\channel_analysis\channel_filtering_results\common_channels.npy"
filtered_patients_file = r"C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\preprocessing\channel_analysis\FINAL_FILTERED_CONFIGURATION.csv"

# ----- cell -----
TARGET_SIZE = (224, 224)  # target size for the output images (height, width)

# --------------------------- ACQUISITION --------------------------
FS = 256                 # native sampling rate of the dataset (Hz)
TARGET_FS = 250          # resample target, following Wilkinson et al. (2024) -> 250 Hz
DO_RESAMPLE = True       # set False if FS already equals TARGET_FS

# ----------------------------- FILTER ------------------------------
LOWCUT = 1.0             # Hz, high-pass cutoff (paper: 1 Hz)
HIGHCUT = 100.0          # Hz, low-pass cutoff (paper: 100 Hz)
FILTER_ORDER = 4

# --------------------------- SEGMENTATION ---------------------------
WINDOW_SEC = 2           # 2-second segments, as in the paper
OVERLAP = 0.0            # non-overlapping 2 s windows

# ------------------------ IMAGE REPRESENTATION -----------------------
# One of: "stft", "mel_spectrogram", "wavelet"
REPRESENTATION_TYPE = "mel_spectrogram"

N_MEL_BANDS = 64         # used when REPRESENTATION_TYPE == "mel_spectrogram"
N_WAVELET_SCALES = 64    # used when REPRESENTATION_TYPE == "wavelet"
WAVELET_NAME = "morl"    # used when REPRESENTATION_TYPE == "wavelet"

# ----------------------------- OUTPUT --------------------------------
OUTPUT_DIR = "representation"
SEQUENCES_DIR = os.path.join(OUTPUT_DIR, "sequences")
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.csv")

# ----- cell -----
def clean_signal(x):
    """
    Cleans a raw EEG channel:
      - Converts to numeric (invalid entries -> NaN)
      - Replaces +/- inf with NaN
      - Interpolates missing values, then fills any remaining edges
    """
    x = pd.Series(x)
    x = pd.to_numeric(x, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.interpolate(limit_direction="both")
    x = x.bfill().ffill()
    return x.values.astype(np.float64)

# ----- cell -----
def butter_bandpass(lowcut, highcut, fs, order=4):
    """Computes Butterworth bandpass filter coefficients (b, a)."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def apply_bandpass(signal, lowcut, highcut, fs, order=4):
    """Applies a zero-phase Butterworth bandpass filter to the signal."""
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, signal)

# ----- cell -----
from scipy.signal import resample_poly
from math import gcd


def resample_signal(signal, fs_in, fs_out):
    """
    Resamples a 1D signal from fs_in to fs_out using polyphase filtering.
    Returns the resampled signal (does not modify fs_in/fs_out globals).
    """
    if fs_in == fs_out:
        return signal
    g = gcd(int(fs_in), int(fs_out))
    up = int(fs_out // g)
    down = int(fs_in // g)
    return resample_poly(signal, up, down)

# ----- cell -----
def segment_signal(signal, fs, window_sec, overlap=0.0):
    """
    Splits a 1D signal into (optionally overlapping) fixed-length segments,
    detrending (mean-removal) each segment individually.

    Returns:
        list of 1D numpy arrays, each of length int(window_sec * fs)
    """
    window_size = int(window_sec * fs)
    step = max(1, int(window_size * (1 - overlap)))

    segments = []
    for start in range(0, len(signal) - window_size + 1, step):
        end = start + window_size
        seg = signal[start:end]
        seg = seg - np.mean(seg)   # detrend to the signal mean
        segments.append(seg)

    return segments

# ----- cell -----
def preprocess_signal(signal, fs=FS):
    """
    Clean -> bandpass filter -> (resample) a single raw EEG channel.

    Returns:
        signal    : preprocessed 1D numpy array
        working_fs: the sampling rate of the returned signal (== TARGET_FS if resampled)
    """
    signal = clean_signal(signal)
    signal = apply_bandpass(signal, LOWCUT, HIGHCUT, fs, FILTER_ORDER)

    working_fs = fs
    if DO_RESAMPLE and fs != TARGET_FS:
        signal = resample_signal(signal, fs, TARGET_FS)
        working_fs = TARGET_FS

    return signal, working_fs

# ----- cell -----
def generate_representation(signal, fs, rep_type=REPRESENTATION_TYPE):
    """
    Builds a 2D time-frequency image for a single preprocessed channel.

    Returns:
        image : 2D numpy array, shape (freq_bins, n_segments), or None if no
                 segments could be generated (e.g. signal shorter than one window).
    """
    segments = segment_signal(signal, fs, WINDOW_SEC, OVERLAP)
    if len(segments) == 0:
        return None

    columns = []

    if rep_type == "stft":
        window = np.hanning(len(segments[0]))
        for seg in segments:
            spectrum = np.fft.rfft(seg * window)
            power = np.abs(spectrum) ** 2
            power_db = 10 * np.log10(power + 1e-12)
            columns.append(power_db)

    elif rep_type == "mel_spectrogram":
        import librosa

        n_fft = len(segments[0])
        for seg in segments:
            mel = librosa.feature.melspectrogram(
                y=seg.astype(np.float32),
                sr=fs,
                n_fft=n_fft,
                hop_length=n_fft,
                n_mels=N_MEL_BANDS,
                fmax=fs / 2,
            )
            mel_db = librosa.power_to_db(mel[:, 0], ref=np.max)
            columns.append(mel_db)

    elif rep_type == "wavelet":
        import pywt

        scales = np.arange(1, N_WAVELET_SCALES + 1)
        for seg in segments:
            coeffs, _ = pywt.cwt(seg, scales, WAVELET_NAME, sampling_period=1.0 / fs)
            power = np.mean(np.abs(coeffs) ** 2, axis=1)
            power_db = 10 * np.log10(power + 1e-12)
            columns.append(power_db)

    else:
        raise ValueError(f"Unknown REPRESENTATION_TYPE: {rep_type!r}")

    image = np.vstack(columns).T  # (freq/scale bins, n_segments)
    return image

# ----- cell -----
def stack_channel_images(channel_images, n_cols=None, pad=0):
    """
    Combines multiple single-channel time-frequency images into one composite
    image (grid layout), one composite image per subject.

    Args:
        channel_images: dict of {channel_name: 2D numpy array}
        n_cols: number of grid columns (default: ceil(sqrt(n_channels)))
        pad: number of blank pixels between tiles

    Returns:
        2D numpy array (the composite image)
    """
    names = sorted(channel_images.keys())
    imgs = [channel_images[n] for n in names]

    max_rows = max(im.shape[0] for im in imgs)
    max_cols = max(im.shape[1] for im in imgs)

    padded = []
    for im in imgs:
        tile = np.full((max_rows, max_cols), np.nan)
        tile[: im.shape[0], : im.shape[1]] = im
        padded.append(tile)

    n = len(padded)
    if n_cols is None:
        n_cols = int(np.ceil(np.sqrt(n)))
    n_rows = int(np.ceil(n / n_cols))

    grid_h = n_rows * (max_rows + pad) - pad
    grid_w = n_cols * (max_cols + pad) - pad
    composite = np.full((grid_h, grid_w), np.nan)

    for idx, tile in enumerate(padded):
        r, c = divmod(idx, n_cols)
        row_start = r * (max_rows + pad)
        col_start = c * (max_cols + pad)
        composite[row_start : row_start + max_rows, col_start : col_start + max_cols] = tile

    # Fill the padding gaps (NaN) with the image's own minimum value for display
    finite_vals = composite[np.isfinite(composite)]
    fill_value = finite_vals.min() if finite_vals.size else 0.0
    composite = np.nan_to_num(composite, nan=fill_value)

    return composite

# ----- cell -----
def read_age_from_csv(file_path):
    """
    Reads the age stored in the first line of the EEG CSV.

    Supported formats:
        34
        # Age = 34
    """
    with open(file_path, "r") as f:
        first_line = f.readline().strip()

    try:
        if "=" in first_line:
            return float(first_line.split("=")[-1].strip())
        else:
            return float(first_line)
    except Exception:
        raise ValueError(
            f"Could not extract age from {file_path}.\n"
            f"First line: {first_line}"
        )

# ----- cell -----
import os
import csv


def update_metadata(
    subject_id,
    age,
    sequence_path,
    num_segments,
    metadata_path=METADATA_PATH
):
    """
    Appends one subject to the metadata CSV.

    Columns
    -------
    subject_id
    age
    sequence_path
    num_segments
    """

    os.makedirs(
        os.path.dirname(metadata_path) or ".",
        exist_ok=True
    )

    file_exists = os.path.isfile(metadata_path)

    with open(
        metadata_path,
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        if not file_exists:

            writer.writerow(
                [
                    "subject_id",
                    "age",
                    "sequence_path",
                    "num_segments"
                ]
            )

        writer.writerow(
            [
                subject_id,
                age,
                sequence_path,
                num_segments
            ]
        )

# ----- cell -----
import numpy as np
from scipy.stats import skew, kurtosis


def extract_segment_features(segment, fs):
    """
    Extracts a feature vector from one EEG segment.

    Parameters
    ----------
    segment : np.ndarray
        One preprocessed EEG segment.

    fs : int
        Sampling frequency (kept for compatibility).

    Returns
    -------
    np.ndarray
        Feature vector describing the segment.
    """

    segment = np.asarray(segment, dtype=np.float32)

    mean = np.mean(segment)
    std = np.std(segment)
    var = np.var(segment)

    maximum = np.max(segment)
    minimum = np.min(segment)
    peak_to_peak = np.ptp(segment)

    rms = np.sqrt(np.mean(segment ** 2))
    energy = np.sum(segment ** 2)
    line_length = np.sum(np.abs(np.diff(segment)))
    zero_crossings = np.sum(np.diff(np.signbit(segment)))

    # ---------------------------------------------
    # Higher-order statistics
    # Avoid NaNs for constant segments
    # ---------------------------------------------
    if std < 1e-12:
        skewness = 0.0
        kurt = 0.0
    else:
        skewness = skew(segment, bias=False)
        kurt = kurtosis(segment, fisher=True, bias=False)

        # Extra safety
        if not np.isfinite(skewness):
            skewness = 0.0

        if not np.isfinite(kurt):
            kurt = 0.0

    features = np.array([
        mean,
        std,
        var,
        maximum,
        minimum,
        peak_to_peak,
        rms,
        energy,
        line_length,
        zero_crossings,
        skewness,
        kurt
    ], dtype=np.float32)

    return features

# ----- cell -----
import numpy as np
from scipy.stats import skew, kurtosis

'''
def extract_segment_features(segment, fs):
    """
    Extract one feature vector from an EEG segment.
    Debug version.
    """

    segment = np.asarray(segment, dtype=np.float32)

    feature_names = [
        "mean",
        "std",
        "variance",
        "max",
        "min",
        "peak_to_peak",
        "rms",
        "energy",
        "line_length",
        "zero_crossings",
        "skewness",
        "kurtosis"
    ]

    rms = np.sqrt(np.mean(segment ** 2))

    energy = np.sum(segment ** 2)

    line_length = np.sum(np.abs(np.diff(segment)))

    zero_crossings = np.sum(
        np.diff(np.signbit(segment))
    )

    features = np.array([

        np.mean(segment),

        np.std(segment),

        np.var(segment),

        np.max(segment),

        np.min(segment),

        np.ptp(segment),

        rms,

        energy,

        line_length,

        zero_crossings,

        skew(segment),

        kurtosis(segment)

    ], dtype=np.float32)

    # -------------------------------------------------
    # DEBUG
    # -------------------------------------------------

    if np.isnan(features).any():

        print("\n" + "=" * 70)
        print("NaN DETECTED IN FEATURE VECTOR")
        print("=" * 70)

        print(f"Segment length : {len(segment)}")
        print(f"Segment std    : {np.std(segment)}")
        print(f"Segment min    : {segment.min()}")
        print(f"Segment max    : {segment.max()}")

        for name, value in zip(feature_names, features):

            print(f"{name:20}: {value}")

            if np.isnan(value):
                print(f"   >>> NaN produced by {name}")

        print("=" * 70)

    return features
    '''

# ----- cell -----
import numpy as np

'''
def generate_channel_tokens(
    signal,
    fs
):
    """
    Converts one EEG channel into a sequence of feature vectors.

    Returns
    -------
    np.ndarray

    Shape

        (num_segments,
         features_per_segment)
    """

    segments = segment_signal(
        signal,
        fs,
        WINDOW_SEC,
        OVERLAP
    )

    if len(segments) == 0:
        return None

    tokens = []

    for segment in segments:

        token = extract_segment_features(
            segment,
            fs
        )

        tokens.append(token)

    return np.asarray(tokens)
'''

# ----- cell -----
import numpy as np


def generate_channel_tokens(
    signal,
    fs
):

    segments = segment_signal(
        signal,
        fs,
        WINDOW_SEC,
        OVERLAP
    )

    if len(segments) == 0:
        return None

    print(f"Segments generated: {len(segments)}")

    tokens = []

    for i, segment in enumerate(segments):

        # ---------------------------------------
        # CHECK THE SEGMENT
        # ---------------------------------------

        if np.isnan(segment).any():
            print(f"\nNaNs BEFORE feature extraction")
            print(f"Segment {i}")

        if np.isinf(segment).any():
            print(f"\nInfs BEFORE feature extraction")
            print(f"Segment {i}")

        token = extract_segment_features(
            segment,
            fs
        )

        # ---------------------------------------
        # CHECK THE TOKEN
        # ---------------------------------------

        if np.isnan(token).any():

            print(f"\nNaNs AFTER feature extraction")
            print(f"Segment {i}")

            print(token)

        if np.isinf(token).any():

            print(f"\nInfs AFTER feature extraction")
            print(f"Segment {i}")

            print(token)

        tokens.append(token)

    tokens = np.asarray(
        tokens,
        dtype=np.float32
    )

    print("\nChannel summary")
    print("--------------------")
    print("Shape:", tokens.shape)
    print("NaNs :", np.isnan(tokens).sum())
    print("Infs :", np.isinf(tokens).sum())

    return tokens

# ----- cell -----
import numpy as np


def stack_channel_sequences(
    channel_sequences
):
    """
    Combines every channel sequence into one subject sequence.

    Returns

        (num_segments,
         channels × features)
    """

    channels = sorted(
        channel_sequences.keys()
    )

    sequences = [
        channel_sequences[ch]
        for ch in channels
    ]

    lengths = [
        s.shape[0]
        for s in sequences
    ]

    if len(set(lengths)) != 1:
        raise ValueError(
            f"Inconsistent sequence lengths: {lengths}"
        )

    return np.concatenate(
        sequences,
        axis=1
    )

# ----- cell -----
'''
def build_subject_sequence(
    file_path,
    common_channels,
    fs=FS
):
    """
    Generates a sequential representation for one subject using only the
    predefined common EEG channels.

    Pipeline
    --------
    CSV
        -> Channel selection
        -> Signal preprocessing
        -> Channel token generation
        -> Subject sequence construction

    Parameters
    ----------
    file_path : str or Path
        Path to the patient's CSV file.

    common_channels : list
        EEG channels retained after the harmonization stage.

    fs : int
        Original sampling frequency.

    Returns
    -------
    np.ndarray or None
        Subject sequence of shape:

            (num_segments, feature_dimension)

        or None if no valid sequence could be generated.
    """

    # ---------------------------------------------------------
    # Read EEG
    # ---------------------------------------------------------
    df = pd.read_csv(
        str(file_path),
        sep=",",
        skiprows=1
    )

    df.columns = [
        str(c).strip()
        for c in df.columns
    ]

    # ---------------------------------------------------------
    # Store token sequence of each channel
    # ---------------------------------------------------------
    channel_sequences = {}

    for channel in common_channels:

        # Should never happen, but keeps the pipeline robust
        if channel not in df.columns:
            continue

        try:

            # Shared preprocessing pipeline
            signal, working_fs = preprocess_signal(
                df[channel].values,
                fs=fs
            )

            # NLP representation
            sequence = generate_channel_tokens(
                signal=signal,
                fs=working_fs
            )

            if sequence is not None:
                channel_sequences[channel] = sequence

        except Exception as e:

            print(
                f"ERROR processing {channel}: {e}"
            )

    # ---------------------------------------------------------
    # No valid channels
    # ---------------------------------------------------------
    if len(channel_sequences) == 0:
        return None

    # ---------------------------------------------------------
    # Build subject sequence
    # ---------------------------------------------------------
    subject_sequence = stack_channel_sequences(
        channel_sequences
    )

    return subject_sequence
'''

# ----- cell -----
def build_subject_sequence(
    file_path,
    common_channels,
    fs=FS
):
    """
    Generates a sequential representation for one subject using only the
    predefined common EEG channels.
    """

    print("\n" + "=" * 80)
    print(f"SUBJECT: {Path(file_path).stem}")
    print("=" * 80)

    # ---------------------------------------------------------
    # Read EEG
    # ---------------------------------------------------------
    df = pd.read_csv(
        str(file_path),
        sep=",",
        skiprows=1
    )

    df.columns = [
        str(c).strip()
        for c in df.columns
    ]

    print(f"CSV loaded with shape: {df.shape}")

    # ---------------------------------------------------------
    # Store token sequence of each channel
    # ---------------------------------------------------------
    channel_sequences = {}

    for channel in common_channels:

        if channel not in df.columns:
            print(f"{channel} not found.")
            continue

        print("\n" + "-" * 70)
        print(f"CHANNEL: {channel}")
        print("-" * 70)

        try:

            # -------------------------------------------------
            # Raw signal
            # -------------------------------------------------
            raw_signal = df[channel].values

            print(f"Raw length : {len(raw_signal)}")
            print(f"Raw NaNs   : {np.isnan(raw_signal).sum()}")
            print(f"Raw Infs   : {np.isinf(raw_signal).sum()}")

            # -------------------------------------------------
            # Preprocess
            # -------------------------------------------------
            signal, working_fs = preprocess_signal(
                raw_signal,
                fs=fs
            )

            print("\nAfter preprocessing")

            print(f"Length     : {len(signal)}")
            print(f"Sampling   : {working_fs}")

            print(f"NaNs       : {np.isnan(signal).sum()}")
            print(f"Infs       : {np.isinf(signal).sum()}")

            print(f"Mean       : {np.mean(signal):.6f}")
            print(f"Std        : {np.std(signal):.6f}")
            print(f"Min        : {np.min(signal):.6f}")
            print(f"Max        : {np.max(signal):.6f}")

            print(f"Zeros      : {np.sum(signal == 0)}")

            # -------------------------------------------------
            # Generate channel sequence
            # -------------------------------------------------
            sequence = generate_channel_tokens(
                signal=signal,
                fs=working_fs
            )

            if sequence is None:

                print("No sequence generated.")
                continue

            print("\nGenerated sequence")

            print(f"Shape      : {sequence.shape}")
            print(f"NaNs       : {np.isnan(sequence).sum()}")
            print(f"Infs       : {np.isinf(sequence).sum()}")

            if np.isnan(sequence).any():
                print(">>> NaNs DETECTED <<<")

            if np.isinf(sequence).any():
                print(">>> Infs DETECTED <<<")

            channel_sequences[channel] = sequence

        except Exception as e:

            print("\nERROR")
            print(type(e).__name__)
            print(str(e))

    # ---------------------------------------------------------
    # No valid channels
    # ---------------------------------------------------------
    if len(channel_sequences) == 0:

        print("\nNo valid channels.")
        return None

    # ---------------------------------------------------------
    # Stack channels
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("STACKING CHANNELS")
    print("=" * 80)

    for ch, seq in channel_sequences.items():

        print(
            f"{ch:15} "
            f"Shape={seq.shape} "
            f"NaNs={np.isnan(seq).sum()} "
            f"Infs={np.isinf(seq).sum()}"
        )

    subject_sequence = stack_channel_sequences(
        channel_sequences
    )

    print("\nFINAL SUBJECT")

    print(f"Shape      : {subject_sequence.shape}")
    print(f"NaNs       : {np.isnan(subject_sequence).sum()}")
    print(f"Infs       : {np.isinf(subject_sequence).sum()}")

    print(f"Mean       : {np.nanmean(subject_sequence):.6f}")
    print(f"Std        : {np.nanstd(subject_sequence):.6f}")

    return subject_sequence

# ----- cell -----
import os
import numpy as np


def save_sequence(
    sequence,
    subject_id,
    sequences_dir
):
    """
    Saves one subject sequence as a NumPy array.
    """

    os.makedirs(
        sequences_dir,
        exist_ok=True
    )

    sequence_path = os.path.join(
        sequences_dir,
        f"{subject_id}.npy"
    )

    np.save(
        sequence_path,
        sequence
    )

    return sequence_path

# ----- cell -----
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm


def run_representation_pipeline(
    data_dir,
    filtered_patients_path=filtered_patients_file,
    sequences_dir=SEQUENCES_DIR,
    metadata_path=METADATA_PATH,
    common_channels_path=common_channels_file,
):
    """
    Generates NLP sequence representations using the patients listed in the
    final filtered configuration and the selected common EEG channels.
    """

    # ---------------------------------------------------------
    # Channels to ignore
    # ---------------------------------------------------------
    excluded_channels = {
        "BURSTS",
        "IBI",
        "SUPPR"
    }

    # ---------------------------------------------------------
    # Load common EEG channels
    # ---------------------------------------------------------
    common_channels = np.load(
        common_channels_path,
        allow_pickle=True
    ).tolist()

    common_channels = [
        ch for ch in common_channels
        if ch not in excluded_channels
    ]

    # ---------------------------------------------------------
    # Load filtered patients
    # ---------------------------------------------------------
    filtered_patients = set(
        pd.read_csv(
            filtered_patients_path
        )["Patient"].astype(str)
    )

    # ---------------------------------------------------------
    # Search only selected patients
    # ---------------------------------------------------------
    files = sorted(
        file
        for file in Path(data_dir).rglob("*.csv")
        if file.stem in filtered_patients and (not os.environ.get("ONLY_IDS") or file.stem in os.environ["ONLY_IDS"].split(","))
    )

    print(f"Processing {len(files)} patients...")
    print(f"Using {len(common_channels)} EEG channels.")

    processed = 0

    # ---------------------------------------------------------
    # Generate sequences
    # ---------------------------------------------------------
    for file_path in tqdm(
        files,
        desc="Generating sequences"
    ):

        subject_id = file_path.stem

        try:

            # Read age
            age = read_age_from_csv(file_path)

            # Generate subject sequence
            sequence = build_subject_sequence(
                file_path=file_path,
                common_channels=common_channels
            )

            if sequence is None:
                continue

            # Save sequence
            sequence_path = save_sequence(
                sequence=sequence,
                subject_id=subject_id,
                sequences_dir=sequences_dir
            )

            # Save metadata
            update_metadata(
                subject_id=subject_id,
                age=age,
                sequence_path=sequence_path,
                num_segments=sequence.shape[0],
                metadata_path=metadata_path
            )

            processed += 1

        except Exception as e:

            print(f"ERROR processing {subject_id}: {e}")

    print("\nFinished.")
    print(f"Patients processed : {processed}")
    print(f"Sequences saved to : {sequences_dir}")
    print(f"Metadata saved to  : {metadata_path}")

# ----- cell -----
if __name__ == "__main__":
    ERROR_PATH = "D:\\Paper_Age_DATA\\data\\data_eeg_age_v1\\testing_errors"
    #run_representation_pipeline(ERROR_PATH)
    run_representation_pipeline(INPUT_PATH)
    run_representation_pipeline(EVAL_PATH)
