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
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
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
from pathlib import Path
import os
import numpy as np
from PIL import Image


def save_image(image, subject_id, images_dir=IMAGES_DIR):
    """
    Saves a normalized STFT image without resizing.

    Images are stored at their original resolution.
    Resizing should be performed during CNN training.

    Returns
    -------
    image_path : str
        Relative path for metadata.csv.
    """

    os.makedirs(images_dir, exist_ok=True)

    out_path = Path(images_dir) / f"{subject_id}.png"

    # Convert to float
    image = image.astype(np.float32)

    # Normalize to [0, 1]
    image -= image.min()
    image /= (image.max() + 1e-8)

    # Convert to uint8
    image = (255 * image).astype(np.uint8)

    # Save image without resizing
    img = Image.fromarray(image)
    img.save(out_path, optimize=True)

    return str(Path("images") / f"{subject_id}.png")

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

def update_metadata(subject_id, age, image_path, metadata_path=METADATA_PATH):
    """Appends a single row to metadata.csv, creating it (with header) if needed."""
    os.makedirs(os.path.dirname(metadata_path) or ".", exist_ok=True)
    file_exists = os.path.isfile(metadata_path)

    with open(metadata_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["subject_id", "age", "image_path"])
        writer.writerow([subject_id, age, image_path])

# ----- cell -----
def build_subject_image(
    file_path,
    common_channels,
    rep_type=REPRESENTATION_TYPE,
    fs=FS
):
    """
    Generates a subject image using only the predefined common EEG channels.

    Parameters
    ----------
    file_path : str or Path
        Path to the patient's CSV file.

    common_channels : list
        List of EEG channels present in every patient.

    rep_type : str
        Image representation type (STFT, Mel Spectrogram, Wavelet, etc.).

    fs : int
        Sampling frequency.

    Returns
    -------
    np.ndarray or None
        Stacked image representation.
    """

    df = pd.read_csv(
        str(file_path),
        sep=",",
        skiprows=1
    )

    df.columns = [
        str(c).strip()
        for c in df.columns
    ]

    channel_images = {}
    for channel in common_channels:

        # This should rarely happen since these are common channels,
        # but it makes the code robust.
        if channel not in df.columns:
            continue
        try:
            signal, working_fs = preprocess_signal(
                df[channel].values,
                fs=fs
            )
            image = generate_representation(
                signal,
                working_fs,
                rep_type
            )
            if image is not None:
                channel_images[channel] = image

        except Exception as e:
            print(
                f"ERROR in channel {channel}: {e}"
            )
    if len(channel_images) == 0:
        return None
    return stack_channel_images(channel_images)

# ----- cell -----
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm


def run_representation_pipeline(
    data_dir,
    filtered_patients_path=filtered_patients_file,
    images_dir=IMAGES_DIR,
    metadata_path=METADATA_PATH,
    rep_type=REPRESENTATION_TYPE,
    common_channels_path=common_channels_file,
):
    """
    Generates image representations using the patients listed in the
    final filtered configuration and the selected common EEG channels.
    """

    # ---------------------------------------------------------
    # Load common channels
    # ---------------------------------------------------------
    common_channels = np.load(
        common_channels_path,
        allow_pickle=True
    ).tolist()

    # ---------------------------------------------------------
    # Load filtered patients
    # ---------------------------------------------------------
    filtered_patients = set(
        pd.read_csv(filtered_patients_path)["Patient"].astype(str)
    )

    # ---------------------------------------------------------
    # Search only the selected files
    # ---------------------------------------------------------
    files = sorted(
        file
        for file in Path(data_dir).rglob("*.csv")
        if file.stem in filtered_patients and (not os.environ.get("ONLY_IDS") or file.stem in os.environ["ONLY_IDS"].split(","))
    )

    print(f"Processing {len(files)} files...")
    print(f"Using {len(common_channels)} common channels.")

    processed = 0

    # ---------------------------------------------------------
    # Generate representations
    # ---------------------------------------------------------
    for file_path in tqdm(
        files,
        desc="Generating representations"
    ):

        subject_id = file_path.stem

        try:

            # Read patient's age (for metadata only)
            age = read_age_from_csv(file_path)

            # Generate representation
            image = build_subject_image(
                file_path=file_path,
                common_channels=common_channels,
                rep_type=rep_type
            )

            if image is None:
                print(f"WARNING: No image generated for {subject_id}")
                continue

            # Save image
            image_path = save_image(
                image=image,
                subject_id=subject_id,
                images_dir=images_dir
            )

            # Save metadata
            update_metadata(
                subject_id=subject_id,
                age=age,
                image_path=image_path,
                metadata_path=metadata_path
            )

            processed += 1

        except Exception as e:
            print(f"ERROR processing {file_path}: {e}")

    print("\nFinished.")
    print(f"Patients processed: {processed}")
    print(f"Images saved to: {images_dir}")
    print(f"Metadata saved to: {metadata_path}")

# ----- cell -----
if __name__ == "__main__":
    ERROR_PATH = "D:\\Paper_Age_DATA\\data\\data_eeg_age_v1\\testing_errors"
    # run_representation_pipeline(ERROR_PATH)
    run_representation_pipeline(INPUT_PATH)
    run_representation_pipeline(EVAL_PATH)
