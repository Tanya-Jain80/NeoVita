import numpy as np
import librosa

SAMPLE_RATE = 22050
TARGET_SECONDS = 4
N_MFCC = 40
TARGET_FRAMES = 174

def prepare_waveform(audio, sample_rate=SAMPLE_RATE):
    """Convert to mono float32, resample, and pad/truncate to four seconds."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        # soundfile commonly returns samples x channels
        audio = audio.mean(axis=1) if audio.shape[1] <= 8 else audio.mean(axis=0)
    audio = np.nan_to_num(audio)
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    target_length = SAMPLE_RATE * TARGET_SECONDS
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]
    return audio.astype(np.float32)

def extract_mfcc(audio, sample_rate=SAMPLE_RATE):
    audio = prepare_waveform(audio, sample_rate)
    mfcc = librosa.feature.mfcc(
        y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=2048, hop_length=512
    )
    if mfcc.shape[1] < TARGET_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, TARGET_FRAMES - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :TARGET_FRAMES]
    return mfcc.astype(np.float32)
