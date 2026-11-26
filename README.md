# NeoVita — Real-Time Neonatal Cry-Based Distress Detection System

A cross-platform student research prototype for audio-only infant cry category classification using MFCC features and a custom PyTorch CNN (NeoVitaCNN). The approved project title is retained exactly.

> **Important:** This repository contains source code and reproducible setup/training scripts. It does not contain the dataset recordings or a pre-trained checkpoint. Run the dataset downloader and training script to create the local model. No accuracy is claimed until your own run produces its evaluation report.

## What the project includes

- Streamlit dashboard with overview, live microphone analysis, WAV upload, prediction history and model analytics.
- MFCC preprocessing: 22,050 Hz, four-second input, 40 coefficients.
- Custom three-block CNN (`NeoVitaCNN`) with five output classes.
- Dataset downloader for the cleaned five-label WAV subset derived from the original Donate-a-Cry Corpus.
- Training pipeline with stratified split before augmentation, training-only audio augmentation, validation metrics and confusion matrix.
- Windows 11 and Linux setup/run scripts.

## Dataset and attribution

The original corpus is hosted at https://github.com/gveres/donateacry-corpus. This project downloads the repository's `donateacry_corpus_cleaned_and_updated_data` subdirectory, which is a cleaned and categorized derivative of that corpus. Its maintainers describe conversion to WAV/8 kHz, removal of some non-cry and excluded-label samples, and merging cold/hot into discomfort. The recordings retain contributor-provided filename tags.

The source repository describes the corpus as ODbL; individual contents are under the Database Contents License (DbCL). Read the source repository and its cleaned-subset README before redistribution. This project does not redistribute the recordings in Git. The downloader fetches them locally for training.

Five labels and filename tags:

| Tag | Class |
|---|---|
| `hu` | `hungry` |
| `bp` | `belly_pain` |
| `bu` | `burping` |
| `dc` | `discomfort` |
| `ti` | `tired` |

These are suspected reasons tagged by contributors, not medically confirmed diagnoses. Counts may differ from the project brief depending on the cleaned subset and current source files. The downloader prints actual local counts.

## Requirements

- Python 3.11.x recommended on both Windows 11 and Linux.
- Git installed and available in PATH.
- Internet access for package and dataset downloads.
- At least 5 GB free disk space recommended for environment, source data and model artifacts.
- CPU training is supported; a compatible NVIDIA GPU may accelerate training if the matching PyTorch build is installed.

## Windows 11 setup (PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the environment's Python directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Linux setup (Terminal)

On Ubuntu/Debian, if Python venv or PortAudio system libraries are missing:

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip git libportaudio2
```

Then, from the project folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Download and prepare the dataset (both systems)

With the virtual environment active, from the project root:

```bash
python download_dataset.py
```

The script uses Git sparse checkout to download only the cleaned dataset subdirectory, then copies WAV recordings into:

```text
data/raw/
├── hungry/
├── belly_pain/
├── burping/
├── discomfort/
└── tired/
```

It creates `data/dataset_manifest.json` with actual counts and source details. Re-running the script does not duplicate existing files. To replace the copied class folders from the current source checkout, use `python download_dataset.py --force`.

If Git is missing, install it from https://git-scm.com/downloads and reopen the terminal.

## Train NeoVitaCNN

```bash
python train.py
```

The training script:
1. Reads the five labelled WAV folders.
2. Splits original recordings into training and validation partitions before augmentation.
3. Applies pitch shift, time stretch and light noise augmentation to training samples only.
4. Trains the custom CNN for up to 40 epochs.
5. Saves `models/neovita_cnn.pt`, `models/evaluation_report.json` and `models/confusion_matrix.csv`.

The trained model is generated on the machine where you run training. Training time depends on CPU/GPU and available memory. Validation scores may vary and may be low because the corpus is small and strongly imbalanced. Do not quote a result from the project brief as a result of this run; use the generated evaluation report.

## Run the app

```bash
python -m streamlit run app.py
```

Open the local URL Streamlit prints, usually http://localhost:8501. Keep the terminal open while using the app. Press Ctrl+C to stop it.

The WAV upload page does not require a microphone. Live microphone recording requires audio input permissions and a working PortAudio-compatible device. If microphone setup fails on Linux, WAV upload remains available.

## GitHub collaboration workflow

1. Create a new empty GitHub repository.
2. Extract this project folder and open a terminal inside it.
3. Run:

```bash
git init
git add .
git commit -m "Initial NeoVita cross-platform project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

4. Your friend opens the repository on GitHub and selects **Fork**.
5. They clone their fork and follow the Linux setup instructions above.

Do not commit `.venv/`, dataset recordings, or generated `.pt` checkpoints. If both of you need the exact same trained weights, share the checkpoint through an approved file-storage method or Git LFS after checking the dataset/model redistribution terms. Keep source code and dataset provenance in Git.

## Project layout

```text
NeoVita_Complete/
├── app.py
├── train.py
├── download_dataset.py
├── requirements.txt
├── README.md
├── neovita/              # CNN, audio processing and inference
├── data/raw/             # downloaded WAV files (ignored by Git)
├── data/source/          # sparse Git checkout (ignored by Git)
├── models/               # generated checkpoint and metrics
├── scripts/              # Windows/Linux helper scripts
└── .github/workflows/    # basic compile check
```

## Scope and limitations

- Current implementation is audio-only and predicts among five corpus labels.
- It does not analyze baby photos, video, thermal images, SpO2 or heart rate; those remain future scope.
- Softmax confidence is not a calibrated medical probability.
- The low-confidence threshold is provisional and needs validation/calibration.
- The corpus is small, user-contributed and not a substitute for clinical/NICU data.
- NeoVita is an educational research prototype, not a clinically validated or certified medical device. Never use it to diagnose an infant or delay professional medical care.

## License and citations

Dataset: https://github.com/gveres/donateacry-corpus
Cleaned subset description: https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data
Original repository license statement: ODbL for the database and DbCL for individual contents. Verify the current source terms before sharing any data or derived database.
