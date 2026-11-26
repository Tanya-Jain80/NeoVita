"""Download the cleaned five-label WAV subset derived from Donate-a-Cry.

This uses Git's sparse checkout so it fetches only the cleaned subdirectory,
not every original upload in the repository. Requires Git on PATH.
"""
from __future__ import annotations
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_URL = "https://github.com/gveres/donateacry-corpus.git"
CLEAN_DIR = "donateacry_corpus_cleaned_and_updated_data"
SOURCE_DIR = ROOT / "data" / "source" / "donateacry-corpus"
RAW_DIR = ROOT / "data" / "raw"
TAG_TO_CLASS = {
    "hu": "hungry",
    "bp": "belly_pain",
    "bu": "burping",
    "dc": "discomfort",
    "ti": "tired",
}
FOLDER_ALIASES = {v: v for v in TAG_TO_CLASS.values()}
FOLDER_ALIASES.update({"belly pain": "belly_pain", "needs burping": "burping"})


def run(command: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace existing data/raw class folders")
    args = parser.parse_args()

    if shutil.which("git") is None:
        raise SystemExit("Git was not found. Install Git, reopen the terminal, and run this script again. https://git-scm.com/downloads")

    SOURCE_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE_DIR.exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(SOURCE_DIR)])
        run(["git", "sparse-checkout", "set", CLEAN_DIR], cwd=SOURCE_DIR)
    else:
        # Keep the local copy current without fetching the full repository history.
        run(["git", "pull", "--ff-only"], cwd=SOURCE_DIR)
        run(["git", "sparse-checkout", "set", CLEAN_DIR], cwd=SOURCE_DIR)

    cleaned_root = SOURCE_DIR / CLEAN_DIR
    if not cleaned_root.exists():
        raise SystemExit(f"Expected cleaned dataset folder was not found: {cleaned_root}")

    wavs = list(cleaned_root.rglob("*.wav")) + list(cleaned_root.rglob("*.WAV"))
    if not wavs:
        raise SystemExit("No WAV files found in the cleaned dataset folder. Check the source repository structure.")

    if args.force:
        for label in TAG_TO_CLASS.values():
            target = RAW_DIR / label
            if target.exists():
                shutil.rmtree(target)

    for label in TAG_TO_CLASS.values():
        (RAW_DIR / label).mkdir(parents=True, exist_ok=True)

    counts = {label: 0 for label in TAG_TO_CLASS.values()}
    skipped = []
    for source in wavs:
        match = re.search(r"-(hu|bp|bu|dc|ti)\.wav$", source.name, re.IGNORECASE)
        label = TAG_TO_CLASS.get(match.group(1).lower()) if match else None
        if label is None:
            # Fallback to an already-labelled parent directory.
            for parent in source.parents:
                normalized = parent.name.strip().lower().replace("-", "_")
                if normalized in FOLDER_ALIASES:
                    label = FOLDER_ALIASES[normalized]
                    break
        if label is None:
            skipped.append(source.name)
            continue
        destination = RAW_DIR / label / source.name
        if destination.exists():
            continue
        shutil.copy2(source, destination)
        counts[label] += 1

    # Count files already present too, so repeated runs report the complete folders.
    totals = {label: len(list((RAW_DIR / label).glob("*.wav"))) + len(list((RAW_DIR / label).glob("*.WAV"))) for label in TAG_TO_CLASS.values()}
    manifest = {
        "dataset_name": "Donate-a-Cry Corpus — cleaned and updated five-label subset",
        "source_repository": REPO_URL,
        "source_subdirectory": CLEAN_DIR,
        "license": "Open Database License (ODbL); individual contents under Database Contents License (DbCL)",
        "class_tag_mapping": TAG_TO_CLASS,
        "copied_this_run": counts,
        "total_files_in_data_raw": totals,
        "skipped_unmapped_files": skipped,
        "warning": "Labels are contributor-supplied suspected reasons, not clinical diagnoses. Review the source README and licence before redistribution."
    }
    (ROOT / "data" / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nDataset preparation finished.")
    for label, count in totals.items():
        print(f"  {label:12s}: {count} WAV files")
    print("Manifest: data/dataset_manifest.json")
    print("Source README: data/source/donateacry-corpus/" + CLEAN_DIR + "/README.md")
    if any(v == 0 for v in totals.values()):
        print("WARNING: One or more categories are empty. Do not train until all five labels have enough recordings.")


if __name__ == "__main__":
    main()
