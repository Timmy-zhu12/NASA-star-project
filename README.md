# IASC Asteroid Finder

Automated IASC-style moving-object finder for solved FITS image sets.

The workflow is:

1. Load FITS image groups.
2. Align images with WCS and reduce residual frames.
3. Detect known/static sources and moving candidates.
4. Link straight, constant-speed tracklets.
5. Assign IASC-style designations such as `ZXT0001`.
6. Generate MPC-format reports, blink/cutout QA images, marked field images, and a consolidated submission document.
7. Generate orbit plots from Project Pluto Find_Orb output when available.

## Files

- `iasc_asteroid_finder.py` - main Python program.
- `run_iasc_finder.ps1` - Windows PowerShell runner.
- `requirements.txt` - Python dependencies.

## Usage

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place FITS image-set folders under `datasets/`, then run:

```powershell
.\run_iasc_finder.ps1
```

The default output folder is `IASC_Auto_Results/`.

For Project Pluto Find_Orb orbit products, install the official Find_Orb package locally and pass its folder if it is not under `tools/find_orb64`:

```powershell
python .\iasc_asteroid_finder.py --root .\datasets --output .\IASC_Auto_Results --prefix ZXT --orbit-backend auto --find-orb-dir "D:\path\to\find_orb64"
```

## Noise and Spacecraft Rejection

The detector includes several interference controls:

- Tile-wise local background and residual-noise modelling for uneven sky glow, background radiation, and hot detector regions.
- Compact radiation-spike rejection using core flux fraction, positive-neighbor support, and sharpness.
- Bright elongated streak masking for satellite or spacecraft trails before tracklet linking.
- Track-level rejection of spacecraft/satellite-like fast movers.
- Candidate quality scoring favours larger PSF support and larger measured motion spans.
- Dominant image-set motion direction filtering rejects weak direction outliers when enough candidates agree on a common direction.
- Reliable large-motion candidates are protected from direction filtering when they have strong SNR, a large PSF footprint, a long straight motion span, and stable brightness. These are marked as `large_motion_direction_exception` in the CSV for manual review.
- A conservative large-motion recovery pass looks below the normal source threshold for clean-background, well-supported, long-span movers. It rejects candidates near heavy artifact masks and marks accepted additions as `large_motion_recovered`.

Useful tuning flags:

```powershell
python .\iasc_asteroid_finder.py --root .\datasets --no-local-background
python .\iasc_asteroid_finder.py --root .\datasets --high-noise-ratio 5.0
python .\iasc_asteroid_finder.py --root .\datasets --spacecraft-speed-px-hr 320
python .\iasc_asteroid_finder.py --root .\datasets --large-motion-span-px 35
python .\iasc_asteroid_finder.py --root .\datasets --large-motion-min-snr 8
python .\iasc_asteroid_finder.py --root .\datasets --large-motion-min-positive-pixels 18
python .\iasc_asteroid_finder.py --root .\datasets --large-motion-recovery-threshold 7.5
python .\iasc_asteroid_finder.py --root .\datasets --no-large-motion-recovery
python .\iasc_asteroid_finder.py --root .\datasets --direction-tolerance-deg 40
python .\iasc_asteroid_finder.py --root .\datasets --no-direction-consensus
python .\iasc_asteroid_finder.py --root .\datasets --no-streak-mask
```

## Historical Training Pipeline

`iasc_training_pipeline.py` builds a supervised second-stage classifier from historical IASC team submissions and official verification files. It keeps the existing astrometric detector as the first stage, then trains a lightweight numpy model to keep official-like targets and suppress noisy team-only candidates.

Expected historical data layout after extraction:

```text
training_data/
  raw/                 # downloaded archive, not committed
  extracted/           # date folders with 图集 and 目标
  image_sets/          # extracted formal FITS image sets
  prepared/            # generated label/example CSV files
  finder_outputs/      # generated detector output
```

Typical run:

```powershell
python -m pip install -r requirements.txt
python .\iasc_training_pipeline.py --archive ".\training_data\raw\IASC 信息.zip" --prepare-only
python .\iasc_training_pipeline.py --train-only --run-finder --include-unmatched-negatives
```

Outputs:

- `training_data/prepared/target_labels.csv` - team and official target IDs parsed from reports.
- `training_data/prepared/target_observations.csv` - MPC observation lines parsed from reports.
- `training_data/prepared/tracklet_training_examples.csv` - finder candidates matched to historical labels and split into train/val/test.
- `trained_models/iasc_tracklet_classifier.json` - trained classifier.
- `trained_models/iasc_tracklet_classifier_evaluation.csv` - train/validation/test precision and recall.

## License

This project is licensed under the Apache License 2.0. See `LICENSE`.
