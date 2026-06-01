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

## License

This project is licensed under the Apache License 2.0. See `LICENSE`.
