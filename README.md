# Threshold-based mapping of local spatial detail under retinal image motion in graphical user interfaces

Computational reproduction bundle for the nine-screen analysis.

## Reproduce

Use a new Python 3.10 environment and run the following from the extracted directory.

    python -m pip install -r requirements.txt
    python run.py

The Windows run used Python 3.10, NumPy, SciPy, Pillow and Matplotlib at the versions in requirements.txt. Use a writable copy. Regeneration replaces output files. Arial is needed only for the reconstruction of the published digit stimuli. On other systems set ARIAL_PATH to the path of a licensed Arial TTF. Without the font the driver skips published_sets.py and retains the archived result. Fonts and plotting backends can affect appearance. Compare numerical outputs, not PDF hashes.

## File guide

- images/designs contains nine inputs and provenance. The implementation in experiment_program/core/vibrocsf.py computes the local spectra. No experiment runtime or PsychoPy installation is needed.
- Figure 1 uses model_calc/fig2_pipeline.py (299 qualifying windows). Figures 2 to 4 use figs_model.py. Figures 5 and 6 use figs_sec4.py with sec6.json and sens.json. Figure 7 uses recompute_sec6.py. Figure 8 uses analysis/c3.py and analysis/figure8.py. Outputs are in figures. Some internal labels refer to earlier manuscript numbering.
- Table 1 compares reported qualitative findings with the grating calculations. Table 2 lists sampling conventions. Table 3 uses sec6_extras.json, internal key table4. Table 4 uses analysis/screens.csv. The appendix comparison uses logs/contrast_gate.txt.
- analysis/windows.csv reports the upper-left pixel coordinates and predictions in each C3 window. H5 and V5 are percentages above threshold under horizontal and vertical motion at 5 deg/s. D is H minus V in percentage points. Z and Z1 use direction alone and direction weighted by frequency. Z2 is an exploratory secondary score. Strong denotes absolute D above 10 points at 5 deg/s. Reversal denotes opposite signs of D and Z within that subset.
- bands.csv, speed.csv and contrast.csv describe the same 29 windows unless marked 74. Band fractions use total in-band energy as denominator. offsets.csv is for non-overlapping C3 grids. stela.csv compares the alternative sensitivity function. all_contrast.csv reports mean absolute within-window change in D by screen. Use n as weight to pool screen means. The 23 Hz and fixed contrast fits target Kelly output on the other eight screens and are exploratory.
- logs/presubmit_check.txt verifies 1,952 eligible locations, 991 with absolute D above ten points, 938 matching frequency-weighted signs and mean absolute change 15.0274 points at one tenth contrast. logs/check.txt compares both axes against rest. Overlapping windows are dependent.
- The achromatic stelaCSF implementation is adapted from https://github.com/gfxdisp/stelaCSF as documented in model_calc/stela_robustness.py. See the source project for terms and model provenance. The code and third-party materials do not acquire a common licence by inclusion here.

Run python analysis/leave_one_screen_out.py for the nine held-out folds. The final column of analysis/leave_one_screen_out.csv measures the absolute error in D against Kelly across all eligible windows on each test screen. Sign counts use the subset with absolute D above ten percentage points. All MAEs are in percentage points.
