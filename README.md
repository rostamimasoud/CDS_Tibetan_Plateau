# On the carbon dioxide sink of the Tibetan Plateau permafrost

Haidi Yang, Masoud Rostami, Bijan Fallah, and Li-Yun Fu

This repository holds the modeling and analysis scripts behind the manuscript
above, together with the stored model outputs needed to reproduce its figures
and results. It does not contain the manuscript, the Supplementary Information,
or the figures themselves.

## Contents

The scripts in `src/` build the flux data cube, fit the transfer models, and
produce the budgets, falsification checks, multiverse analysis, observation
priority network, and future warming scenarios reported in the manuscript. The
figure script regenerates the publication figures from the stored outputs.

`outputs/tables/` and `outputs/maps/` hold the derived results used for the
figures and the verification checks. `tables/` holds Extended Data Tables 1-4
from the manuscript. `SOURCES.md` lists the external datasets behind the
analysis, with DOIs, and is where to look for the model inputs.

## Reproduce the figures and check the results

Install the requirements, then run

    python3 -m pip install -r requirements.txt
    python3 -m unittest tests/test_reproducibility.py -v
    python3 verify_results.py
    python3 src/05_wp6_generate_publication_figures.py

The first two commands verify the scripts, outputs, and tabulated results. The
last command writes the figures to `figures/`.

## Refit the models from raw data

The remaining scripts in `src/` rerun the upstream extraction and model
fitting from the external datasets listed in `SOURCES.md`. Before running
them, set

    export QTP_DATA_ROOT=/path/to/qtp_permafrost_data
    export QTP_VERIFIED_DIR=/path/to/qtp_permafrost_data/verified
    export QTP_RAW_DIR=/path/to/qtp_permafrost_data/raw
    export QTP_WORK_ROOT=/path/to/this/repository
