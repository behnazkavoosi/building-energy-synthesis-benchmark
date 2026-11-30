# Data

This repository does not include any data. The experiments use **SmartMeter Energy Consumption
Data in London Households** (UK Power Networks, Low Carbon London trial), published on the
London Datastore under a Creative Commons Attribution licence:

<https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d>

Download `low-carbon-london-data-168-files` (168 CSV files of 1 million rows each) and unzip it
into `data/raw/lcl/`. The script reads every CSV file in that folder, including subfolders, and
keeps only the 100 households listed in [scripts/lcl_households.txt](../scripts/lcl_households.txt).
If the data are somewhere else, pass `--raw-dir <folder>` to `scripts/make_hourly_lcl.py`.

The scripts then write:

| Path | Written by | Content |
|---|---|---|
| `data/interim/lcl_hourly.csv` | `make_hourly_lcl` | 100 households, hourly kWh, 2011-12 to 2014-02 |
| `data/prepared/london_smart_meters/` | `prepare_windows` | weekly windows, train/test split, scaler, inputs for each generator |

Please cite UK Power Networks as the source if you use these data.
