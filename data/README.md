# Data

This repository does not include any data. The experiments use the **Smart meters in London**
dataset (UK Power Networks, Low Carbon London trial), as repackaged on Kaggle:

<https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london>

Download and unzip it so that these files exist:

```
data/raw/smart-meters-in-london/
├── informations_households.csv
└── halfhourly_dataset/
    ├── block_0.csv
    ├── block_1.csv
    └── ...
```

Only `informations_households.csv`, `block_0.csv` and `block_1.csv` are used. If the data
are somewhere else, pass `--raw-dir <folder>` to `scripts/make_hourly_lcl.py`.

The scripts then write:

| Path | Written by | Content |
|---|---|---|
| `data/interim/lcl_hourly.csv` | `make_hourly_lcl` | 100 households, hourly kWh, 2011-12 to 2014-02 |
| `data/prepared/london_smart_meters/` | `prepare_windows` | weekly windows, train/test split, scaler, inputs for each generator |

The original data were published by UK Power Networks on the
[London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households);
check the licence terms there and cite the source if you use these data.
