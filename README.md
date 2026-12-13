# Serve Smart

CS351 Artificial Intelligence semester project (SE-16): predicting meal demand at the
campus mess and using the forecast to cut food waste.

Group: Muhammad Hadi (2024382), Naik Alam (2024515)

All the code is in [`food-demand/`](food-demand/). See its README for how the data,
features, models and waste module work.

## Running it (Windows, PowerShell)

Needs Python 3.10 or newer. On Windows use `py`, since `python` often opens the
Microsoft Store instead. On Mac/Linux replace `py` with `python3`.

```powershell
cd food-demand
py -m pip install -r requirements.txt
py src/train.py
py src/waste.py --pred data/processed/predictions.csv
py -m streamlit run app.py
```

The dashboard opens at http://localhost:8501. The simulated data and features are
already in the repo, so `generate_data.py` and `features.py` only need to be run again
if you change them (steps 1 and 2 in `food-demand/README.md`).
