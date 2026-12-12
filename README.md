# AI_Project — Campus Dining Food Waste & Meal Demand Prediction

Group: Muhammad Hadi (2024382), Naik Alam (2024515)

## How to Run (PowerShell)

Open **PowerShell** in the project folder and run the following commands in order:


```powershell

cd food-demand
pip install -r requirements.txt
python src/train.py
python src/waste.py --pred data/processed/predictions.csv
python -m streamlit run app.py
```