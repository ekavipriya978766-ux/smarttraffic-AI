# SmartTraffic AI

Historical-data based traffic congestion prediction using Machine Learning.

**Important:** This project uses a HISTORICAL dataset (UCI "Metro Interstate Traffic Volume",
I-94 westbound, Minnesota, 2012-2018). It is NOT real-time monitoring. The dataset has one
location and hourly records, so the "+30 min" value is only an estimate.

## Folder structure
```
smarttraffic_ai/
├── data/raw/         <- put Metro_Interstate_Traffic_Volume.csv here
├── data/processed/   <- cleaned data (auto-created)
├── database/         <- traffic.db (auto-created)
├── models/           <- trained models (auto-created)
├── src/              <- Python modules
├── app/dashboard.py  <- Streamlit dashboard
├── docs/
└── requirements.txt
```

## Run in VS Code
1. Open the `smarttraffic_ai` folder in VS Code (File > Open Folder).
2. Open terminal (Ctrl + `) and create a virtual environment:
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
3. `pip install -r requirements.txt`
4. Download the dataset from
   https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
   and put the CSV in `data/raw/`.
5. `python src/preprocess.py`     (clean data + create SQLite database)
6. `python src/train_model.py`    (train and evaluate models)
7. `streamlit run app/dashboard.py`

## Modules (English / Tamil)
| File | English | Tamil (simple) |
|---|---|---|
| config.py | All paths and settings | Ella settings-um oru edathula |
| utils.py | Small helpers, vehicle count to Low/Medium/High | Chinna helper functions |
| preprocess.py | Load, clean, create features | Data-va clean panni, model-ku ready pannum |
| database.py | SQLite save/load, prediction log | Data-va database-la save pannum |
| train_model.py | Train Random Forest, Decision Tree, regressor and test them | Models-a train panni, test pannum |
| predict.py | Predict next hour for new input | Pudhu input-ku next hour predict pannum |
| peak_hours.py | Find busy and quiet hours | Busy / quiet hours kandupidikkum |
| routes.py | Rule-based alternative suggestions | Simple rules vachu alternative suggestion |
| dashboard.py | Streamlit user interface | User paakura screen |

Dataset credit: Hogue, J. (2019). Metro Interstate Traffic Volume. UCI Machine Learning
Repository. https://doi.org/10.24432/C5X60B (CC BY 4.0)
