# Flood Forecasting

This repository includes a Streamlit web app for training and evaluating the
FFNN and Extension CNN2D models, then generating water-level forecasts from a
CSV file. The original Tkinter app remains available in `Main.py`.

## Run locally

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app uses `Dataset/FloodDataset.csv` and `Dataset/testData.csv` by default
when those files are present. You can also upload your own CSV files. Training
data should have two metadata columns, numeric feature columns, and the target
as its last column. Forecast data should include the training feature columns.

## Deploy with Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, and this README to a GitHub repository.
2. Include the default CSV files only if you have permission to publish them;
   otherwise users can upload their own data in the app.
3. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and sign in
   with GitHub.
4. Choose **Create app**, select your repository and branch, set the main file
   path to `app.py`, then deploy.

The app trains models in memory when requested. A deployment restart clears
that session's trained models, so users need to train again. Federated model
upload is not included: the original `Server.py` listens only on localhost and
is not an internet-facing, authenticated service.
