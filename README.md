# RCA Activity 1 – Multiple Linear Regression House Price Estimator

A Streamlit application that estimates house sale prices using the Ames Housing dataset and three inputs:
- Gr Liv Area
- Overall Qual
- Year Built

## Files
- `app.py` – Streamlit application and model training/evaluation code.
- `AmesHousing.csv` – dataset required by the app.
- `requirements.txt` – Python dependencies for deployment.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, and `AmesHousing.csv` to the root of a GitHub repository.
2. Push/commit the files to GitHub.
3. Sign in at https://share.streamlit.io/ using GitHub.
4. Select **Create app**, choose the repository, branch, and `app.py` as the main file.
5. Select **Deploy** and wait for the app to build.
6. Open the public URL and test several input combinations.

The prediction is an estimate based on three features and should not be treated as an official property valuation.
