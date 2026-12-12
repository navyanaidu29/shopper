# Shopper Spectrum: E-Commerce Analytics

An end-to-end E-Commerce Analytics, Customer Segmentation (RFM + K-Means), and Item-Based Collaborative Filtering Product Recommendation application built with Python and Streamlit.

## Live Application
- **Streamlit App:** https://shopper-spectrum-uy5hrhcmmnov4r9smtunqs.streamlit.app/

## Key Metrics
- **Total Revenue:** $8,911,408
- **Active Customers:** 4,338
- **Unique Products:** 3,866
- **Total Orders:** 18,532

## Features
- **Home:** Displays core e-commerce KPIs (Total Revenue, Active Customers, Unique Products, and Total Orders).
- **Dashboard (EDA):** Visualizes Top 10 Countries, Top 10 Selling Products, Monthly Revenue trends, and Customer Segment distribution.
- **Product Recommendation:** Suggests top 5 complementary items using Item-Based Collaborative Filtering and Cosine Similarity.
- **Customer Segmentation:** Performs RFM (Recency, Frequency, Monetary) analysis with K-Means clustering (`k=4`) to classify customers into *High-Value Customer*, *Regular Customer*, *Occasional Shopper*, and *At-Risk Customer*, including an interactive segment predictor.

## Repository Files
- `app.py` — Main Streamlit web application.
- `online_retail.csv.gz` — Compressed e-commerce transaction dataset.
- `requirements.txt` — Python dependencies for deployment.
- `shopper_spectrum (2).py` — Data preprocessing and modeling script.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
