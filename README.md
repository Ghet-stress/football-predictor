# ⚽ Smart Football Predictor (Adaptive AI)

An advanced sports betting analysis tool that scrapes live FBref data, learns the specific "DNA" of a league (Feature Importance), and predicts upcoming weekend matches.

## 🌟 Key Features
*   **Adaptive Learning:** The model re-trains every time you select a league. It detects if 'Defense' is more important than 'Attack' for that specific country and adjusts predictions accordingly.
*   **Live Scraping:** Pulls fresh data for Premier League, La Liga, Serie A, and more.
*   **Weekend Filter:** Automatically detects matches scheduled for the next 7 days.
*   **Confidence Heatmap:** Visualizes which predictions are "Safe" vs "Risky".

## 🚀 How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Run App: `streamlit run app.py`
