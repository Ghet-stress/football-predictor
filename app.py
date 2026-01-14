import streamlit as st
import pandas as pd
import numpy as np
import cloudscraper
import time
import random
import io
from sklearn.ensemble import RandomForestRegressor
import plotly.express as px
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Adaptive Football AI", layout="wide", page_icon="⚽")

# --- LEAGUE URLS (2024-2025 Season) ---
LEAGUES = {
    "🇬🇧 Premier League": "https://fbref.com/en/comps/9/schedule/Premier-League-Scores-and-Fixtures",
    "🇪🇸 La Liga": "https://fbref.com/en/comps/12/schedule/La-Liga-Scores-and-Fixtures",
    "🇮🇹 Serie A": "https://fbref.com/en/comps/11/schedule/Serie-A-Scores-and-Fixtures",
    "🇩🇪 Bundesliga": "https://fbref.com/en/comps/20/schedule/Bundesliga-Scores-and-Fixtures",
    "🇫🇷 Ligue 1": "https://fbref.com/en/comps/13/schedule/Ligue-1-Scores-and-Fixtures",
    "🇧🇷 Brasileirão": "https://fbref.com/en/comps/24/schedule/Serie-A-Scores-and-Fixtures"
}

# --- MODULE 1: ROBUST SCRAPER (ETL) ---

@st.cache_data(ttl=3600) # Cache data for 1 hour to avoid IP Ban
def load_and_process_data(url):
    """
    Scrapes FBref using CloudScraper to bypass HTTP 403 (Bot Detection).
    """
    # Random delay to look natural
    time.sleep(random.uniform(2, 4))
    
    # CloudScraper mimics a real browser to bypass Cloudflare
    scraper = cloudscraper.create_scraper(browser="chrome")
    
    try:
        response = scraper.get(url)
        
        # Check for Ban/Errors
        if response.status_code == 429:
            st.error("⛔ Rate Limited (429). You are refreshing too fast. Wait 1 hour.")
            return pd.DataFrame()
        if response.status_code == 403:
            st.error("⛔ Forbidden (403). FBref Security blocked the request. Try running locally or changing IP.")
            return pd.DataFrame()
        if response.status_code != 200:
            st.error(f"❌ HTTP Error: {response.status_code}")
            return pd.DataFrame()
            
        # Parse HTML safely using io.StringIO and html5lib
        html_content = io.StringIO(response.text)
        
        # Read all tables
        tables = pd.read_html(html_content, flavor='html5lib')
        
        # Find the correct table (The one containing 'Score')
        df = None
        for table in tables:
            if 'Score' in table.columns and 'Home' in table.columns:
                df = table
                break
        
        if df is None:
            st.error("Could not find match data in the response structure.")
            return pd.DataFrame()
            
        # --- DATA CLEANING ---
        # Remove header repetition rows
        df = df[df['Date'] != 'Date']
        
        # Drop rows with no teams
        df = df.dropna(subset=['Home', 'Away', 'Date'])
        
        # Convert Date
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Parse Scores (Format: "2–1")
        df[['HG', 'AG']] = df['Score'].str.split('–', expand=True)
        df['HG'] = pd.to_numeric(df['HG'], errors='coerce')
        df['AG'] = pd.to_numeric(df['AG'], errors='coerce')
        
        # Parse xG (Renaming duplicate columns)
        xg_cols = [c for c in df.columns if 'xG' in c]
        if len(xg_cols) >= 2:
            df = df.rename(columns={xg_cols[0]: 'Home_xG', xg_cols[1]: 'Away_xG'})
            df['Home_xG'] = pd.to_numeric(df['Home_xG'], errors='coerce')
            df['Away_xG'] = pd.to_numeric(df['Away_xG'], errors='coerce')
        else:
            df['Home_xG'] = np.nan
            df['Away_xG'] = np.nan
            
        return df
        
    except Exception as e:
        st.error(f"Scraping Error: {e}")
        return pd.DataFrame()

# --- MODULE 2: FEATURE ENGINEERING (KPIS) ---

def engineer_features(df):
    """
    Calculates Rolling Averages (Form) for the last 4 games.
    """
    # 1. Create Team-Centric DataFrame
    home = df[['Date', 'Home', 'HG', 'AG', 'Home_xG', 'Away_xG']].rename(
        columns={'Home': 'Team', 'HG': 'GF', 'AG': 'GA', 'Home_xG': 'xG_For', 'Away_xG': 'xG_Ag'}
    )
    away = df[['Date', 'Away', 'AG', 'HG', 'Away_xG', 'Home_xG']].rename(
        columns={'Away': 'Team', 'AG': 'GF', 'HG': 'GA', 'Away_xG': 'xG_For', 'Home_xG': 'xG_Ag'}
    )
    
    combined = pd.concat([home, away]).sort_values(['Team', 'Date'])
    
    # 2. Calculate Rolling Stats
    metrics = ['GF', 'GA', 'xG_For', 'xG_Ag']
    for m in metrics:
        combined[m] = pd.to_numeric(combined[m], errors='coerce')
        
    # Group by team, shift down 1 row (so we don't use today's game), then roll average 4
    rolling = combined.groupby('Team')[metrics].transform(lambda x: x.shift().rolling(window=4, min_periods=1).mean())
    rolling.columns = [f"{c}_Roll" for c in metrics]
    
    combined = pd.concat([combined, rolling], axis=1)
    
    # 3. Merge Back to Schedule
    h_stats = combined[['Date', 'Team', 'GF_Roll', 'GA_Roll', 'xG_For_Roll', 'xG_Ag_Roll']].rename(
        columns={'Team': 'Home', 'GF_Roll': 'H_Att', 'GA_Roll': 'H_Def', 'xG_For_Roll': 'H_xG', 'xG_Ag_Roll': 'H_xGA'}
    )
    a_stats = combined[['Date', 'Team', 'GF_Roll', 'GA_Roll', 'xG_For_Roll', 'xG_Ag_Roll']].rename(
        columns={'Team': 'Away', 'GF_Roll': 'A_Att', 'GA_Roll': 'A_Def', 'xG_For_Roll': 'A_xG', 'xG_Ag_Roll': 'A_xGA'}
    )
    
    df_final = pd.merge(df, h_stats, on=['Date', 'Home'], how='left')
    df_final = pd.merge(df_final, a_stats, on=['Date', 'Away'], how='left')
    
    return df_final

# --- MODULE 3: ADAPTIVE AI ENGINE ---

def train_and_predict(df):
    """
    Trains Random Forest on past games, predicts future games.
    """
    features = ['H_Att', 'H_Def', 'H_xG', 'H_xGA', 'A_Att', 'A_Def', 'A_xG', 'A_xGA']
    
    train_df = df.dropna(subset=['HG', 'AG', 'H_Att']) 
    
    today = pd.Timestamp.now().normalize()
    end_date = today + pd.Timedelta(days=10)
    future_df = df[(df['Date'] >= today) & (df['Date'] <= end_date) & (df['H_Att'].notna())].copy()
    
    if len(train_df) < 10:
        return None, None, None
        
    rf_h = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_a = RandomForestRegressor(n_estimators=100, random_state=42)
    
    rf_h.fit(train_df[features], train_df['HG'])
    rf_a.fit(train_df[features], train_df['AG'])
    
    imp = pd.DataFrame({
        'Feature': features,
        'Importance': (rf_h.feature_importances_ + rf_a.feature_importances_) / 2
    }).sort_values('Importance', ascending=False)
    
    if not future_df.empty:
        future_df['Pred_HG'] = rf_h.predict(future_df[features])
        future_df['Pred_AG'] = rf_a.predict(future_df[features])
        
        future_df['Goal_Diff'] = future_df['Pred_HG'] - future_df['Pred_AG']
        future_df['Prediction'] = future_df['Goal_Diff'].apply(
            lambda x: "Home Win" if x > 0.4 else ("Away Win" if x < -0.4 else "Draw/Tight")
        )
        future_df['Confidence'] = abs(future_df['Goal_Diff'])
        
    return future_df, imp, train_df

# --- MAIN DASHBOARD UI ---

st.title("🧠 Adaptive Football Predictor")
st.markdown("This AI learns the **'Meta'** of each league (e.g., Attack vs Defense importance) to predict upcoming matches.")

# 1. League Selection
selected_league = st.selectbox("Select Competition:", list(LEAGUES.keys()))
selected_url = LEAGUES[selected_league]

# 2. Run Pipeline
with st.spinner("Scraping Data (Bypassing Security)..."):
    raw_df = load_and_process_data(selected_url)
    
    if not raw_df.empty:
        processed_df = engineer_features(raw_df)
        upcoming, importance, history = train_and_predict(processed_df)
    else:
        st.stop()

# 3. Validation Check
if upcoming is None:
    st.error("Not enough data to train the model yet (Start of season?).")
    st.stop()

# --- TABS ---
tab1, tab2, tab3 = st.tabs(["🔮 Weekend Predictions", "🧬 League DNA", "📋 Data Explorer"])

with tab1:
    st.subheader(f"Upcoming Matches: {selected_league}")
    
    if upcoming.empty:
        st.info("No matches scheduled for the next 10 days.")
    else:
        display = upcoming[['Date', 'Home', 'Away', 'Pred_HG', 'Pred_AG', 'Prediction', 'Confidence']].sort_values('Date')
        display['Score Prediction'] = display['Pred_HG'].round(2).astype(str) + " - " + display['Pred_AG'].round(2).astype(str)
        
        st.dataframe(
            display[['Date', 'Home', 'Away', 'Score Prediction', 'Prediction', 'Confidence']].style.background_gradient(subset=['Confidence'], cmap="Greens"),
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("---")
        st.subheader("🔍 Match Analysis")
        match_opt = st.selectbox("Select Match to Analyze:", upcoming['Home'] + " vs " + upcoming['Away'])
        
        if match_opt:
            home_team = match_opt.split(" vs ")[0]
            row = upcoming[upcoming['Home'] == home_team].iloc[0]
            top_features = importance.head(3)['Feature'].tolist()
            top_feature_name = top_features[0]
            
            col1, col2, col3 = st.columns([1,1,2])
            with col1:
                st.markdown(f"### {row['Home']}")
                st.metric("Proj. Goals", f"{row['Pred_HG']:.2f}")
            with col2:
                st.markdown(f"### {row['Away']}")
                st.metric("Proj. Goals", f"{row['Pred_AG']:.2f}")
            with col3:
                st.info(f"ℹ️ **League Insight:** The AI determined that **{top_feature_name}** is the #1 predictor for this league.")
                
                # Dynamic Bar Chart
                def get_opp_stat(s): return s.replace('H_', 'A_') if 'H_' in s else s.replace('A_', 'H_')
                
                chart_data = []
                for f in top_features:
                    chart_data.append({'Stat': f, 'Value': row[f], 'Team': row['Home']})
                    chart_data.append({'Stat': f, 'Value': row[get_opp_stat(f)], 'Team': row['Away']})
                    
                df_chart = pd.DataFrame(chart_data)
                fig = px.bar(df_chart, x='Value', y='Stat', color='Team', barmode='group', title="Key Metrics Comparison")
                st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader(f"🧬 League DNA: {selected_league}")
    colA, colB = st.columns([2, 1])
    with colA:
        fig_imp = px.bar(importance, x='Importance', y='Feature', orientation='h', title="Feature Importance")
        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_imp, use_container_width=True)
    with colB:
        st.markdown("""
        **Legend:**
        *   **Att:** Attack Form (Goals Scored)
        *   **Def:** Defense Form (Goals Conceded)
        *   **xG:** Expected Goals Created
        """)

with tab3:
    st.dataframe(history.sort_values('Date', ascending=False))
