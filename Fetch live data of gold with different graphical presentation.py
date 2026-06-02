# Databricks notebook source
# Databricks notebook source
import requests
from requests.structures import CaseInsensitiveDict
import json
from datetime import datetime
import os

# Securely retrieve the API key from environment variables or use a safe portfolio placeholder text
API_KEY = os.environ.get("METALS_API_KEY", "PLACEHOLDER_KEY_PROTECTED")

def live_gold_prices():
    # 1. Configuration
    url = "https://api.metals.dev/v1/latest"
    params = {
        "api_key": API_KEY,
        "currency": "SEK",
        "unit": "g"
    }

    try:
        # 2. Fetch with a timeout
        resp = requests.get(url, params=params, timeout=10)
        
        # 3. Check for HTTP errors (like 401 Unauthorized or 404)
        resp.raise_for_status()
        
        data = resp.json()

        # 4. Extract only gold and silver when they were last updated on the global exchange
        gold_price_sek = data['metals']['gold']
        silver_price_sek = data['metals']['silver']
        timestamp = data['timestamps']['metal']
        clean_ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        print(f"Success: Last updated Global exchange Market rate of Gold in SEK as of {clean_ts.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"1g Gold 🟡 = {gold_price_sek:.2f} SEK")
        return gold_price_sek, timestamp

    except requests.exceptions.RequestException as e:
        print(f"❌ API Request Failed: {e}")
        return None, None

# Execute the function
price, ts = live_gold_prices()

# COMMAND ----------

#get current working directory
import os
print(os.getcwd())

# COMMAND ----------

#We will use a relative path. This saves the file in the same folder as your notebook.

import json
import os

# 1. Prepare data to be stored as a history in a json file. Here, the data is retrieved till March 2026
history_data = {
    "history": [
        {"month": "October 2025", "price_sek_g": 1204.30},
        {"month": "November 2025", "price_sek_g": 1188.50},
        {"month": "December 2025", "price_sek_g": 1263.20},
        {"month": "January 2026", "price_sek_g": 1322.50},
        {"month": "February 2026", "price_sek_g": 1385.10},
        {"month": "March 2026", "price_sek_g": 1410.70}
    ]
}

# 2. Save it to your local workspace folder
file_name = "goldprice_history.json"

with open(file_name, "w") as f:
    json.dump(history_data, f)

print(f"✅ Success! File saved at: {os.path.abspath(file_name)}")

# COMMAND ----------

# 3. Read the file again with history price of gold
with open("goldprice_history.json", "r") as f:
    old_gold_data = json.load(f)

# Get historical price (Oct 2025)
old_gold_price = old_gold_data['history'][0]['price_sek_g']

# get the live price now to calculate the growth rate of gold now vs. before
current_price, ts = live_gold_prices() # this function tells the current price of gold per gram in SEK

if current_price is not None:
    growth = float(current_price - old_gold_price) / old_gold_price

    print(f"Historical price (Oct): {old_gold_price} SEK")
    print(f"Current price: {current_price} SEK")
    print(f"Growth rate: {growth:.2%}")

    if growth > 0.15:
        print("🛑 Recommendation: WAIT (Market is too high)")
    else:
        print("✅ Recommendation: BUY")
else:
    print("Skipping growth comparison due to missing API data.")




# COMMAND ----------

# COMMAND ----------

# Prophet is an open-source machine learning library developed by Meta. It is being used here to prodict the future rates of gold example: where the price of gold per gram (in SEK) is likely to go over the next 30 days.

#have the 'Prophet' by meta library installed:
#%pip install prophet

# COMMAND ----------

import pandas as pd
from prophet import Prophet
import json
import requests
import matplotlib.pyplot as plt

# 1. Fetch Live Price securely using the parsed parameter map
api_url = f"https://api.metals.dev/v1/latest?api_key={API_KEY}&currency=SEK&unit=g"
try:
    response = requests.get(api_url)
    response.raise_for_status()
    response_json = response.json()
    live_price = response_json['metals']['gold']
    today_date = pd.to_datetime("today").strftime('%Y-%m-%d')

    # 2. Load History from JSON
    with open("goldprice_history.json", "r") as f:
        history_data = json.load(f)

    # 3. COMBINE: Add today's live price to the history
    df = pd.DataFrame(history_data['history'])
    df.columns = ['ds', 'y'] 

    def clean_dates(date_val):
        try:
            return pd.to_datetime(date_val, format='%B %Y')
        except:
            return pd.to_datetime(date_val)

    df['ds'] = df['ds'].apply(clean_dates)
    df = df.dropna(subset=['ds'])

    # Append the live record
    live_record = pd.DataFrame({'ds': [pd.to_datetime(today_date)], 'y': [live_price]})
    df_combined = pd.concat([df, live_record], ignore_index=True).sort_values('ds')

    # 4. Train the AI on the COMBINED data
    model = Prophet(daily_seasonality=False, weekly_seasonality=False)
    model.fit(df_combined)

    # 5. Forecast
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    # 6. Show Graph, this is a simple presentation showcasing a simple graph
    fig = model.plot(forecast)
    fig.set_size_inches(6, 4)

    plt.title(f"Gold Forecast (Live: {live_price:.2f} SEK)", fontsize=12)
    plt.xlabel('Date', fontsize=8, fontweight='bold')
    plt.ylabel('Price (SEK/g)', fontsize=8, fontweight='bold')
    plt.tick_params(axis='both', which='major', labelsize=8)
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"Could not run AI forecasting model. Reason: {e}")



# COMMAND ----------



import plotly.graph_objects as go

try:
    # 1. Create the figure
    fig = go.Figure()

    # 2. Add Historical Data (The dots)
    fig.add_trace(go.Scatter(
        x=df_combined['ds'], 
        y=df_combined['y'],
        mode='markers+lines',
        name='Historical Price',
        line=dict(color='#ffd700', width=2), 
        marker=dict(size=8)
    ))

    # 3. Add the AI Forecast (The prediction line)
    fig.add_trace(go.Scatter(
        x=forecast['ds'], 
        y=forecast['yhat'],
        mode='lines',
        name='AI Prediction',
        line=dict(color='#00ced1', dash='dot') 
    ))

    # 4. Style the layout for a "Premium" look
    fig.update_layout(
        title='Gold Price Analysis & AI Projection',
        xaxis_title='Date',
        yaxis_title='Price (SEK/g)',
        template='plotly_dark', 
        hovermode='x unified',
        width=900,
        height=500
    )
    fig.show()
except NameError:
    print("Visualization dependencies are uninitialized due to a previous block error.")



# COMMAND ----------


import plotly.graph_objects as go

try:
    # Compact Style View
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df_combined['ds'], y=df_combined['y'], name='Actual', line_color='#FFD700'))
    fig2.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name='AI', line=dict(dash='dot', color='#00CED1')))

    fig2.update_layout(
        height=300, width=500,
        margin=dict(l=10, r=10, t=30, b=10),
        template='plotly_dark',
        title="Gold Price Forecast",
        legend=dict(orientation="h", y=1.1)
    )
    display(fig2)
except NameError:
    print("Cannot render native display components without clean dataframes.")