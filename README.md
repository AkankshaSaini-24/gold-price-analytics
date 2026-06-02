# gold-price-analytics
A Databricks project tracking daily gold prices in Sweden (SEK) to find the best time to buy. The Python script connects to a live market API, structures historical records, and applies a machine learning model to estimate whether prices will rise or fall over the next 30 days, generating automated "BUY" or "WAIT" market recommendations. 

# Gold Price Tracker & Future Predictor

This is a simple project built in Databricks to help track daily gold prices in Sweden (SEK) and figure out the best time to buy. 

## What it Does:
1. **Gets Live Prices:** It connects to a financial API to see the exact price of 1 gram of gold today.
2. **Checks History:** It opens a file with gold prices from past months.
3. **Gives Advice:** It compares today's price to the past. If the price grew too much (over 15%), it tells you **"WAIT"**. If the price is stable, it tells you **"BUY"**.
4. **Predicts the Future:** It uses an AI tool called Meta Prophet to guess what the gold price will look like for the next 30 days.
5. **Shows a Graph:** It creates a beautiful dark chart showing actual past prices and a dotted line for the AI prediction.

## Tools Used:
* **Databricks:** The cloud workspace where the code runs.
* **Python:** The programming language used to write the logic.
* **Requests & JSON:** To fetch and handle the data safely.
* **Meta Prophet:** The smart library used for predicting the future price trends.
* **Plotly:** The tool that creates the interactive charts.

## For Security:
The actual API password (key) is hidden using environment variables so that nobody can see it

## How to Run It:
1. Install the predictor tool by running this line in Databricks:
   `%pip install prophet`
2. Set your secret API key in your private workspace.
3. Run the code from top to bottom to see the daily recommendations and the future price chart!
