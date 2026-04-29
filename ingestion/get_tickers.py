import json
import os
import dotenv
import yfinance as yf
import pandas as pd
import re
import requests
import time


dotenv.load_dotenv()

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
NCSA_API_KEY = os.getenv("NCSA_API_KEY")



def fetch_insider_sentiment(symbol):
    url = "https://finnhub.io/api/v1/stock/insider-sentiment"

    params = {
        "symbol": symbol,
        "from": "2020-01-01",
        "to": "2026-01-01",
        "token": FINNHUB_API_KEY
    }

    r = requests.get(url, params=params)
    data = r.json().get("data", [])

    rows = []
    for d in data:
        rows.append({
            "ticker": symbol,
            "year": d["year"],
            "month": d["month"],
            "mspr": d["mspr"],
            "change": d["change"]
        })

    return rows


def build_cache():
    df = pd.read_csv("ticker_universe.csv")
    universe_tickers = df.iloc[:, 0].dropna().tolist()
    

    if os.path.exists("sentiment_cache.csv"):
        existing_df = pd.read_csv("sentiment_cache.csv")
    else:
        existing_df = pd.DataFrame(columns=["ticker", "year", "month", "mspr", "change"])


    all_rows = []

    for i, t in enumerate(universe_tickers):
        if not validate_ticker(t):
            continue

        try:
            print(f"{i+1}/{len(universe_tickers)} {t}")

            rows = fetch_insider_sentiment(t)
            all_rows.extend(rows)

        except Exception as e:
            print("Error:", t, e)

        time.sleep(1.1)  # rate limit safety


    new_df = pd.DataFrame(all_rows)
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["ticker", "year", "month"])


    combined.to_csv("sentiment_cache.csv", index=False)





def summarize_cache():
    df = pd.read_csv("sentiment_cache.csv")
    features = []

    for ticker, g in df.groupby("ticker"):
        g = g.sort_values(["year", "month"])

        mspr_avg = g["mspr"].mean()

        last_3 = g.tail(3)["mspr"].mean()
        mspr_trend = last_3 - mspr_avg

        insider_change = g["change"].abs().sum()

        features.append({
            "ticker": ticker,
            "mspr_avg": mspr_avg,
            "mspr_trend": mspr_trend,
            "insider_change": insider_change
        })

    pd.DataFrame(features).to_csv("sentiment_summary.csv", index=False)


def get_top50():
    df = pd.read_csv("sentiment_summary.csv")

    df["score"] = (
        0.5 * df["mspr_avg"] +
        0.3 * df["mspr_trend"] +
        0.2 * df["insider_change"] / df["insider_change"].max()
    )

    return df.sort_values("score", ascending=False).head(50)


def format_for_llm(df):
    lines = []

    for _, r in df.iterrows():
        activity = ""

        if r["insider_change"] >= 1_000_000:
            activity = "high"
        elif r["insider_change"] >= 100_000:
            activity = "medium"
        else:
            activity = "low"


        lines.append(
            f"{r['ticker']}: "
            f"mspr_avg={r['mspr_avg']:.2f}, "
            f"mspr_trend={r['mspr_trend']:.2f}, "
            f"activity={activity}"
        )


    return "\n".join(lines)




def get_stock_tickers(llm_input):
    url = "https://chat.illinois.edu/api/chat-api/chat"
    headers = {
        'Content-Type': 'application/json'
    }

    prompt = f"""
        You are a quantitative development assistant.

        Below is a list of stock tickers with insider sentiment data:

        {llm_input}

        Select 10 tickers that:
        - have strong insider sentiment (high mspr_avg)
        - have improving trends (positive mspr_trend)
        - maintain reasonable diversification

        Return ONLY a JSON list like:
        ["AAPL", "MSFT", "NVDA"]

        No explanation.
        """


    data = {
        "model": "gemma3:27b",
        "messages": [
            {
            "role": "user",
            "content": prompt
            }
        ],
        "api_key": f"{NCSA_API_KEY}",
        "course_name": "IE-421-Project",
        "stream": False,
        "temperature": 0.1,
        "retrieval_only": False
    }




    try:
        response = requests.post(url, headers=headers, json=data)

        raw = response.json()

        message = raw.get("message", "")

        # remove markdown wrappers
        message = message.replace("```json", "").replace("```", "").strip()

        # extract JSON array safely
        match = re.search(r"\[[^\]]*\]", message)
        if not match:
            raise ValueError(f"No JSON array found in message: {message}")

        tickers = json.loads(match.group(0))
        return tickers

    except Exception as e:
        print("Error:", e)
        print("Raw response:", response.text)
        return []



def validate_ticker(ticker):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return "symbol" in info
    except:
        return False




# Only run occassionally 
# build_cache()

summarize_cache()

top50 = get_top50()
print(f"top 50: {top50}")

llm_input = format_for_llm(top50)


final_tickers = get_stock_tickers(llm_input)
print("Final Tickers:", final_tickers)

pd.DataFrame(final_tickers, columns=["ticker"]).to_csv("final_tickers.csv", index=False)





print("done")



# Old pipeline
# raw_tickers = get_stock_tickers()
# print(raw_tickers)


# final_tickers = []

# for ticker in raw_tickers:
#     if validate_ticker:
#         final_tickers.append(ticker)



# ticker_df = pd.DataFrame(final_tickers, columns=["ticker"])
# ticker_df.to_csv("final_tickers.csv", index=False)

# print(f"Final Tickers: {final_tickers}")