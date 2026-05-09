import pandas as pd


# trades = pd.read_csv("./iexdownloaderparser/data/book_snapshots/20220801_trades.csv.gz", nrows=1000)

# print("Reading raw data: _______________________________________________________________________________")
# print(trades.head())




print("Reading parquet file: _______________________________________________________________________________")
parquet_file = pd.read_parquet("./parquet_files/AAPL_trades.parquet")
print(parquet_file.head())
print(parquet_file.info())