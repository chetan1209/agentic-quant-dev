import os
import pandas as pd
import glob

# --- CONFIG ---
input_dir = "iexdownloaderparser/data/book_snapshots"
output_dir = "parquet_files"
os.makedirs(output_dir, exist_ok=True)

# --- HELPER FUNCTION ---
def process_csv(file_path, columns_map):
    """
    Reads a CSV and returns a DataFrame with only the selected columns renamed.
    :param file_path: path to CSV file
    :param columns_map: dict {original_column_name: new_column_name}
    """
    print(f"Processing {file_path} ...")
    df = pd.read_csv(file_path, nrows=None)
    cols_to_keep = [col for col in columns_map if col in df.columns]
    df = df[cols_to_keep].copy()
    df.rename(columns={col: columns_map[col] for col in cols_to_keep}, inplace=True)
    return df

# --- PROCESS ALL CSV FILES ---
csv_files = glob.glob(os.path.join(input_dir, "*.csv.gz"))

for csv_file in csv_files:
    # Define column mappings for this file
    if "trades" in csv_file:
        columns_map = {
            "COLLECTION_TIME": "packet_timestamp",
            "MESSAGE_ID": "message_timestamp",
            "SYMBOL": "symbol",
            "SIZE": "size",
            "PRICE": "price"
        }
    elif "book_updates" in csv_file:
        columns_map = {
            "COLLECTION_TIME": "packet_timestamp",
            "MESSAGE_ID": "message_timestamp",
            "SYMBOL": "symbol",
            "BID_PRICE": "bid_price",
            "BID_SIZE": "bid_size",
            "ASK_PRICE": "ask_price",
            "ASK_SIZE": "ask_size"
        }
    else:
        print(f"Skipping unrecognized CSV: {csv_file}")
        continue

    df = process_csv(csv_file, columns_map)

    symbols = df["symbol"].unique()
    for sym in symbols:
        df_sym = df[df["symbol"] == sym]
        file_name = f"{sym}.parquet"
        file_path = os.path.join(output_dir, file_name)
        df_sym.to_parquet(file_path, index=False)
        print(f"  → Wrote {len(df_sym)} rows for {sym} → {file_path}")

print("All files processed successfully!")