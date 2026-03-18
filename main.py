"""
main.py
=======
Orchestration script for the Crypto Historical Data Retrieval assessment.

What it does
------------
1. Fetches daily OHLC data for 5 top-traded crypto pairs via the Binance API
   (no API key required).
2. Calculates all required historical / forward-looking metrics.
3. Exports an Excel workbook with one sheet per crypto pair plus a
   "Combined" sheet used for ML training.
4. Trains the ML model (train_model) and runs a sample prediction
   (predict_outcomes) using the last row of available data.

Usage
-----
    python main.py

Output
------
    crypto_historical_data.xlsx   ← Excel workbook
"""

import os
import pandas as pd

from crypto_data import fetch_crypto_data, calculate_metrics
from ml_model import train_model, predict_outcomes

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Top-traded pairs.  Format: "BASE/QUOTE" (USD is mapped → USDT internally).
CRYPTO_PAIRS = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "SOL/USDT",
    "XRP/USDT",
]

START_DATE = "2022-01-01"   # ~2+ years of daily data
VARIABLE1 = 7               # look-back days for historical metrics
VARIABLE2 = 5               # look-forward days for future metrics

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "crypto_historical_data.xlsx")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    all_dfs = []

    # -----------------------------------------------------------------------
    # Step 1 & 2 – Fetch + compute metrics for each pair
    # -----------------------------------------------------------------------
    for pair in CRYPTO_PAIRS:
        print(f"\n{'='*60}")
        print(f"  Processing {pair} …")
        print(f"{'='*60}")

        try:
            raw_df = fetch_crypto_data(crypto_pair=pair, start_date=START_DATE)
            print(f"  Fetched {len(raw_df)} rows  ({raw_df['Date'].iloc[0]} → {raw_df['Date'].iloc[-1]})")

            metrics_df = calculate_metrics(raw_df, variable1=VARIABLE1, variable2=VARIABLE2)
            metrics_df["Pair"] = pair          # tag rows with the pair name
            all_dfs.append((pair, metrics_df))

            # Quick sanity print
            print(f"  Metrics computed.  Columns: {list(metrics_df.columns)}")

        except Exception as exc:
            print(f"  ERROR for {pair}: {exc}")

    if not all_dfs:
        print("No data retrieved. Exiting.")
        return

    # -----------------------------------------------------------------------
    # Step 3 – Export to Excel (one sheet per pair + Combined sheet)
    # -----------------------------------------------------------------------
    print(f"\nWriting Excel workbook → {OUTPUT_FILE}")

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        combined_frames = []

        for pair, df in all_dfs:
            sheet_name = pair.replace("/", "_")[:31]   # Excel sheet name limit
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            combined_frames.append(df)

            # Auto-fit column widths (best-effort)
            ws = writer.sheets[sheet_name]
            for col_cells in ws.columns:
                max_len = max(
                    (len(str(cell.value)) for cell in col_cells if cell.value is not None),
                    default=10,
                )
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 2, 30)

        # Combined sheet (used for ML)
        combined_df = pd.concat(combined_frames, ignore_index=True)
        combined_df.to_excel(writer, sheet_name="Combined", index=False)

    print(f"Excel workbook saved: {OUTPUT_FILE}")

    # -----------------------------------------------------------------------
    # Step 4 – Machine Learning: train & predict
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  Training ML model …")
    print("="*60)

    model_bundle = train_model(
        combined_df,
        variable1=VARIABLE1,
        variable2=VARIABLE2,
        test_size=0.2,
    )

    # Demo prediction: use the last available row's feature values
    sample_row = combined_df[
        [
            f"Days_Since_High_Last_{VARIABLE1}_Days",
            f"%_Diff_From_High_Last_{VARIABLE1}_Days",
            f"Days_Since_Low_Last_{VARIABLE1}_Days",
            f"%_Diff_From_Low_Last_{VARIABLE1}_Days",
        ]
    ].dropna().iloc[-1]

    print("\nRunning sample prediction with the latest available data point …")
    prediction = predict_outcomes(
        model_bundle=model_bundle,
        days_since_high=sample_row[f"Days_Since_High_Last_{VARIABLE1}_Days"],
        pct_diff_from_high=sample_row[f"%_Diff_From_High_Last_{VARIABLE1}_Days"],
        days_since_low=sample_row[f"Days_Since_Low_Last_{VARIABLE1}_Days"],
        pct_diff_from_low=sample_row[f"%_Diff_From_Low_Last_{VARIABLE1}_Days"],
    )

    print("\nAll done!")
    return model_bundle, prediction


if __name__ == "__main__":
    main()
