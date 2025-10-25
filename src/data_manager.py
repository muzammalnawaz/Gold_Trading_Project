import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os
import glob

class DataManager:
    def __init__(self, data_folder="../data/raw_csv_files/"):
        self.data_folder = data_folder
        os.makedirs(data_folder, exist_ok=True)
    
    def download_latest_data(self, symbol="GC=F", days_back=7):
        """Download latest gold data"""
        try:
            # Download from Yahoo Finance (for demo - use your actual data source)
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)
            
            ticker = yf.Ticker(symbol)
            data = ticker.history(period="7d", interval="1m")
            
            if data.empty:
                print("No new data available")
                return False
            
            # Convert to your CSV format
            formatted_data = pd.DataFrame({
                'Date': data.index.date,
                'Time': data.index.time,
                'Open': data['Open'],
                'High': data['High'],
                'Low': data['Low'],
                'Close': data['Close'],
                'Volume': data['Volume']
            })
            
            # Save to CSV
            filename = f"gold_data_{datetime.now().strftime('%Y%m%d')}.csv"
            filepath = os.path.join(self.data_folder, filename)
            formatted_data.to_csv(filepath, index=False)
            
            print(f"✅ Latest data saved to {filepath}")
            return True
            
        except Exception as e:
            print(f"❌ Data download failed: {e}")
            return False
    
    def merge_csv_files(self):
        """Merge all CSV files and remove duplicates"""
        try:
            csv_files = [f for f in os.listdir(self.data_folder) if f.endswith('.csv')]
            
            if not csv_files:
                print("No CSV files found")
                return False
            
            all_data = []
            for file in csv_files:
                df = pd.read_csv(os.path.join(self.data_folder, file))
                # Handle different date/time formats
                if 'Date Time' in df.columns:
                    df['DateTime'] = pd.to_datetime(df['Date Time'])
                elif 'Date' in df.columns and 'Time' in df.columns:
                    df['DateTime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str))
                all_data.append(df)
            
            # Combine and remove duplicates
            combined = pd.concat(all_data, ignore_index=True)
            combined = combined.drop_duplicates(subset=['DateTime']).sort_values('DateTime')
            
            # Save cleaned data
            output_file = os.path.join(self.data_folder, "master_data.csv")
            combined.to_csv(output_file, index=False)
            
            print(f"✅ Merged data saved to {output_file}")
            return True
            
        except Exception as e:
            print(f"❌ Data merge failed: {e}")
            return False

if __name__ == "__main__":
    manager = DataManager()
    manager.download_latest_data()
    manager.merge_csv_files()