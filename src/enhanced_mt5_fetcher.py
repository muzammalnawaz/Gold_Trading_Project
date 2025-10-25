"""
enhanced_mt5_fetcher.py
-----------------------
Enhanced MT5 data fetcher for gold trading system with data conversion
and gap filling capabilities.
"""

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import pytz
import MetaTrader5 as mt5
import numpy as np
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class EnhancedMT5DataFetcher:
    def __init__(self, 
                 terminal_path: Optional[str] = None,
                 login: Optional[int] = None, 
                 password: Optional[str] = None,
                 server: Optional[str] = None,
                 timezone_str: str = "Asia/Dubai"):
        """
        Initialize enhanced MT5 data fetcher
        
        Args:
            terminal_path: Path to MT5 terminal executable
            login: MT5 login (if not already logged in)
            password: MT5 password
            server: MT5 server name
            timezone_str: Local timezone for data conversion
        """
        self.terminal_path = terminal_path
        self.login = login
        self.password = password
        self.server = server
        self.timezone = pytz.timezone(timezone_str)
        self.is_initialized = False
        self.symbol_cache = {}
        
    def initialize(self) -> bool:
        """Initialize MT5 connection"""
        try:
            if self.terminal_path:
                if self.login:
                    success = mt5.initialize(
                        path=self.terminal_path,
                        login=self.login,
                        password=self.password,
                        server=self.server
                    )
                else:
                    success = mt5.initialize(path=self.terminal_path)
            else:
                if self.login:
                    success = mt5.initialize(
                        login=self.login,
                        password=self.password,
                        server=self.server
                    )
                else:
                    success = mt5.initialize()
            
            if not success:
                error = mt5.last_error()
                print(f"MT5 initialization failed: {error}")
                return False
            
            self.is_initialized = True
            version = mt5.version()
            print(f"MT5 initialized successfully. Version: {version}")
            
            # Get terminal info
            terminal_info = mt5.terminal_info()
            if terminal_info:
                print(f"Terminal: {terminal_info.path}")
                print(f"Connected: {terminal_info.connected}")
            
            return True
            
        except Exception as e:
            print(f"Error initializing MT5: {e}")
            return False
    
    def shutdown(self):
        """Shutdown MT5 connection"""
        if self.is_initialized:
            mt5.shutdown()
            self.is_initialized = False
            print("MT5 connection closed")
    
    def find_gold_symbols(self) -> List[str]:
        """Find available gold symbols"""
        if not self.is_initialized:
            raise RuntimeError("MT5 not initialized")
        
        symbols = mt5.symbols_get()
        if not symbols:
            return []
        
        gold_symbols = []
        for symbol in symbols:
            name = symbol.name.upper()
            if any(pattern in name for pattern in ['GOLD', 'XAU', 'AU']):
                if any(currency in name for currency in ['USD', 'EUR', 'GBP']):
                    gold_symbols.append(symbol.name)
        
        return sorted(gold_symbols)
    
    def select_symbol(self, symbol: str) -> bool:
        """Ensure symbol is available and selected"""
        if not self.is_initialized:
            raise RuntimeError("MT5 not initialized")
        
        # Check if symbol exists
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"Symbol '{symbol}' not found")
            return False
        
        # Select symbol if not visible
        if not symbol_info.visible:
            if not mt5.symbol_select(symbol, True):
                error = mt5.last_error()
                print(f"Failed to select symbol '{symbol}': {error}")
                return False
        
        self.symbol_cache[symbol] = symbol_info
        return True
    
    def fetch_historical_data(self, 
                            symbol: str,
                            start_date: Optional[datetime] = None,
                            end_date: Optional[datetime] = None,
                            bars: Optional[int] = None,
                            timeframe = mt5.TIMEFRAME_M1) -> Optional[pd.DataFrame]:
        """
        Fetch historical data from MT5
        
        Args:
            symbol: Trading symbol
            start_date: Start date (UTC)
            end_date: End date (UTC) 
            bars: Number of bars to fetch (if specified, ignores dates)
            timeframe: MT5 timeframe
            
        Returns:
            DataFrame with OHLC data
        """
        if not self.is_initialized:
            raise RuntimeError("MT5 not initialized")
        
        if not self.select_symbol(symbol):
            return None
        
        try:
            if bars:
                # Fetch last N bars
                rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
            else:
                # Fetch date range
                if not start_date:
                    start_date = datetime.now(timezone.utc) - timedelta(days=7)
                if not end_date:
                    end_date = datetime.now(timezone.utc)
                
                rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
            
            if rates is None or len(rates) == 0:
                error = mt5.last_error()
                print(f"No data retrieved: {error}")
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame(rates)
            
            # Convert time to datetime
            df['DateTime'] = pd.to_datetime(df['time'], unit='s', utc=True)
            
            # Rename columns to match your system
            df = df.rename(columns={
                'open': 'Open',
                'high': 'High', 
                'low': 'Low',
                'close': 'Close',
                'tick_volume': 'TickVolume',
                'real_volume': 'Volume'
            })
            
            # Select required columns
            columns_to_keep = ['DateTime', 'Open', 'High', 'Low', 'Close']
            if 'Volume' in df.columns:
                columns_to_keep.append('Volume')
            if 'TickVolume' in df.columns:
                columns_to_keep.append('TickVolume')
                
            df = df[columns_to_keep]
            
            # Convert to local timezone for Date and Time columns
            df['DateTime_Local'] = df['DateTime'].dt.tz_convert(self.timezone)
            
            # Create separate Date and Time columns (matching your CSV format)
            df['Date'] = df['DateTime_Local'].dt.strftime('%Y.%m.%d')
            df['Time'] = df['DateTime_Local'].dt.strftime('%H:%M')
            
            # Reorder columns to match your CSV format
            final_columns = ['Date', 'Time', 'Open', 'High', 'Low', 'Close']
            if 'Volume' in df.columns:
                final_columns.append('Volume')
            
            df_final = df[final_columns].copy()
            
            # Sort by datetime
            df_final = df_final.sort_values(['Date', 'Time']).reset_index(drop=True)
            
            print(f"Retrieved {len(df_final)} bars for {symbol}")
            return df_final
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def detect_data_gaps(self, df: pd.DataFrame, 
                        max_gap_minutes: int = 5) -> List[Tuple[datetime, datetime]]:
        """
        Detect gaps in 1-minute data
        
        Args:
            df: DataFrame with DateTime column
            max_gap_minutes: Maximum allowed gap in minutes
            
        Returns:
            List of gap periods (start, end)
        """
        if 'DateTime' not in df.columns:
            # Reconstruct DateTime from Date and Time
            df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], 
                                          format='%Y.%m.%d %H:%M')
        
        df_sorted = df.sort_values('DateTime').reset_index(drop=True)
        gaps = []
        
        for i in range(1, len(df_sorted)):
            current_time = df_sorted.iloc[i]['DateTime']
            previous_time = df_sorted.iloc[i-1]['DateTime']
            
            time_diff = (current_time - previous_time).total_seconds() / 60
            
            if time_diff > max_gap_minutes:
                gaps.append((previous_time, current_time))
        
        return gaps
    
    def fill_data_gaps(self, existing_df: pd.DataFrame, 
                      symbol: str, 
                      max_gap_minutes: int = 5) -> pd.DataFrame:
        """
        Fill data gaps by fetching missing data from MT5
        
        Args:
            existing_df: Existing DataFrame with gaps
            symbol: Trading symbol
            max_gap_minutes: Maximum gap to consider for filling
            
        Returns:
            DataFrame with gaps filled
        """
        if not self.is_initialized:
            print("MT5 not initialized, cannot fill gaps")
            return existing_df
        
        # Detect gaps
        gaps = self.detect_data_gaps(existing_df, max_gap_minutes)
        
        if not gaps:
            print("No significant gaps detected")
            return existing_df
        
        print(f"Found {len(gaps)} gaps to fill")
        
        # Fetch data for each gap
        gap_data_frames = []
        
        for gap_start, gap_end in gaps:
            print(f"Filling gap: {gap_start} to {gap_end}")
            
            # Add some buffer around the gap
            fetch_start = gap_start - timedelta(minutes=5)
            fetch_end = gap_end + timedelta(minutes=5)
            
            # Convert to UTC for MT5
            fetch_start_utc = fetch_start.tz_localize(self.timezone).astimezone(timezone.utc)
            fetch_end_utc = fetch_end.tz_localize(self.timezone).astimezone(timezone.utc)
            
            gap_data = self.fetch_historical_data(
                symbol=symbol,
                start_date=fetch_start_utc,
                end_date=fetch_end_utc
            )
            
            if gap_data is not None:
                gap_data_frames.append(gap_data)
        
        # Combine all data
        all_frames = [existing_df] + gap_data_frames
        combined_df = pd.concat(all_frames, ignore_index=True)
        
        # Remove duplicates and sort
        combined_df['DateTime_Check'] = pd.to_datetime(
            combined_df['Date'] + ' ' + combined_df['Time'], 
            format='%Y.%m.%d %H:%M'
        )
        
        combined_df = combined_df.drop_duplicates(subset=['DateTime_Check'])
        combined_df = combined_df.sort_values('DateTime_Check')
        combined_df = combined_df.drop('DateTime_Check', axis=1).reset_index(drop=True)
        
        print(f"Data combined: {len(combined_df)} total bars")
        return combined_df
    
    def save_to_csv(self, df: pd.DataFrame, filepath: str, 
                   append_mode: bool = False) -> bool:
        """
        Save DataFrame to CSV in the correct format
        
        Args:
            df: DataFrame to save
            filepath: Output file path
            append_mode: Whether to append to existing file
            
        Returns:
            Success status
        """
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            if append_mode and os.path.exists(filepath):
                # Read existing data to avoid duplicates
                existing_df = pd.read_csv(filepath)
                combined_df = pd.concat([existing_df, df], ignore_index=True)
                
                # Remove duplicates based on Date and Time
                combined_df = combined_df.drop_duplicates(subset=['Date', 'Time'])
                
                # Sort by date and time
                combined_df['DateTime_Sort'] = pd.to_datetime(
                    combined_df['Date'] + ' ' + combined_df['Time'], 
                    format='%Y.%m.%d %H:%M'
                )
                combined_df = combined_df.sort_values('DateTime_Sort')
                combined_df = combined_df.drop('DateTime_Sort', axis=1)
                
                # Save without index
                combined_df.to_csv(filepath, index=False)
                print(f"Data appended and saved to {filepath} ({len(combined_df)} total rows)")
            else:
                # Save new file
                df.to_csv(filepath, index=False)
                print(f"Data saved to {filepath} ({len(df)} rows)")
            
            return True
            
        except Exception as e:
            print(f"Error saving to CSV: {e}")
            return False
    
    def update_data_since_date(self, symbol: str, 
                              last_date: str, 
                              output_file: str,
                              existing_csv_path: Optional[str] = None) -> bool:
        """
        Update data from a specific date onwards
        
        Args:
            symbol: Trading symbol
            last_date: Last date in format 'YYYY.MM.DD'
            output_file: Output CSV file path
            existing_csv_path: Path to existing CSV file
            
        Returns:
            Success status
        """
        try:
            # Parse last date
            last_datetime = datetime.strptime(last_date, '%Y.%m.%d')
            last_datetime = self.timezone.localize(last_datetime)
            
            # Fetch data from last date to now
            start_utc = last_datetime.astimezone(timezone.utc)
            end_utc = datetime.now(timezone.utc)
            
            print(f"Fetching data from {last_datetime} to now...")
            new_data = self.fetch_historical_data(
                symbol=symbol,
                start_date=start_utc,
                end_date=end_utc
            )
            
            if new_data is None or len(new_data) == 0:
                print("No new data available")
                return False
            
            # If existing CSV provided, combine data
            if existing_csv_path and os.path.exists(existing_csv_path):
                print(f"Loading existing data from {existing_csv_path}")
                existing_data = pd.read_csv(existing_csv_path)
                
                # Fill any gaps in the existing data
                combined_data = self.fill_data_gaps(existing_data, symbol)
                
                # Add new data
                all_data = pd.concat([combined_data, new_data], ignore_index=True)
                
                # Remove duplicates
                all_data = all_data.drop_duplicates(subset=['Date', 'Time'])
                
                # Sort
                all_data['DateTime_Sort'] = pd.to_datetime(
                    all_data['Date'] + ' ' + all_data['Time'], 
                    format='%Y.%m.%d %H:%M'
                )
                all_data = all_data.sort_values('DateTime_Sort')
                final_data = all_data.drop('DateTime_Sort', axis=1)
            else:
                final_data = new_data
            
            # Save updated data
            return self.save_to_csv(final_data, output_file)
            
        except Exception as e:
            print(f"Error updating data: {e}")
            return False


def main():
    """Main function for command line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced MT5 Gold Data Fetcher")
    parser.add_argument("--symbol", default="GOLD", help="Trading symbol")
    parser.add_argument("--bars", type=int, help="Number of bars to fetch")
    parser.add_argument("--days", type=int, help="Number of days to fetch")
    parser.add_argument("--from-date", help="Start date (YYYY.MM.DD)")
    parser.add_argument("--to-date", help="End date (YYYY.MM.DD)")
    parser.add_argument("--update-since", help="Update data since date (YYYY.MM.DD)")
    parser.add_argument("--existing-csv", help="Path to existing CSV file")
    parser.add_argument("--output", default="gold_data_updated.csv", help="Output CSV file")
    parser.add_argument("--fill-gaps", action="store_true", help="Fill data gaps")
    parser.add_argument("--timezone", default="Asia/Dubai", help="Local timezone")
    
    args = parser.parse_args()
    
    # Initialize fetcher
    fetcher = EnhancedMT5DataFetcher(timezone_str=args.timezone)
    
    if not fetcher.initialize():
        print("Failed to initialize MT5")
        return 1
    
    try:
        # Find gold symbols if symbol not found
        if not fetcher.select_symbol(args.symbol):
            print(f"Symbol {args.symbol} not found. Available gold symbols:")
            gold_symbols = fetcher.find_gold_symbols()
            for sym in gold_symbols[:10]:  # Show first 10
                print(f"  {sym}")
            return 1
        
        # Handle different modes
        if args.update_since:
            # Update mode
            success = fetcher.update_data_since_date(
                symbol=args.symbol,
                last_date=args.update_since,
                output_file=args.output,
                existing_csv_path=args.existing_csv
            )
            if not success:
                return 1
                
        else:
            # Regular fetch mode
            if args.bars:
                data = fetcher.fetch_historical_data(
                    symbol=args.symbol,
                    bars=args.bars
                )
            elif args.days:
                end_date = datetime.now(timezone.utc)
                start_date = end_date - timedelta(days=args.days)
                data = fetcher.fetch_historical_data(
                    symbol=args.symbol,
                    start_date=start_date,
                    end_date=end_date
                )
            elif args.from_date and args.to_date:
                start_date = datetime.strptime(args.from_date, '%Y.%m.%d')
                end_date = datetime.strptime(args.to_date, '%Y.%m.%d')
                
                # Convert to UTC
                local_tz = pytz.timezone(args.timezone)
                start_utc = local_tz.localize(start_date).astimezone(timezone.utc)
                end_utc = local_tz.localize(end_date).astimezone(timezone.utc)
                
                data = fetcher.fetch_historical_data(
                    symbol=args.symbol,
                    start_date=start_utc,
                    end_date=end_utc
                )
            else:
                # Default: last 7 days
                data = fetcher.fetch_historical_data(
                    symbol=args.symbol,
                    bars=10000
                )
            
            if data is None:
                print("Failed to fetch data")
                return 1
            
            # Fill gaps if requested
            if args.fill_gaps:
                print("Checking for data gaps...")
                data = fetcher.fill_data_gaps(data, args.symbol)
            
            # Save data
            if not fetcher.save_to_csv(data, args.output):
                return 1
        
        print("Data fetch completed successfully")
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
        
    finally:
        fetcher.shutdown()


if __name__ == "__main__":
    exit(main())