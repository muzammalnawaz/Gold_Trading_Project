import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import glob
import os
from scipy.signal import find_peaks, argrelextrema
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class AdvancedGoldTradingAnalyzer:
    def __init__(self, data_folder_path):
        self.data_folder_path = data_folder_path
        self.df = None
        self.support_resistance_levels = {}
        self.liquidity_zones = {}
        self.market_structure = {}
        self.fair_value_gaps = []
        self.order_blocks = []
        self.inducements = []
        
    def load_and_combine_data(self):
        """Enhanced data loading with better error handling"""
        csv_files = glob.glob(os.path.join(self.data_folder_path, "*.csv"))
        
        if not csv_files:
            raise FileNotFoundError("No CSV files found in the specified folder")
        
        dataframes = []
        for file in csv_files:
            print(f"Loading file: {os.path.basename(file)}")
            try:
                df_temp = pd.read_csv(file)
                
                # Handle different date/time formats
                if 'Date' in df_temp.columns and 'Time' in df_temp.columns:
                    # Your format: YYYY.MM.DD and H:MM
                    df_temp['Date'] = df_temp['Date'].astype(str)
                    df_temp['Time'] = df_temp['Time'].astype(str)
                    
                    # Clean and standardize date format
                    df_temp['Date'] = df_temp['Date'].str.replace('.', '-')
                    
                    # Ensure time has leading zeros
                    def format_time(time_str):
                        if ':' in time_str:
                            parts = time_str.split(':')
                            hour = parts[0].zfill(2)
                            minute = parts[1].zfill(2)
                            return f"{hour}:{minute}"
                        return time_str
                    
                    df_temp['Time'] = df_temp['Time'].apply(format_time)
                    
                    # Combine Date and Time
                    df_temp['DateTime'] = pd.to_datetime(
                        df_temp['Date'] + ' ' + df_temp['Time'], 
                        format='%Y-%m-%d %H:%M', 
                        errors='coerce'
                    )
                
                elif 'DateTime' in df_temp.columns:
                    df_temp['DateTime'] = pd.to_datetime(df_temp['DateTime'], errors='coerce')
                
                # Remove invalid datetime rows
                df_temp = df_temp.dropna(subset=['DateTime'])
                
                # Ensure OHLC columns are numeric
                for col in ['Open', 'High', 'Low', 'Close']:
                    if col in df_temp.columns:
                        df_temp[col] = pd.to_numeric(df_temp[col], errors='coerce')
                
                # Remove rows with invalid OHLC data
                df_temp = df_temp.dropna(subset=['Open', 'High', 'Low', 'Close'])
                
                if len(df_temp) > 0:
                    dataframes.append(df_temp)
                    print(f"Successfully loaded {len(df_temp)} rows")
                    
            except Exception as e:
                print(f"Error loading {os.path.basename(file)}: {str(e)}")
                continue
        
        if not dataframes:
            raise ValueError("No valid data could be loaded")
        
        # Combine all dataframes
        self.df = pd.concat(dataframes, ignore_index=True)
        
        # Remove duplicates and sort
        self.df = self.df.drop_duplicates(subset=['DateTime']).sort_values('DateTime').reset_index(drop=True)
        
        # Add additional time-based features
        self.df['Hour'] = self.df['DateTime'].dt.hour
        self.df['DayOfWeek'] = self.df['DateTime'].dt.dayofweek
        self.df['Month'] = self.df['DateTime'].dt.month
        
        print(f"Final dataset: {len(self.df)} records from {self.df['DateTime'].min()} to {self.df['DateTime'].max()}")
        return self.df
    
    def identify_market_structure(self, df, lookback=20):
        """
        Identify market structure: Higher Highs, Lower Lows, etc.
        """
        df = df.copy()
        
        # Find swing highs and lows
        highs_idx = argrelextrema(df['High'].values, np.greater, order=lookback)[0]
        lows_idx = argrelextrema(df['Low'].values, np.less, order=lookback)[0]
        
        swing_highs = [(df.iloc[i]['DateTime'], df.iloc[i]['High'], i) for i in highs_idx]
        swing_lows = [(df.iloc[i]['DateTime'], df.iloc[i]['Low'], i) for i in lows_idx]
        
        # Determine market structure
        structure_info = {
            'swing_highs': swing_highs,
            'swing_lows': swing_lows,
            'trend': self._determine_trend(swing_highs, swing_lows),
            'last_major_high': swing_highs[-1] if swing_highs else None,
            'last_major_low': swing_lows[-1] if swing_lows else None
        }
        
        self.market_structure = structure_info
        return structure_info
    
    def _determine_trend(self, swing_highs, swing_lows):
        """Determine overall trend based on swing points"""
        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return 'SIDEWAYS'
        
        recent_highs = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs
        recent_lows = swing_lows[-3:] if len(swing_lows) >= 3 else swing_lows
        
        # Check for higher highs and higher lows (uptrend)
        hh = all(recent_highs[i][1] > recent_highs[i-1][1] for i in range(1, len(recent_highs)))
        hl = all(recent_lows[i][1] > recent_lows[i-1][1] for i in range(1, len(recent_lows)))
        
        # Check for lower highs and lower lows (downtrend)
        lh = all(recent_highs[i][1] < recent_highs[i-1][1] for i in range(1, len(recent_highs)))
        ll = all(recent_lows[i][1] < recent_lows[i-1][1] for i in range(1, len(recent_lows)))
        
        if hh and hl:
            return 'UPTREND'
        elif lh and ll:
            return 'DOWNTREND'
        else:
            return 'SIDEWAYS'
    
    def detect_fair_value_gaps(self, df, min_gap_pips=1.0):
        """
        Detect Fair Value Gaps (FVG) - areas where price moves too fast
        leaving unfilled gaps that may act as support/resistance
        """
        gaps = []
        
        for i in range(2, len(df)):
            current = df.iloc[i]
            previous = df.iloc[i-1]
            before_previous = df.iloc[i-2]
            
            # Bullish FVG: Current low > Previous high, gap exists
            if (current['Low'] > before_previous['High'] and 
                previous['High'] < before_previous['High'] and
                current['Low'] - before_previous['High'] >= min_gap_pips):
                
                gaps.append({
                    'type': 'bullish_fvg',
                    'start_time': before_previous['DateTime'],
                    'end_time': current['DateTime'],
                    'top': current['Low'],
                    'bottom': before_previous['High'],
                    'size': current['Low'] - before_previous['High'],
                    'filled': False,
                    'strength': (current['Low'] - before_previous['High']) / before_previous['High']
                })
            
            # Bearish FVG: Current high < Previous low, gap exists  
            elif (current['High'] < before_previous['Low'] and
                  previous['Low'] > before_previous['Low'] and
                  before_previous['Low'] - current['High'] >= min_gap_pips):
                
                gaps.append({
                    'type': 'bearish_fvg',
                    'start_time': before_previous['DateTime'],
                    'end_time': current['DateTime'],
                    'top': before_previous['Low'],
                    'bottom': current['High'],
                    'size': before_previous['Low'] - current['High'],
                    'filled': False,
                    'strength': (before_previous['Low'] - current['High']) / current['High']
                })
        
        # Mark gaps as filled if price revisits them
        for gap in gaps:
            for j in range(len(df)):
                candle = df.iloc[j]
                if candle['DateTime'] > gap['end_time']:
                    if gap['type'] == 'bullish_fvg':
                        if candle['Low'] <= gap['bottom']:
                            gap['filled'] = True
                            gap['filled_time'] = candle['DateTime']
                            break
                    else:  # bearish_fvg
                        if candle['High'] >= gap['top']:
                            gap['filled'] = True
                            gap['filled_time'] = candle['DateTime']
                            break
        
        self.fair_value_gaps = gaps
        return gaps
    
    def detect_order_blocks(self, df, lookback=10):
        """
        Detect Order Blocks - areas where smart money placed large orders
        These are the last opposing candles before strong moves
        """
        order_blocks = []
        
        # Find strong bullish moves
        for i in range(lookback, len(df) - 1):
            # Look for strong bullish candle
            current = df.iloc[i]
            next_candle = df.iloc[i + 1] if i + 1 < len(df) else current
            
            # Define strong move criteria
            body_size = abs(current['Close'] - current['Open'])
            candle_range = current['High'] - current['Low']
            
            # Strong bullish candle: large body, small wicks
            if (current['Close'] > current['Open'] and 
                body_size > candle_range * 0.7 and
                body_size > df['High'].iloc[i-5:i+1].std() * 2):
                
                # Find the last bearish candle before this move
                for j in range(i-1, max(0, i-lookback), -1):
                    prev_candle = df.iloc[j]
                    if prev_candle['Close'] < prev_candle['Open']:
                        order_blocks.append({
                            'type': 'bullish_ob',
                            'datetime': prev_candle['DateTime'],
                            'high': prev_candle['High'],
                            'low': prev_candle['Low'],
                            'open': prev_candle['Open'],
                            'close': prev_candle['Close'],
                            'strength': body_size / candle_range,
                            'confirmed_by': current['DateTime'],
                            'tested': False
                        })
                        break
            
            # Strong bearish candle
            elif (current['Close'] < current['Open'] and 
                  body_size > candle_range * 0.7 and
                  body_size > df['Low'].iloc[i-5:i+1].std() * 2):
                
                # Find the last bullish candle before this move
                for j in range(i-1, max(0, i-lookback), -1):
                    prev_candle = df.iloc[j]
                    if prev_candle['Close'] > prev_candle['Open']:
                        order_blocks.append({
                            'type': 'bearish_ob',
                            'datetime': prev_candle['DateTime'],
                            'high': prev_candle['High'],
                            'low': prev_candle['Low'],
                            'open': prev_candle['Open'],
                            'close': prev_candle['Close'],
                            'strength': body_size / candle_range,
                            'confirmed_by': current['DateTime'],
                            'tested': False
                        })
                        break
        
        # Check if order blocks have been tested
        for ob in order_blocks:
            for k in range(len(df)):
                test_candle = df.iloc[k]
                if test_candle['DateTime'] > ob['confirmed_by']:
                    if ob['type'] == 'bullish_ob':
                        if test_candle['Low'] <= ob['high'] and test_candle['High'] >= ob['low']:
                            ob['tested'] = True
                            ob['test_time'] = test_candle['DateTime']
                            break
                    else:  # bearish_ob
                        if test_candle['High'] >= ob['low'] and test_candle['Low'] <= ob['high']:
                            ob['tested'] = True
                            ob['test_time'] = test_candle['DateTime']
                            break
        
        self.order_blocks = order_blocks
        return order_blocks
    
    def detect_liquidity_sweeps_advanced(self, df, lookback=20, sweep_threshold=0.001):
        """
        Advanced liquidity sweep detection with multiple timeframe analysis
        """
        sweeps = []
        
        # Calculate recent highs and lows with more sophisticated logic
        df['rolling_high'] = df['High'].rolling(window=lookback).max()
        df['rolling_low'] = df['Low'].rolling(window=lookback).min()
        
        for i in range(lookback, len(df)):
            current = df.iloc[i]
            recent_high = df.iloc[i-lookback:i]['High'].max()
            recent_low = df.iloc[i-lookback:i]['Low'].min()
            
            # Bullish liquidity sweep (sweep lows then reverse up)
            if (current['Low'] < recent_low and 
                current['Close'] > current['Open'] and
                (recent_low - current['Low']) / recent_low > sweep_threshold):
                
                # Confirm with follow-through
                follow_through_strength = 0
                for j in range(i+1, min(i+5, len(df))):
                    if df.iloc[j]['Close'] > current['High']:
                        follow_through_strength += 1
                
                sweeps.append({
                    'type': 'bullish_sweep',
                    'datetime': current['DateTime'],
                    'sweep_price': current['Low'],
                    'previous_low': recent_low,
                    'sweep_size': recent_low - current['Low'],
                    'reversal_candle': current.to_dict(),
                    'follow_through_strength': follow_through_strength,
                    'strength': (recent_low - current['Low']) / recent_low
                })
            
            # Bearish liquidity sweep (sweep highs then reverse down)
            elif (current['High'] > recent_high and 
                  current['Close'] < current['Open'] and
                  (current['High'] - recent_high) / recent_high > sweep_threshold):
                
                # Confirm with follow-through
                follow_through_strength = 0
                for j in range(i+1, min(i+5, len(df))):
                    if df.iloc[j]['Close'] < current['Low']:
                        follow_through_strength += 1
                
                sweeps.append({
                    'type': 'bearish_sweep',
                    'datetime': current['DateTime'],
                    'sweep_price': current['High'],
                    'previous_high': recent_high,
                    'sweep_size': current['High'] - recent_high,
                    'reversal_candle': current.to_dict(),
                    'follow_through_strength': follow_through_strength,
                    'strength': (current['High'] - recent_high) / recent_high
                })
        
        return sweeps
    
    def detect_inducements(self, df, lookback=15):
        """
        Detect inducements - fake breakouts designed to trap retail traders
        """
        inducements = []
        
        for i in range(lookback, len(df) - 5):
            current = df.iloc[i]
            
            # Look for breakouts that fail quickly
            recent_high = df.iloc[i-lookback:i]['High'].max()
            recent_low = df.iloc[i-lookback:i]['Low'].min()
            
            # Bullish inducement (fake breakout above resistance)
            if current['High'] > recent_high:
                # Check if it fails within next few candles
                failed = False
                for j in range(i+1, min(i+5, len(df))):
                    if df.iloc[j]['Close'] < recent_high:
                        failed = True
                        failure_time = df.iloc[j]['DateTime']
                        break
                
                if failed:
                    inducements.append({
                        'type': 'bullish_inducement',
                        'datetime': current['DateTime'],
                        'breakout_price': current['High'],
                        'resistance_level': recent_high,
                        'failure_time': failure_time,
                        'strength': (current['High'] - recent_high) / recent_high
                    })
            
            # Bearish inducement (fake breakdown below support)
            elif current['Low'] < recent_low:
                # Check if it fails within next few candles
                failed = False
                for j in range(i+1, min(i+5, len(df))):
                    if df.iloc[j]['Close'] > recent_low:
                        failed = True
                        failure_time = df.iloc[j]['DateTime']
                        break
                
                if failed:
                    inducements.append({
                        'type': 'bearish_inducement',
                        'datetime': current['DateTime'],
                        'breakdown_price': current['Low'],
                        'support_level': recent_low,
                        'failure_time': failure_time,
                        'strength': (recent_low - current['Low']) / recent_low
                    })
        
        self.inducements = inducements
        return inducements
    
    def calculate_session_volatility(self, df):
        """
        Calculate volatility patterns for different trading sessions
        """
        df = df.copy()
        df['Hour_UTC'] = df['DateTime'].dt.hour
        
        # Define trading sessions (UTC)
        sessions = {
            'Asian': (0, 9),
            'London': (8, 16), 
            'NY': (13, 22),
            'Overlap': (13, 16)
        }
        
        session_analysis = {}
        
        for session_name, (start, end) in sessions.items():
            session_data = df[(df['Hour_UTC'] >= start) & (df['Hour_UTC'] < end)]
            
            if not session_data.empty:
                # Calculate various metrics
                ranges = session_data['High'] - session_data['Low']
                bodies = abs(session_data['Close'] - session_data['Open'])
                
                session_analysis[session_name] = {
                    'avg_range': ranges.mean(),
                    'avg_body': bodies.mean(),
                    'volatility': session_data['Close'].std(),
                    'bullish_percent': ((session_data['Close'] > session_data['Open']).sum() / 
                                      len(session_data)) * 100,
                    'breakout_probability': self._calculate_breakout_probability(session_data),
                    'reversal_probability': self._calculate_reversal_probability(session_data),
                    'best_entry_time': self._find_best_entry_time(session_data)
                }
        
        return session_analysis
    
    def _calculate_breakout_probability(self, session_data):
        """Calculate probability of successful breakouts in this session"""
        if len(session_data) < 10:
            return 0
        
        # Simple breakout success rate calculation
        breakouts = 0
        successful = 0
        
        for i in range(10, len(session_data)):
            current = session_data.iloc[i]
            previous_high = session_data.iloc[i-10:i]['High'].max()
            previous_low = session_data.iloc[i-10:i]['Low'].min()
            
            # Check for breakout
            if current['High'] > previous_high:
                breakouts += 1
                # Check if sustained for next 5 periods
                if i + 5 < len(session_data):
                    if session_data.iloc[i+1:i+6]['Low'].min() > previous_high:
                        successful += 1
        
        return (successful / breakouts * 100) if breakouts > 0 else 0
    
    def _calculate_reversal_probability(self, session_data):
        """Calculate probability of reversals in this session"""
        if len(session_data) < 10:
            return 0
            
        reversals = 0
        total_moves = 0
        
        for i in range(5, len(session_data) - 5):
            # Look for significant moves
            current_range = session_data.iloc[i]['High'] - session_data.iloc[i]['Low']
            avg_range = session_data.iloc[i-5:i+5]['High'].subtract(
                session_data.iloc[i-5:i+5]['Low']).mean()
            
            if current_range > avg_range * 1.5:  # Significant move
                total_moves += 1
                
                # Check for reversal in next periods
                if session_data.iloc[i]['Close'] > session_data.iloc[i]['Open']:  # Bullish
                    if any(session_data.iloc[i+1:i+6]['Close'] < session_data.iloc[i]['Low']):
                        reversals += 1
                else:  # Bearish
                    if any(session_data.iloc[i+1:i+6]['Close'] > session_data.iloc[i]['High']):
                        reversals += 1
        
        return (reversals / total_moves * 100) if total_moves > 0 else 0
    
    def _find_best_entry_time(self, session_data):
        """Find the best entry time within the session"""
        if len(session_data) < 60:  # Need at least 1 hour of data
            return None
        
        hourly_performance = {}
        
        for hour in range(24):
            hour_data = session_data[session_data['DateTime'].dt.hour == hour]
            if not hour_data.empty:
                # Calculate average move after entry
                avg_move = (hour_data['High'] - hour_data['Low']).mean()
                hourly_performance[hour] = avg_move
        
        if hourly_performance:
            best_hour = max(hourly_performance, key=hourly_performance.get)
            return f"{best_hour:02d}:00"
        return None
    
    def generate_trading_signals(self, df):
        """
        Generate comprehensive trading signals based on all analysis
        """
        signals = []
        current_price = df['Close'].iloc[-1]
        
        # Get recent analysis
        market_structure = self.identify_market_structure(df.tail(1000))
        fvgs = self.detect_fair_value_gaps(df.tail(500))
        order_blocks = self.detect_order_blocks(df.tail(300))
        liquidity_sweeps = self.detect_liquidity_sweeps_advanced(df.tail(200))
        inducements = self.detect_inducements(df.tail(200))
        
        # Current market context
        current_trend = market_structure.get('trend', 'SIDEWAYS')
        
        # Signal generation logic
        signal_strength = 0
        signal_type = 'HOLD'
        signal_reasons = []
        
        # Check for confluence of factors
        
        # 1. Trend alignment
        if current_trend == 'UPTREND':
            signal_strength += 2
            signal_reasons.append('Uptrend confirmed')
        elif current_trend == 'DOWNTREND':
            signal_strength -= 2
            signal_reasons.append('Downtrend confirmed')
        
        # 2. Order block analysis
        recent_obs = [ob for ob in order_blocks if not ob['tested']][-5:]
        for ob in recent_obs:
            distance_to_ob = abs(current_price - (ob['high'] + ob['low']) / 2)
            if distance_to_ob < current_price * 0.001:  # Within 0.1%
                if ob['type'] == 'bullish_ob' and current_trend != 'DOWNTREND':
                    signal_strength += 3
                    signal_reasons.append('Near untested bullish order block')
                elif ob['type'] == 'bearish_ob' and current_trend != 'UPTREND':
                    signal_strength -= 3
                    signal_reasons.append('Near untested bearish order block')
        
        # 3. Fair Value Gap analysis
        unfilled_fvgs = [gap for gap in fvgs if not gap['filled']][-3:]
        for gap in unfilled_fvgs:
            if gap['bottom'] <= current_price <= gap['top']:
                if gap['type'] == 'bullish_fvg':
                    signal_strength += 2
                    signal_reasons.append('Price in bullish Fair Value Gap')
                else:
                    signal_strength -= 2
                    signal_reasons.append('Price in bearish Fair Value Gap')
        
        # 4. Liquidity sweep analysis
        recent_sweeps = liquidity_sweeps[-2:]
        for sweep in recent_sweeps:
            if sweep['follow_through_strength'] >= 2:
                if sweep['type'] == 'bullish_sweep':
                    signal_strength += 1
                    signal_reasons.append('Recent bullish liquidity sweep')
                else:
                    signal_strength -= 1
                    signal_reasons.append('Recent bearish liquidity sweep')
        
        # 5. Inducement detection (contrarian signal)
        recent_inducements = inducements[-1:]
        for inducement in recent_inducements:
            if inducement['type'] == 'bullish_inducement':
                signal_strength -= 1
                signal_reasons.append('Recent bullish inducement (fake breakout)')
            else:
                signal_strength += 1
                signal_reasons.append('Recent bearish inducement (fake breakdown)')
        
        # Determine final signal
        if signal_strength >= 4:
            signal_type = 'STRONG_BUY'
        elif signal_strength >= 2:
            signal_type = 'BUY'
        elif signal_strength <= -4:
            signal_type = 'STRONG_SELL'
        elif signal_strength <= -2:
            signal_type = 'SELL'
        else:
            signal_type = 'HOLD'
        
        # Calculate confidence
        confidence = min(abs(signal_strength) / 6, 1.0)
        
        # Risk management levels
        atr = self._calculate_atr(df.tail(14))
        
        if signal_type in ['BUY', 'STRONG_BUY']:
            stop_loss = current_price - (atr * 1.5)
            take_profit = current_price + (atr * 2.5)
        elif signal_type in ['SELL', 'STRONG_SELL']:
            stop_loss = current_price + (atr * 1.5)
            take_profit = current_price - (atr * 2.5)
        else:
            stop_loss = None
            take_profit = None
        
        return {
            'signal': signal_type,
            'strength': signal_strength,
            'confidence': confidence,
            'reasons': signal_reasons,
            'current_price': current_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'atr': atr,
            'market_context': {
                'trend': current_trend,
                'active_fvgs': len(unfilled_fvgs),
                'untested_order_blocks': len(recent_obs),
                'recent_sweeps': len(recent_sweeps),
                'recent_inducements': len(recent_inducements)
            },
            'timestamp': datetime.now()
        }
    
    def _calculate_atr(self, df, period=14):
        """Calculate Average True Range"""
        df = df.copy()
        df['prev_close'] = df['Close'].shift(1)
        df['tr1'] = df['High'] - df['Low']
        df['tr2'] = abs(df['High'] - df['prev_close'])
        df['tr3'] = abs(df['Low'] - df['prev_close'])
        df['tr'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        return df['tr'].tail(period).mean()
    
    def generate_comprehensive_report(self, timeframe='15min'):
        """Generate a comprehensive Smart Money Concepts report"""
        if self.df is None:
            self.load_and_combine_data()
        
        # Use recent data for analysis
        recent_data = self.df.tail(10000).copy()
        
        print("=" * 80)
        print("SMART MONEY CONCEPTS (SMC) ANALYSIS REPORT")
        print("=" * 80)
        
        # 1. Market Structure Analysis
        print("\n1. MARKET STRUCTURE ANALYSIS")
        print("-" * 40)
        
        market_structure = self.identify_market_structure(recent_data)
        print(f"Current Trend: {market_structure['trend']}")
        
        if market_structure['last_major_high']:
            print(f"Last Major High: ${market_structure['last_major_high'][1]:.2f} at {market_structure['last_major_high'][0]}")
        if market_structure['last_major_low']:
            print(f"Last Major Low: ${market_structure['last_major_low'][1]:.2f} at {market_structure['last_major_low'][0]}")
        
        # 2. Fair Value Gaps
        print("\n2. FAIR VALUE GAPS (FVG)")
        print("-" * 40)
        
        fvgs = self.detect_fair_value_gaps(recent_data)
        unfilled_fvgs = [gap for gap in fvgs if not gap['filled']]
        
        print(f"Total FVGs detected: {len(fvgs)}")
        print(f"Unfilled FVGs: {len(unfilled_fvgs)}")
        
        if unfilled_fvgs:
            print("\nKey Unfilled FVGs:")
            for i, gap in enumerate(unfilled_fvgs[-5:]):
                print(f"{i+1}. {gap['type'].upper()}: ${gap['bottom']:.2f} - ${gap['top']:.2f} "
                      f"(Size: ${gap['size']:.2f}, Strength: {gap['strength']:.4f})")
        
        # 3. Order Blocks
        print("\n3. ORDER BLOCKS")
        print("-" * 40)
        
        order_blocks = self.detect_order_blocks(recent_data)
        untested_obs = [ob for ob in order_blocks if not ob['tested']]
        
        print(f"Total Order Blocks: {len(order_blocks)}")
        print(f"Untested Order Blocks: {len(untested_obs)}")
        
        if untested_obs:
            print("\nKey Untested Order Blocks:")
            for i, ob in enumerate(untested_obs[-5:]):
                print(f"{i+1}. {ob['type'].upper()}: ${ob['low']:.2f} - ${ob['high']:.2f} "
                      f"(Strength: {ob['strength']:.2f})")
        
        # 4. Liquidity Analysis
        print("\n4. LIQUIDITY ANALYSIS")
        print("-" * 40)
        
        liquidity_sweeps = self.detect_liquidity_sweeps_advanced(recent_data)
        recent_sweeps = liquidity_sweeps[-10:]
        
        print(f"Recent Liquidity Sweeps: {len(recent_sweeps)}")
        
        bullish_sweeps = len([s for s in recent_sweeps if s['type'] == 'bullish_sweep'])
        bearish_sweeps = len([s for s in recent_sweeps if s['type'] == 'bearish_sweep'])
        
        print(f"Bullish Sweeps: {bullish_sweeps}")
        print(f"Bearish Sweeps: {bearish_sweeps}")
        
        # 5. Inducement Detection
        print("\n5. INDUCEMENT ANALYSIS")
        print("-" * 40)
        
        inducements = self.detect_inducements(recent_data)
        recent_inducements = inducements[-5:]
        
        print(f"Recent Inducements: {len(recent_inducements)}")
        
        if recent_inducements:
            for i, ind in enumerate(recent_inducements):
                print(f"{i+1}. {ind['type'].upper()} at {ind['datetime']} "
                      f"(Strength: {ind['strength']:.4f})")
        
        # 6. Session Analysis
        print("\n6. TRADING SESSION ANALYSIS")
        print("-" * 40)
        
        session_analysis = self.calculate_session_volatility(recent_data)
        
        for session, stats in session_analysis.items():
            print(f"\n{session} Session:")
            print(f"  Average Range: ${stats['avg_range']:.2f}")
            print(f"  Volatility: {stats['volatility']:.2f}")
            print(f"  Bullish %: {stats['bullish_percent']:.1f}%")
            print(f"  Breakout Success: {stats['breakout_probability']:.1f}%")
            print(f"  Best Entry Time: {stats.get('best_entry_time', 'N/A')}")
        
        # 7. Current Signals
        print("\n7. CURRENT TRADING SIGNALS")
        print("-" * 40)
        
        signals = self.generate_trading_signals(recent_data)
        
        print(f"Signal: {signals['signal']}")
        print(f"Strength: {signals['strength']}")
        print(f"Confidence: {signals['confidence']:.1%}")
        print(f"Current Price: ${signals['current_price']:.2f}")
        
        if signals['stop_loss']:
            print(f"Suggested Stop Loss: ${signals['stop_loss']:.2f}")
        if signals['take_profit']:
            print(f"Suggested Take Profit: ${signals['take_profit']:.2f}")
        
        print(f"\nSignal Reasons:")
        for reason in signals['reasons']:
            print(f"  - {reason}")
        
        print(f"\nMarket Context:")
        for key, value in signals['market_context'].items():
            print(f"  {key.replace('_', ' ').title()}: {value}")
        
        return {
            'market_structure': market_structure,
            'fair_value_gaps': fvgs,
            'order_blocks': order_blocks,
            'liquidity_sweeps': liquidity_sweeps,
            'inducements': inducements,
            'session_analysis': session_analysis,
            'current_signals': signals
        }