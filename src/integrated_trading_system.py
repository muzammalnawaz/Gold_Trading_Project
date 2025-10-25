
import os
import sys
from pathlib import Path
import json
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

try:
    from .enhanced_mt5_fetcher import EnhancedMT5DataFetcher
    from .advanced_technical_analysis import AdvancedGoldTradingAnalyzer
    from .enhanced_ml_forecasting import EnhancedGoldForecastingSystem
except ImportError:
    # Fallback for direct execution
    from src.enhanced_mt5_fetcher import EnhancedMT5DataFetcher
    from advanced_technical_analysis import AdvancedGoldTradingAnalyzer
    from enhanced_ml_forecasting import EnhancedGoldForecastingSystem


class IntegratedGoldTradingSystem:
    def __init__(self, config_path="config/settings.json"):
        """Initialize the complete trading system"""
        self.config_path = config_path
        self.config = self.load_config()
        
        # Initialize components
        self.mt5_fetcher = None
        self.technical_analyzer = None
        self.ml_forecaster = EnhancedGoldForecastingSystem()
        
        # System state
        self.data_loaded = False
        self.models_trained = False
        self.last_update = None
        
        # Create required directories
        self.setup_directories()
    
    def load_config(self):
        """Load configuration from JSON file"""
        try:
            with open(self.config_path, 'r') as f:
                config = json.load(f)
            print(f"Configuration loaded from {self.config_path}")
            return config
        except FileNotFoundError:
            print(f"Config file not found: {self.config_path}")
            print("Using default configuration...")
            return self.get_default_config()
    
    def get_default_config(self):
        """Return default configuration"""
        return {
            "data_settings": {
                "data_folder": "data/raw_csv_files/",
                "models_folder": "data/models/",
                "reports_folder": "reports/"
            },
            "mt5_settings": {
                "symbol": "GOLD",
                "timezone": "Asia/Dubai"
            },
            "analysis_settings": {
                "primary_timeframe": "15min",
                "prediction_horizons": [1, 3, 5],
                "confidence_threshold": 0.6
            },
            "trading_parameters": {
                "max_risk_per_trade": 2.0,
                "stop_loss_atr_multiplier": 1.5,
                "take_profit_atr_multiplier": 2.5
            }
        }
    
    def setup_directories(self):
        """Create required directories"""
        directories = [
            self.config["data_settings"]["data_folder"],
            self.config["data_settings"]["models_folder"], 
            self.config["data_settings"]["reports_folder"],
            "logs/"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def initialize_mt5_connection(self):
        """Initialize MT5 connection for data fetching"""
        try:
            self.mt5_fetcher = EnhancedMT5DataFetcher(
                timezone_str=self.config["mt5_settings"]["timezone"]
            )
            
            if self.mt5_fetcher.initialize():
                print("MT5 connection established successfully")
                return True
            else:
                print("Failed to establish MT5 connection")
                return False
        except Exception as e:
            print(f"MT5 initialization error: {e}")
            return False
    
    def update_data_from_mt5(self, days_back=30):
        """Update data using MT5 connection"""
        if not self.mt5_fetcher:
            print("MT5 not initialized. Using existing CSV files...")
            return True
        
        try:
            # Find the latest date in existing data
            data_folder = self.config["data_settings"]["data_folder"]
            csv_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
            
            if csv_files:
                # Find latest date from existing files
                latest_date = None
                for file in csv_files:
                    try:
                        df = pd.read_csv(os.path.join(data_folder, file), nrows=5)
                        if 'Date' in df.columns:
                            file_date = pd.to_datetime(df['Date'].iloc[-1], format='%Y.%m.%d', errors='coerce')
                            if latest_date is None or file_date > latest_date:
                                latest_date = file_date
                    except:
                        continue
                
                if latest_date:
                    # Update from latest date
                    last_date_str = latest_date.strftime('%Y.%m.%d')
                    print(f"Updating data from {last_date_str}...")
                    
                    success = self.mt5_fetcher.update_data_since_date(
                        symbol=self.config["mt5_settings"]["symbol"],
                        last_date=last_date_str,
                        output_file=os.path.join(data_folder, "updated_gold_data.csv"),
                        existing_csv_path=os.path.join(data_folder, csv_files[0])
                    )
                    
                    if success:
                        print("Data successfully updated from MT5")
                        self.last_update = datetime.now()
                        return True
            
            # If no existing data, fetch fresh data
            print(f"Fetching {days_back} days of fresh data from MT5...")
            fresh_data = self.mt5_fetcher.fetch_historical_data(
                symbol=self.config["mt5_settings"]["symbol"],
                days=days_back
            )
            
            if fresh_data is not None:
                output_path = os.path.join(data_folder, "mt5_gold_data.csv")
                if self.mt5_fetcher.save_to_csv(fresh_data, output_path):
                    print("Fresh data successfully fetched from MT5")
                    self.last_update = datetime.now()
                    return True
            
            return False
            
        except Exception as e:
            print(f"Error updating data from MT5: {e}")
            return False
    
    def load_and_prepare_data(self):
        """Load and prepare data for analysis"""
        try:
            data_folder = self.config["data_settings"]["data_folder"]
            
            # Initialize technical analyzer
            self.technical_analyzer = AdvancedGoldTradingAnalyzer(data_folder)
            
            # Load data
            df = self.technical_analyzer.load_and_combine_data()
            
            if len(df) < 1000:
                print(f"Warning: Limited data available ({len(df)} records)")
                print("Consider fetching more historical data for better analysis")
            
            self.data_loaded = True
            print(f"Data successfully loaded: {len(df)} records")
            return df
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def train_ml_models(self, df, retrain=False):
        """Train or load ML models"""
        models_path = os.path.join(
            self.config["data_settings"]["models_folder"],
            "enhanced_gold_models.pkl"
        )
        
        try:
            if retrain or not os.path.exists(models_path):
                print("Training enhanced ML models...")
                
                # Create advanced features
                df_features = self.ml_forecaster.create_advanced_technical_features(df)
                
                # Create targets for multiple horizons
                horizons = self.config["analysis_settings"]["prediction_horizons"]
                df_with_targets = self.ml_forecaster.create_targets(df_features, horizons)
                
                if len(df_with_targets) < 500:
                    raise ValueError("Insufficient data for ML training (need at least 500 samples)")
                
                # Train ensemble models for each horizon
                for horizon in horizons:
                    print(f"Training models for {horizon}-period prediction...")
                    self.ml_forecaster.train_ensemble_models(
                        df_with_targets, 
                        target_horizon=horizon,
                        target_type='both'
                    )
                
                # Save models
                self.ml_forecaster.save_ensemble_models(models_path)
                self.models_trained = True
                
            else:
                # Load existing models
                print("Loading existing enhanced models...")
                self.ml_forecaster.load_ensemble_models(models_path)
                self.models_trained = True
            
            return True
            
        except Exception as e:
            print(f"Error with ML models: {e}")
            return False
    
    def generate_comprehensive_analysis(self, df):
        """Generate comprehensive trading analysis"""
        try:
            analysis_results = {}
            
            # 1. Smart Money Concepts Analysis
            print("Running Smart Money Concepts analysis...")
            smc_results = self.technical_analyzer.generate_comprehensive_report()
            analysis_results['smart_money_analysis'] = smc_results
            
            # 2. Enhanced ML Predictions
            if self.models_trained:
                print("Generating ML predictions...")
                horizons = self.config["analysis_settings"]["prediction_horizons"]
                predictions = self.ml_forecaster.generate_ensemble_predictions(df, horizons)
                analysis_results['ml_predictions'] = predictions
                
                # 3. Backtest Performance
                print("Running enhanced backtest...")
                backtest_results = self.ml_forecaster.backtest_ensemble_strategy(
                    df, lookback_days=30, horizons=horizons
                )
                analysis_results['backtest_results'] = backtest_results
            
            # 4. Generate Final Trading Recommendation
            final_signal = self.generate_final_trading_signal(analysis_results)
            analysis_results['final_recommendation'] = final_signal
            
            return analysis_results
            
        except Exception as e:
            print(f"Error in comprehensive analysis: {e}")
            return {'error': str(e)}
    
    def generate_final_trading_signal(self, analysis_results):
        """Generate final trading signal combining all analyses"""
        try:
            signal_strength = 0
            confidence_factors = []
            reasons = []
            
            current_price = 0
            if 'ml_predictions' in analysis_results:
                current_price = analysis_results['ml_predictions'].get('current_price', 0)
            
            # 1. Smart Money Concepts Signals
            if 'smart_money_analysis' in analysis_results:
                smc_signal = analysis_results['smart_money_analysis'].get('current_signals', {})
                smc_signal_type = smc_signal.get('signal', 'HOLD')
                smc_confidence = smc_signal.get('confidence', 0.5)
                
                if smc_signal_type in ['STRONG_BUY', 'BUY']:
                    signal_strength += 2 if 'STRONG' in smc_signal_type else 1
                    reasons.extend(smc_signal.get('reasons', []))
                elif smc_signal_type in ['STRONG_SELL', 'SELL']:
                    signal_strength -= 2 if 'STRONG' in smc_signal_type else 1
                    reasons.extend(smc_signal.get('reasons', []))
                
                confidence_factors.append(smc_confidence)
            
            # 2. ML Prediction Signals
            if 'ml_predictions' in analysis_results:
                ml_predictions = analysis_results['ml_predictions']
                ml_signal = ml_predictions.get('signal', 'HOLD')
                ml_confidence = ml_predictions.get('confidence', 0.5)
                ml_strength = ml_predictions.get('signal_strength', 0)
                
                # Weight ML predictions
                signal_strength += ml_strength * 0.5  # Scale down ML contribution
                confidence_factors.append(ml_confidence)
                
                if ml_signal != 'HOLD':
                    reasons.append(f"ML prediction: {ml_signal}")
            
            # 3. Backtest Performance Weighting
            if 'backtest_results' in analysis_results:
                backtest = analysis_results['backtest_results']
                if backtest and 'metrics' in backtest:
                    metrics = backtest['metrics']
                    win_rate = metrics.get('win_rate', 50)
                    sharpe = metrics.get('sharpe_ratio', 0)
                    
                    # Adjust confidence based on historical performance
                    if win_rate > 60 and sharpe > 1.0:
                        performance_multiplier = 1.2
                        reasons.append("Strong historical performance")
                    elif win_rate < 45 or sharpe < 0.5:
                        performance_multiplier = 0.8
                        reasons.append("Weak historical performance - reduced confidence")
                    else:
                        performance_multiplier = 1.0
                    
                    signal_strength *= performance_multiplier
            
            # 4. Determine Final Signal
            if signal_strength > 2.0:
                final_signal = 'STRONG_BUY'
            elif signal_strength > 0.8:
                final_signal = 'BUY'
            elif signal_strength < -2.0:
                final_signal = 'STRONG_SELL'
            elif signal_strength < -0.8:
                final_signal = 'SELL'
            else:
                final_signal = 'HOLD'
            
            # Calculate overall confidence
            overall_confidence = np.mean(confidence_factors) if confidence_factors else 0.5
            
            # Risk management
            confidence_threshold = self.config["analysis_settings"]["confidence_threshold"]
            if overall_confidence < confidence_threshold:
                final_signal = 'HOLD'
                reasons.append(f"Low confidence ({overall_confidence:.1%}) - signal suppressed")
            
            # Calculate position sizing and risk management
            risk_per_trade = self.config["trading_parameters"]["max_risk_per_trade"]
            position_size = min(risk_per_trade * overall_confidence, risk_per_trade)
            
            return {
                'signal': final_signal,
                'strength': signal_strength,
                'confidence': overall_confidence,
                'reasons': reasons,
                'current_price': current_price,
                'position_size': position_size,
                'risk_management': self.calculate_risk_levels(current_price, final_signal),
                'timestamp': datetime.now(),
                'market_conditions': self.assess_market_conditions(analysis_results)
            }
            
        except Exception as e:
            return {
                'signal': 'HOLD',
                'error': f"Signal generation failed: {str(e)}",
                'timestamp': datetime.now()
            }
    
    def calculate_risk_levels(self, current_price, signal):
        """Calculate stop loss and take profit levels"""
        if not current_price:
            return {}
        
        atr_multiplier_sl = self.config["trading_parameters"]["stop_loss_atr_multiplier"]
        atr_multiplier_tp = self.config["trading_parameters"]["take_profit_atr_multiplier"]
        
        # Estimate ATR (simplified - should use actual ATR calculation)
        estimated_atr = current_price * 0.01  # 1% of price as rough ATR estimate
        
        if signal in ['BUY', 'STRONG_BUY']:
            stop_loss = current_price - (estimated_atr * atr_multiplier_sl)
            take_profit = current_price + (estimated_atr * atr_multiplier_tp)
        elif signal in ['SELL', 'STRONG_SELL']:
            stop_loss = current_price + (estimated_atr * atr_multiplier_sl)
            take_profit = current_price - (estimated_atr * atr_multiplier_tp)
        else:
            return {}
        
        return {
            'stop_loss': round(stop_loss, 2),
            'take_profit': round(take_profit, 2),
            'risk_reward_ratio': atr_multiplier_tp / atr_multiplier_sl
        }
    
    def assess_market_conditions(self, analysis_results):
        """Assess current market conditions"""
        conditions = {
            'trend': 'UNKNOWN',
            'volatility': 'NORMAL',
            'liquidity': 'NORMAL'
        }
        
        try:
            if 'smart_money_analysis' in analysis_results:
                smc = analysis_results['smart_money_analysis']
                
                # Market structure trend
                if 'market_structure' in smc:
                    conditions['trend'] = smc['market_structure'].get('trend', 'UNKNOWN')
                
                # Volatility assessment based on recent activity
                if 'current_signals' in smc:
                    market_context = smc['current_signals'].get('market_context', {})
                    active_elements = (
                        market_context.get('active_fvgs', 0) +
                        market_context.get('recent_sweeps', 0) +
                        market_context.get('recent_inducements', 0)
                    )
                    
                    if active_elements > 5:
                        conditions['volatility'] = 'HIGH'
                    elif active_elements < 2:
                        conditions['volatility'] = 'LOW'
        
        except Exception as e:
            print(f"Error assessing market conditions: {e}")
        
        return conditions
    
    def save_analysis_report(self, analysis_results):
        """Save comprehensive analysis report"""
        try:
            report_date = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_path = os.path.join(
                self.config["data_settings"]["reports_folder"],
                f"integrated_analysis_{report_date}.json"
            )
            
            # Convert to JSON-serializable format
            serializable_results = self.make_json_serializable(analysis_results)
            
            with open(report_path, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            
            print(f"Analysis report saved: {report_path}")
            return report_path
            
        except Exception as e:
            print(f"Error saving report: {e}")
            return None
    
    def make_json_serializable(self, obj):
        """Convert object to JSON serializable format"""
        if isinstance(obj, dict):
            return {k: self.make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.make_json_serializable(item) for item in obj]
        elif hasattr(obj, 'isoformat'):  # datetime objects
            return obj.isoformat()
        elif hasattr(obj, 'tolist'):  # numpy arrays
            return obj.tolist()
        elif hasattr(obj, 'item'):  # numpy scalars
            return obj.item()
        elif isinstance(obj, (np.int64, np.int32, np.float64, np.float32)):
            return obj.item()
        else:
            return str(obj) if obj is not None else None
    
    def print_trading_summary(self, analysis_results):
        """Print comprehensive trading summary"""
        print("\n" + "="*80)
        print("INTEGRATED GOLD TRADING SYSTEM - ANALYSIS SUMMARY")
        print("="*80)
        
        if 'final_recommendation' in analysis_results:
            rec = analysis_results['final_recommendation']
            
            print(f"\nFINAL TRADING RECOMMENDATION:")
            print(f"Signal: {rec.get('signal', 'UNKNOWN')}")
            print(f"Strength: {rec.get('strength', 0):.2f}")
            print(f"Confidence: {rec.get('confidence', 0):.1%}")
            print(f"Current Price: ${rec.get('current_price', 0):.2f}")
            
            if 'risk_management' in rec:
                rm = rec['risk_management']
                print(f"Stop Loss: ${rm.get('stop_loss', 0):.2f}")
                print(f"Take Profit: ${rm.get('take_profit', 0):.2f}")
                print(f"Risk/Reward: 1:{rm.get('risk_reward_ratio', 0):.1f}")
            
            print(f"Position Size: {rec.get('position_size', 0):.1f}%")
            
            print(f"\nReasons:")
            for reason in rec.get('reasons', []):
                print(f"  - {reason}")
            
            if 'market_conditions' in rec:
                mc = rec['market_conditions']
                print(f"\nMarket Conditions:")
                print(f"  Trend: {mc.get('trend')}")
                print(f"  Volatility: {mc.get('volatility')}")
        
        # ML Performance Summary
        if 'backtest_results' in analysis_results and analysis_results['backtest_results']:
            br = analysis_results['backtest_results'].get('metrics', {})
            if br:
                print(f"\nBACKTEST PERFORMANCE (30 days):")
                print(f"  Total Return: {br.get('total_return', 0):.2f}%")
                print(f"  Win Rate: {br.get('win_rate', 0):.1f}%")
                print(f"  Profit Factor: {br.get('profit_factor', 0):.2f}")
                print(f"  Sharpe Ratio: {br.get('sharpe_ratio', 0):.2f}")
                print(f"  Max Drawdown: {br.get('max_drawdown', 0):.2f}%")
                print(f"  Total Trades: {br.get('total_trades', 0)}")
        
        print(f"\nAnalysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)
    
    def run_complete_analysis(self, update_data=True, retrain_models=False):
        """Run complete analysis pipeline"""
        try:
            print("Starting Integrated Gold Trading System Analysis...")
            
            # 1. Update data if requested
            if update_data:
                if self.initialize_mt5_connection():
                    self.update_data_from_mt5()
                else:
                    print("Using existing CSV data (MT5 not available)")
            
            # 2. Load and prepare data
            df = self.load_and_prepare_data()
            if df is None or len(df) < 100:
                raise ValueError("Insufficient data for analysis")
            
            # 3. Train/load ML models
            if not self.train_ml_models(df, retrain_models):
                print("Warning: ML models not available, using technical analysis only")
            
            # 4. Run comprehensive analysis
            analysis_results = self.generate_comprehensive_analysis(df)
            
            # 5. Save and display results
            self.save_analysis_report(analysis_results)
            self.print_trading_summary(analysis_results)
            
            return analysis_results
            
        except Exception as e:
            error_msg = f"Complete analysis failed: {str(e)}"
            print(error_msg)
            return {'error': error_msg}
        
        finally:
            # Clean up MT5 connection
            if self.mt5_fetcher:
                self.mt5_fetcher.shutdown()


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Integrated Gold Trading System")
    parser.add_argument("--config", default="config/settings.json", help="Configuration file path")
    parser.add_argument("--no-update", action="store_true", help="Skip data update")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining")
    parser.add_argument("--days", type=int, default=30, help="Days of data for MT5 fetch")
    
    args = parser.parse_args()
    
    # Initialize system
    system = IntegratedGoldTradingSystem(config_path=args.config)
    
    # Run analysis
    results = system.run_complete_analysis(
        update_data=not args.no_update,
        retrain_models=args.retrain
    )
    
    if 'error' in results:
        print(f"Analysis failed: {results['error']}")
        return 1
    
    print("\nAnalysis completed successfully!")
    print("Check the reports folder for detailed results.")
    return 0


if __name__ == "__main__":
    import numpy as np
    exit(main())