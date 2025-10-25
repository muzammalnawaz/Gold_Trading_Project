import json
import logging
import schedule
import time
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

# Get the project root directory (parent of src)
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from complete_system import CompleteTradingSystem

class DailyTradingRunner:
    def __init__(self, config_path=None):
        """Initialize daily trading runner"""
        # Set default config path relative to project root
        if config_path is None:
            config_path = project_root / "config" / "settings.json"
        
        # Check if config file exists
        if not os.path.exists(config_path):
            print(f"❌ Config file not found: {config_path}")
            print("Creating default config file...")
            self.create_default_config(config_path)
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Convert relative paths to absolute paths
        self.config = self.resolve_paths(self.config)
        
        # Setup logging
        log_dir = self.config['data_settings']['logs_folder']
        os.makedirs(log_dir, exist_ok=True)
        
        logging.basicConfig(
            filename=f"{log_dir}/trading_{datetime.now().strftime('%Y%m%d')}.log",
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize trading system
        data_folder = self.config['data_settings']['data_folder']
        self.trading_system = CompleteTradingSystem(data_folder)
        self.last_update = None
        
        print(f"✅ Daily Trading Runner initialized")
        print(f"📁 Data folder: {data_folder}")
        print(f"📊 Config loaded from: {config_path}")
    
    def resolve_paths(self, config):
        """Convert relative paths to absolute paths"""
        config_copy = config.copy()
        
        # Resolve data_settings paths
        for key in config_copy['data_settings']:
            if key.endswith('_folder') or key.endswith('_file'):
                relative_path = config_copy['data_settings'][key]
                absolute_path = project_root / relative_path
                config_copy['data_settings'][key] = str(absolute_path)
                
                # Create directories if they don't exist
                if key.endswith('_folder'):
                    os.makedirs(absolute_path, exist_ok=True)
        
        return config_copy
    
    def create_default_config(self, config_path):
        """Create a basic default config file"""
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        default_config = {
            "data_settings": {
                "data_folder": "data/raw_csv_files/",
                "processed_data_folder": "data/processed/",
                "models_folder": "data/models/",
                "logs_folder": "logs/",
                "reports_folder": "reports/"
            },
            "analysis_settings": {
                "primary_timeframe": "15min",
                "confidence_threshold": 0.6,
                "backtest_days": 7
            },
            "scheduling": {
                "daily_analysis_time": "09:00"
            },
            "system_settings": {
                "debug_mode": True,
                "verbose_logging": True
            }
        }
        
        with open(config_path, 'w') as f:
            json.dump(default_config, f, indent=4)
        
        print(f"✅ Created default config at: {config_path}")
        
    def update_data(self):
        """Update data with latest information"""
        try:
            self.logger.info("Starting data update...")
            
            # Check if data folder has CSV files
            data_folder = self.config['data_settings']['data_folder']
            csv_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
            
            if not csv_files:
                print("⚠️  No CSV files found in data folder!")
                print(f"📁 Please add your CSV files to: {data_folder}")
                return False
            
            print(f"📊 Found {len(csv_files)} CSV files in data folder")
            self.logger.info(f"Data update completed - {len(csv_files)} files found")
            self.last_update = datetime.now()
            return True
            
        except Exception as e:
            error_msg = f"Data update failed: {str(e)}"
            self.logger.error(error_msg)
            print(f"❌ {error_msg}")
            return False
    
    def run_daily_analysis(self):
        """Run comprehensive daily analysis"""
        try:
            print("\n🚀 Starting Daily Analysis...")
            self.logger.info("Starting daily analysis...")
            
            # Update data first
            if not self.update_data():
                print("❌ Skipping analysis due to data update failure")
                self.logger.error("Skipping analysis due to data update failure")
                return None
            
            # Setup system (load models if they exist, otherwise train)
            models_folder = self.config['data_settings']['models_folder']
            model_path = os.path.join(models_folder, "gold_trading_models.pkl")
            retrain = not os.path.exists(model_path)
            
            if retrain:
                print("🤖 No existing models found. Training new models...")
            else:
                print("📚 Loading existing models...")
            
            self.trading_system.setup_system(retrain_models=retrain)
            
            # Run analysis
            print("📈 Running comprehensive analysis...")
            results = self.trading_system.daily_analysis()
            
            # Save results
            self.save_daily_report(results)
            
            # Send notifications (optional)
            self.send_notifications(results)
            
            print("✅ Daily analysis completed successfully!")
            self.logger.info("Daily analysis completed successfully")
            return results
            
        except Exception as e:
            error_msg = f"Daily analysis failed: {str(e)}"
            print(f"❌ {error_msg}")
            self.logger.error(error_msg)
            print("\n🔍 Troubleshooting tips:")
            print("1. Check if your CSV files are in the correct format")
            print("2. Ensure you have enough data (at least 1000+ rows)")
            print("3. Verify CSV columns: Date, Time, Open, High, Low, Close")
            return None
    
    def save_daily_report(self, results):
        """Save daily analysis report"""
        if results is None:
            return
        
        report_date = datetime.now().strftime('%Y%m%d')
        report_dir = self.config['data_settings']['reports_folder']
        report_path = os.path.join(report_dir, f"daily_report_{report_date}.json")
        
        # Convert datetime objects to strings for JSON serialization
        serializable_results = self.make_json_serializable(results)
        
        with open(report_path, 'w') as f:
            json.dump(serializable_results, f, indent=4)
        
        print(f"💾 Daily report saved to: {report_path}")
        self.logger.info(f"Daily report saved to {report_path}")
    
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
        elif obj is None:
            return None
        else:
            return str(obj)
    
    def send_notifications(self, results):
        """Send trading notifications (email, Telegram, etc.)"""
        try:
            if results and 'live_signals' in results and 'error' not in results['live_signals']:
                signal = results['live_signals']
                
                message = f"""
🏆 Gold Trading Update - {datetime.now().strftime('%Y-%m-%d %H:%M')}

💰 Current Price: ${signal.get('current_price', 0):.2f}
🎯 Signal: {signal.get('signal', 'HOLD')}
⚡ Confidence: {signal.get('confidence', 0)*100:.1f}%
📈 Predicted Return: {signal.get('predicted_return', 0):.2f}%

🛡️ Risk Management:
   Stop Loss: ${signal.get('suggested_stop_loss', 0):.2f}
   Take Profit: ${signal.get('suggested_take_profit', 0):.2f}
"""
                
                print("📧 Notification prepared:")
                print(message)
                self.logger.info(f"Notification prepared: {signal.get('signal', 'HOLD')} signal")
                
        except Exception as e:
            error_msg = f"Notification sending failed: {str(e)}"
            print(f"⚠️  {error_msg}")
            self.logger.error(error_msg)
    
    def schedule_daily_runs(self):
        """Schedule daily analysis runs"""
        # Schedule daily analysis
        analysis_time = self.config['scheduling'].get('daily_analysis_time', '09:00')
        schedule.every().day.at(analysis_time).do(self.run_daily_analysis)
        
        # Schedule model retraining (weekly)
        schedule.every().monday.at("06:00").do(self.retrain_models)
        
        print(f"⏰ Scheduled daily analysis at {analysis_time}")
        print("⏰ Scheduled weekly model retraining on Mondays at 06:00")
        self.logger.info(f"Scheduled daily analysis at {analysis_time}")
        self.logger.info("Scheduled weekly model retraining on Mondays at 06:00")
    
    def retrain_models(self):
        """Retrain ML models with latest data"""
        try:
            print("🔄 Starting model retraining...")
            self.logger.info("Starting model retraining...")
            self.trading_system.setup_system(retrain_models=True)
            print("✅ Model retraining completed successfully")
            self.logger.info("Model retraining completed successfully")
        except Exception as e:
            error_msg = f"Model retraining failed: {str(e)}"
            print(f"❌ {error_msg}")
            self.logger.error(error_msg)
    
    def run_scheduler(self):
        """Run the scheduler continuously"""
        print("🔄 Starting trading system scheduler...")
        self.logger.info("Starting trading system scheduler...")
        
        while True:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
            except KeyboardInterrupt:
                print("\n⏹️  Scheduler stopped by user")
                self.logger.info("Scheduler stopped by user")
                break
            except Exception as e:
                error_msg = f"Scheduler error: {str(e)}"
                print(f"❌ {error_msg}")
                self.logger.error(error_msg)
                time.sleep(300)  # Wait 5 minutes before retrying

def main():
    """Main function to handle command line arguments"""
    print("🏆 Gold Trading System - Daily Runner")
    print("=" * 50)
    
    try:
        # Create daily runner
        runner = DailyTradingRunner()
        
        # Check command line arguments
        if len(sys.argv) > 1 and sys.argv[1] == "once":
            print("🎯 Running single analysis...")
            results = runner.run_daily_analysis()
            if results:
                print("\n🎉 Analysis completed successfully!")
                print("📊 Check the reports folder for detailed results")
            else:
                print("\n❌ Analysis failed - check logs for details")
                return 1
        else:
            print("🔄 Starting continuous scheduler...")
            runner.schedule_daily_runs()
            runner.run_scheduler()
            
        return 0
        
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        print("\n🔍 Common issues:")
        print("1. Make sure you're in the project root directory")
        print("2. Check if config/settings.json exists")
        print("3. Ensure your CSV files are in data/raw_csv_files/")
        print("4. Verify all required packages are installed")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)