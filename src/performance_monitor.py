import pandas as pd
import json
from datetime import datetime, timedelta
import glob
import os

class PerformanceMonitor:
    def __init__(self, reports_folder="../reports/"):
        self.reports_folder = reports_folder
    
    def analyze_weekly_performance(self):
        """Analyze performance over the last week"""
        # Load recent reports
        report_files = glob.glob(f"{self.reports_folder}/daily_report_*.json")
        report_files.sort()
        
        weekly_data = []
        for file in report_files[-7:]:  # Last 7 days
            try:
                with open(file, 'r') as f:
                    data = json.load(f)
                    if 'backtest_performance' in data and data['backtest_performance']:
                        weekly_data.append({
                            'date': file.split('_')[-1].replace('.json', ''),
                            'total_return': data['backtest_performance']['total_return'],
                            'hit_rate': data['backtest_performance']['hit_rate'],
                            'sharpe_ratio': data['backtest_performance']['sharpe_ratio'],
                            'signal': data['live_signals'].get('signal', 'HOLD'),
                            'confidence': data['live_signals'].get('confidence', 0)
                        })
            except Exception as e:
                print(f"Error reading {file}: {e}")
        
        if not weekly_data:
            return None
        
        df = pd.DataFrame(weekly_data)
        
        summary = {
            'avg_daily_return': df['total_return'].mean(),
            'total_weekly_return': df['total_return'].sum(),
            'avg_hit_rate': df['hit_rate'].mean(),
            'avg_sharpe_ratio': df['sharpe_ratio'].mean(),
            'signal_distribution': df['signal'].value_counts().to_dict(),
            'avg_confidence': df['confidence'].mean()
        }
        
        return summary
    
    def generate_performance_report(self):
        """Generate detailed performance report"""
        weekly_perf = self.analyze_weekly_performance()
        
        if not weekly_perf:
            print("❌ No performance data available")
            return
        
        print("📊 WEEKLY PERFORMANCE REPORT")
        print("=" * 40)
        print(f"Average Daily Return: {weekly_perf['avg_daily_return']:.2f}%")
        print(f"Total Weekly Return: {weekly_perf['total_weekly_return']:.2f}%")
        print(f"Average Hit Rate: {weekly_perf['avg_hit_rate']:.1f}%")
        print(f"Average Sharpe Ratio: {weekly_perf['avg_sharpe_ratio']:.2f}")
        print(f"Average Confidence: {weekly_perf['avg_confidence']:.1%}")
        
        print("\n📈 Signal Distribution:")
        for signal, count in weekly_perf['signal_distribution'].items():
            print(f"  {signal}: {count} days")
        
        # Performance grade
        grade = "A" if weekly_perf['total_weekly_return'] > 2 else \
                "B" if weekly_perf['total_weekly_return'] > 1 else \
                "C" if weekly_perf['total_weekly_return'] > 0 else "D"
        
        print(f"\n🎯 Weekly Grade: {grade}")
        
        return weekly_perf

if __name__ == "__main__":
    monitor = PerformanceMonitor()
    monitor.generate_performance_report()