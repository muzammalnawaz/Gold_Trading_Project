import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import xgboost as xgb
import joblib
import warnings
from datetime import datetime, timedelta
import os
import talib
from scipy import stats
warnings.filterwarnings('ignore')

class EnhancedGoldForecastingSystem:
    def __init__(self):
        """Initialize enhanced ML forecasting system"""
        self.models = {
            'direction': {},
            'return': {},
            'volatility': {}
        }
        self.scalers = {}
        self.feature_selectors = {}
        self.feature_columns = None
        self.models_trained = False
        self.feature_importance = {}
        
    def create_advanced_technical_features(self, df):
        """Create comprehensive technical indicators and features"""
        df = df.copy()
        
        # Ensure we have enough data
        if len(df) < 100:
            raise ValueError("Insufficient data for feature creation")
        
        # Basic price features
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['high_low_pct'] = (df['High'] - df['Low']) / df['Close']
        df['open_close_pct'] = (df['Close'] - df['Open']) / df['Open']
        df['close_to_high'] = (df['High'] - df['Close']) / (df['High'] - df['Low'])
        df['close_to_low'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
        df['body_size'] = abs(df['Close'] - df['Open']) / df['Close']
        df['upper_shadow'] = (df['High'] - np.maximum(df['Open'], df['Close'])) / df['Close']
        df['lower_shadow'] = (np.minimum(df['Open'], df['Close']) - df['Low']) / df['Close']
        df['candle_ratio'] = df['body_size'] / (df['upper_shadow'] + df['lower_shadow'] + 0.001)
        
        # Multi-timeframe moving averages
        ma_periods = [3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
        for period in ma_periods:
            if len(df) > period:
                df[f'sma_{period}'] = df['Close'].rolling(window=period).mean()
                df[f'ema_{period}'] = df['Close'].ewm(span=period).mean()
                df[f'price_sma_{period}_ratio'] = df['Close'] / df[f'sma_{period}']
                df[f'price_ema_{period}_ratio'] = df['Close'] / df[f'ema_{period}']
                if len(df) > period + 5:
                    df[f'sma_{period}_slope'] = (df[f'sma_{period}'] - df[f'sma_{period}'].shift(5)) / df[f'sma_{period}'].shift(5)
        volatility_periods = [5, 10, 20, 50]
        for period in volatility_periods:
            if len(df) > period:
                df[f'volatility_{period}'] = df['returns'].rolling(window=period).std()
                df[f'volatility_{period}_zscore'] = stats.zscore(df[f'volatility_{period}'].fillna(0))
        try:
            for period in [9, 14, 21]:
                df[f'rsi_{period}'] = talib.RSI(df['Close'].values, timeperiod=period)
                df[f'rsi_{period}_ma'] = df[f'rsi_{period}'].rolling(window=5).mean()
            df['macd'], df['macd_signal'], df['macd_histogram'] = talib.MACD(df['Close'].values)
            df['macd_crossover'] = np.where(df['macd'] > df['macd_signal'], 1, 0)
            
            # Bollinger Bands
            df['bb_upper'], df['bb_middle'], df['bb_lower'] = talib.BBANDS(df['Close'].values)
            df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
            
            # Stochastic
            df['stoch_k'], df['stoch_d'] = talib.STOCH(df['High'].values, df['Low'].values, df['Close'].values)
            
            # Williams %R
            df['williams_r'] = talib.WILLR(df['High'].values, df['Low'].values, df['Close'].values)
            df['cci'] = talib.CCI(df['High'].values, df['Low'].values, df['Close'].values)
            
            # ADX
            df['adx'] = talib.ADX(df['High'].values, df['Low'].values, df['Close'].values)
            
        except ImportError:
            print("TA-Lib not available, using basic indicators")
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi_14'] = 100 - (100 / (1 + rs))
        
        # Price action patterns
        df['doji'] = np.where(abs(df['Close'] - df['Open']) < (df['High'] - df['Low']) * 0.1, 1, 0)
        df['hammer'] = np.where(
            (df['Low'] < np.minimum(df['Open'], df['Close']) - (df['High'] - df['Low']) * 0.6) &
            (df['High'] - np.maximum(df['Open'], df['Close']) < (df['High'] - df['Low']) * 0.1), 1, 0)
        df['shooting_star'] = np.where(
            (df['High'] > np.maximum(df['Open'], df['Close']) + (df['High'] - df['Low']) * 0.6) &
            (np.minimum(df['Open'], df['Close']) - df['Low'] < (df['High'] - df['Low']) * 0.1), 1, 0)
        
        # Market microstructure features
        df['price_acceleration'] = df['returns'].diff()
        df['momentum_5'] = df['Close'] / df['Close'].shift(5) - 1
        df['momentum_10'] = df['Close'] / df['Close'].shift(10) - 1
        df['momentum_20'] = df['Close'] / df['Close'].shift(20) - 1
        
        # Support/Resistance levels (simplified)
        for lookback in [20, 50, 100]:
            if len(df) > lookback:
                df[f'resistance_{lookback}'] = df['High'].rolling(window=lookback).max()
                df[f'support_{lookback}'] = df['Low'].rolling(window=lookback).min()
                df[f'resistance_dist_{lookback}'] = (df[f'resistance_{lookback}'] - df['Close']) / df['Close']
                df[f'support_dist_{lookback}'] = (df['Close'] - df[f'support_{lookback}']) / df['Close']
        
        # Time-based features
        df['hour'] = df['DateTime'].dt.hour if 'DateTime' in df.columns else 0
        df['day_of_week'] = df['DateTime'].dt.dayofweek if 'DateTime' in df.columns else 0
        df['month'] = df['DateTime'].dt.month if 'DateTime' in df.columns else 1
        df['quarter'] = df['DateTime'].dt.quarter if 'DateTime' in df.columns else 1
        
        # Session features
        df['asian_session'] = np.where((df['hour'] >= 0) & (df['hour'] < 9), 1, 0)
        df['london_session'] = np.where((df['hour'] >= 8) & (df['hour'] < 16), 1, 0)
        df['ny_session'] = np.where((df['hour'] >= 13) & (df['hour'] < 22), 1, 0)
        df['overlap_session'] = np.where((df['hour'] >= 13) & (df['hour'] < 16), 1, 0)
        
        # Volume features (if available)
        if 'Volume' in df.columns and df['Volume'].sum() > 0:
            df['volume_sma_10'] = df['Volume'].rolling(window=10).mean()
            df['volume_ratio'] = df['Volume'] / df['volume_sma_10']
            df['volume_price_trend'] = df['Volume'] * df['returns']
        else:
            df['volume_ratio'] = 1.0
            df['volume_price_trend'] = 0.0
        
        # Statistical features
        for window in [5, 10, 20]:
            if len(df) > window:
                df[f'skewness_{window}'] = df['returns'].rolling(window=window).skew()
                df[f'kurtosis_{window}'] = df['returns'].rolling(window=window).kurt()
        
        # Regime detection features
        df['volatility_regime'] = np.where(df['volatility_20'] > df['volatility_20'].rolling(50).mean(), 1, 0)
        df['trend_strength'] = abs(df['sma_20_slope']) if 'sma_20_slope' in df.columns else 0
        
        return df
    
    def create_targets(self, df, prediction_horizons=[1, 3, 5]):

        """Create multiple prediction targets"""
        df = df.copy()
        
        for horizon in prediction_horizons:
            # Direction targets
            df[f'future_close_{horizon}'] = df['Close'].shift(-horizon)
            df[f'direction_target_{horizon}'] = (df[f'future_close_{horizon}'] > df['Close']).astype(int)
            
            # Return targets
            df[f'return_target_{horizon}'] = ((df[f'future_close_{horizon}'] - df['Close']) / df['Close']) * 100
            
            # Volatility targets
            df[f'volatility_target_{horizon}'] = df['returns'].shift(-horizon).rolling(window=horizon).std() * np.sqrt(252 * 24 * 60)
        
        # Multi-class direction target (strong up, up, neutral, down, strong down)
        df['return_1'] = df['return_target_1'].fillna(0)
        df['direction_multiclass'] = pd.cut(df['return_1'], 
                                        bins=[-np.inf, -0.1, -0.02, 0.02, 0.1, np.inf], 
                                        labels=[0, 1, 2, 3, 4]).astype(float)
        
        # Only drop rows where target columns are NaN
        target_cols = [f'direction_target_{h}' for h in prediction_horizons]
        target_cols.extend([f'return_target_{h}' for h in prediction_horizons])
        
        return df.dropna(subset=target_cols)
    
    def prepare_features(self, df, target_horizon=1):
        """Prepare features with advanced selection"""
        feature_cols = [col for col in df.columns if col not in [
            'DateTime', 'Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume'
        ] and not col.startswith('future_') and not col.startswith('direction_target') 
        and not col.startswith('return_target') and not col.startswith('volatility_target')]
        
        # Remove highly correlated features
        feature_data = df[feature_cols].fillna(method='ffill').fillna(0)
        
        # Remove infinite values
        feature_data = feature_data.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return feature_data, feature_cols
    
    def select_features(self, X, y, method='mutual_info', max_features=50):
        """Advanced feature selection"""
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=min(max_features, X.shape[1]))
        else:
            selector = SelectKBest(score_func=f_classif, k=min(max_features, X.shape[1]))
        
        X_selected = selector.fit_transform(X, y)
        selected_features = [X.columns[i] for i in selector.get_support(indices=True)]
        
        return X_selected, selected_features, selector
    
    def train_ensemble_models(self, df, target_horizon=1, target_type='both'):
        """Train ensemble of models for better accuracy"""
        print(f"Training ensemble models for horizon {target_horizon}...")
        
        # Prepare features
        X, feature_cols = self.prepare_features(df, target_horizon)
        
        if len(X) < 500:
            raise ValueError("Insufficient data for training (minimum 500 samples required)")
        
        # Scale features
        scaler_key = f'horizon_{target_horizon}'
        self.scalers[scaler_key] = RobustScaler()
        X_scaled = self.scalers[scaler_key].fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
        
        # Time series split for validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        if target_type in ['direction', 'both']:
            print("Training direction prediction models...")
            
            y_direction = df[f'direction_target_{target_horizon}'].values
            mask = ~np.isnan(y_direction)
            X_dir = X_scaled_df.iloc[mask]
            y_dir = y_direction[mask]
            
            if len(np.unique(y_dir)) > 1:
                # Feature selection
                X_dir_selected, selected_features, feature_selector = self.select_features(
                    X_dir, y_dir, method='mutual_info', max_features=30)
                
                self.feature_selectors[f'direction_{target_horizon}'] = feature_selector
                
                # Train multiple models
                models_dir = {}
                
                # Random Forest
                rf_model = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1
                )
                models_dir['random_forest'] = rf_model
                
                # Gradient Boosting
                gb_model = GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=8,
                    learning_rate=0.1,
                    random_state=42
                )
                models_dir['gradient_boosting'] = gb_model
                
                # XGBoost
                xgb_model = xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=8,
                    learning_rate=0.1,
                    random_state=42,
                    eval_metric='logloss'
                )
                models_dir['xgboost'] = xgb_model
                
                # Train and evaluate models
                model_scores = {}
                for name, model in models_dir.items():
                    try:
                        model.fit(X_dir_selected, y_dir)
                        cv_scores = cross_val_score(model, X_dir_selected, y_dir, cv=tscv, scoring='roc_auc')
                        model_scores[name] = cv_scores.mean()
                        print(f"{name} Direction CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                    except Exception as e:
                        print(f"Error training {name}: {e}")
                        continue
                
                # Select best model
                if model_scores:
                    best_model_name = max(model_scores, key=model_scores.get)
                    self.models['direction'][target_horizon] = {
                        'model': models_dir[best_model_name],
                        'features': selected_features,
                        'score': model_scores[best_model_name]
                    }
                    print(f"Best direction model: {best_model_name} (AUC: {model_scores[best_model_name]:.4f})")
        
        if target_type in ['return', 'both']:
            print("Training return prediction models...")
            
            y_return = df[f'return_target_{target_horizon}'].values
            mask = ~np.isnan(y_return)
            X_ret = X_scaled_df.iloc[mask]
            y_ret = y_return[mask]
            
            # Feature selection for regression
            X_ret_selected, selected_features_reg, feature_selector_reg = self.select_features(
                X_ret, abs(y_ret), method='f_classif', max_features=30)
            
            self.feature_selectors[f'return_{target_horizon}'] = feature_selector_reg
            
            # Train regression models
            models_ret = {}
            
            # Random Forest Regressor
            rf_reg = RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
            models_ret['random_forest'] = rf_reg
            
            # Gradient Boosting Regressor
            gb_reg = GradientBoostingRegressor(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=42
            )
            models_ret['gradient_boosting'] = gb_reg
            
            # XGBoost Regressor
            xgb_reg = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=42
            )
            models_ret['xgboost'] = xgb_reg
            
            # Train and evaluate regression models
            reg_scores = {}
            for name, model in models_ret.items():
                try:
                    model.fit(X_ret_selected, y_ret)
                    cv_scores = cross_val_score(model, X_ret_selected, y_ret, cv=tscv, scoring='neg_mean_squared_error')
                    reg_scores[name] = -cv_scores.mean()
                    print(f"{name} Return CV RMSE: {np.sqrt(-cv_scores.mean()):.4f}")
                except Exception as e:
                    print(f"Error training {name}: {e}")
                    continue
            
            # Select best regression model
            if reg_scores:
                best_reg_model = min(reg_scores, key=reg_scores.get)
                self.models['return'][target_horizon] = {
                    'model': models_ret[best_reg_model],
                    'features': selected_features_reg,
                    'score': reg_scores[best_reg_model]
                }
                print(f"Best return model: {best_reg_model} (RMSE: {np.sqrt(reg_scores[best_reg_model]):.4f})")
        
        self.models_trained = True
        self.feature_columns = feature_cols
        print("Model training completed!")
    
    def generate_ensemble_predictions(self, df, horizons=[1, 3, 5]):
        """Generate predictions using ensemble of models"""
        if not self.models_trained:
            return {'error': 'Models not trained yet'}
        
        try:
            latest_data = df.iloc[-1:]
            X, _ = self.prepare_features(df)
            X_latest = X.iloc[-1:].values
            
            predictions = {}
            
            for horizon in horizons:
                if horizon in self.models['direction']:
                    # Scale features
                    scaler_key = f'horizon_{horizon}'
                    X_scaled = self.scalers[scaler_key].transform(X_latest)
                    
                    # Select features for direction
                    feature_selector = self.feature_selectors[f'direction_{horizon}']
                    X_dir_selected = feature_selector.transform(X_scaled)
                    
                    # Direction prediction
                    dir_model = self.models['direction'][horizon]['model']
                    direction_prob = dir_model.predict_proba(X_dir_selected)[0]
                    
                    predictions[f'direction_prob_{horizon}'] = direction_prob[1]
                    predictions[f'direction_confidence_{horizon}'] = max(direction_prob)
                
                if horizon in self.models['return']:
                    # Return prediction
                    feature_selector_reg = self.feature_selectors[f'return_{horizon}']
                    X_ret_selected = feature_selector_reg.transform(X_scaled)
                    
                    ret_model = self.models['return'][horizon]['model']
                    predicted_return = ret_model.predict(X_ret_selected)[0]
                    
                    predictions[f'predicted_return_{horizon}'] = predicted_return
            
            # Generate composite signal
            signal = self._generate_composite_signal(predictions)
            
            return {
                **predictions,
                **signal,
                'current_price': float(df['Close'].iloc[-1]),
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            return {'error': f'Prediction generation failed: {str(e)}'}
    
    def _generate_composite_signal(self, predictions):
        """Generate composite trading signal from multiple predictions"""
        signal_strength = 0
        confidence_sum = 0
        confidence_count = 0
        
        # Aggregate direction predictions
        for key in predictions:
            if key.startswith('direction_prob_'):
                horizon = key.split('_')[-1]
                prob = predictions[key]
                confidence = predictions.get(f'direction_confidence_{horizon}', 0.5)
                
                # Weight by horizon (shorter horizons get higher weight)
                weight = 1.0 / (int(horizon) ** 0.5)
                
                if prob > 0.6:
                    signal_strength += weight * (prob - 0.5) * 2
                elif prob < 0.4:
                    signal_strength -= weight * (0.5 - prob) * 2
                
                confidence_sum += confidence * weight
                confidence_count += weight
        
        # Aggregate return predictions
        for key in predictions:
            if key.startswith('predicted_return_'):
                horizon = key.split('_')[-1]
                ret = predictions[key]
                weight = 1.0 / (int(horizon) ** 0.5)
                
                if abs(ret) > 0.05:  # Significant predicted return
                    signal_strength += weight * np.sign(ret) * min(abs(ret) / 0.2, 1.0)
        
        # Determine signal
        if signal_strength > 1.0:
            signal = 'STRONG_BUY'
        elif signal_strength > 0.3:
            signal = 'BUY'
        elif signal_strength < -1.0:
            signal = 'STRONG_SELL'
        elif signal_strength < -0.3:
            signal = 'SELL'
        else:
            signal = 'HOLD'
        
        overall_confidence = confidence_sum / confidence_count if confidence_count > 0 else 0.5
        
        return {
            'signal': signal,
            'signal_strength': signal_strength,
            'confidence': overall_confidence
        }
    
    def backtest_ensemble_strategy(self, df, lookback_days=30, horizons=[1, 3, 5]):
        """Enhanced backtesting with multiple horizons"""
        if not self.models_trained:
            return None
        
        try:
            cutoff_date = df['DateTime'].max() - timedelta(days=lookback_days)
            test_data = df[df['DateTime'] > cutoff_date].copy()
            
            if len(test_data) < 50:
                return None
            
            results = {
                'trades': [],
                'equity_curve': [],
                'metrics': {}
            }
            
            initial_balance = 10000
            balance = initial_balance
            position = 0
            entry_price = 0
            
            for i in range(50, len(test_data) - max(horizons)):
                current_data = test_data.iloc[:i+1]
                predictions = self.generate_ensemble_predictions(current_data, horizons)
                
                if 'error' in predictions:
                    continue
                
                current_price = test_data.iloc[i]['Close']
                signal = predictions.get('signal', 'HOLD')
                confidence = predictions.get('confidence', 0.5)
                
                # Position management
                if position == 0:  # No position
                    if signal in ['BUY', 'STRONG_BUY'] and confidence > 0.6:
                        position = 1
                        entry_price = current_price
                        results['trades'].append({
                            'entry_time': test_data.iloc[i]['DateTime'],
                            'entry_price': entry_price,
                            'signal': signal,
                            'confidence': confidence
                        })
                    elif signal in ['SELL', 'STRONG_SELL'] and confidence > 0.6:
                        position = -1
                        entry_price = current_price
                        results['trades'].append({
                            'entry_time': test_data.iloc[i]['DateTime'],
                            'entry_price': entry_price,
                            'signal': signal,
                            'confidence': confidence
                        })
                
                elif position == 1:  # Long position
                    if signal in ['SELL', 'STRONG_SELL', 'HOLD'] or confidence < 0.4:
                        pnl = (current_price - entry_price) / entry_price
                        balance *= (1 + pnl)
                        
                        results['trades'][-1].update({
                            'exit_time': test_data.iloc[i]['DateTime'],
                            'exit_price': current_price,
                            'pnl': pnl,
                            'exit_signal': signal
                        })
                        position = 0
                
                elif position == -1:  # Short position
                    if signal in ['BUY', 'STRONG_BUY', 'HOLD'] or confidence < 0.4:
                        pnl = (entry_price - current_price) / entry_price
                        balance *= (1 + pnl)
                        
                        results['trades'][-1].update({
                            'exit_time': test_data.iloc[i]['DateTime'],
                            'exit_price': current_price,
                            'pnl': pnl,
                            'exit_signal': signal
                        })
                        position = 0
                
                results['equity_curve'].append({
                    'time': test_data.iloc[i]['DateTime'],
                    'balance': balance,
                    'drawdown': (balance - max([pt['balance'] for pt in results['equity_curve']] + [initial_balance])) / max([pt['balance'] for pt in results['equity_curve']] + [initial_balance])
                })
            
            # Calculate metrics
            completed_trades = [t for t in results['trades'] if 'pnl' in t]
            
            if completed_trades:
                total_return = (balance - initial_balance) / initial_balance * 100
                win_rate = sum(1 for t in completed_trades if t['pnl'] > 0) / len(completed_trades) * 100
                avg_win = np.mean([t['pnl'] for t in completed_trades if t['pnl'] > 0]) * 100 if any(t['pnl'] > 0 for t in completed_trades) else 0
                avg_loss = np.mean([t['pnl'] for t in completed_trades if t['pnl'] < 0]) * 100 if any(t['pnl'] < 0 for t in completed_trades) else 0
                profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
                
                returns = [t['pnl'] for t in completed_trades]
                sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
                
                max_dd = min([pt['drawdown'] for pt in results['equity_curve']]) * 100 if results['equity_curve'] else 0
                
                results['metrics'] = {
                    'total_return': total_return,
                    'win_rate': win_rate,
                    'avg_win': avg_win,
                    'avg_loss': avg_loss,
                    'profit_factor': profit_factor,
                    'sharpe_ratio': sharpe_ratio,
                    'max_drawdown': abs(max_dd),
                    'total_trades': len(completed_trades)
                }
            
            return results
            
        except Exception as e:
            print(f"Enhanced backtest failed: {e}")
            return None
    
    def plot_feature_importance_ensemble(self, horizon=1, top_n=20):
        """Plot feature importance for ensemble models"""
        if not self.models_trained:
            print("No trained models available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # Direction model importance
        if horizon in self.models['direction']:
            model_info = self.models['direction'][horizon]
            model = model_info['model']
            features = model_info['features']
            
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                feature_df = pd.DataFrame({
                    'feature': features,
                    'importance': importance
                }).sort_values('importance', ascending=False).head(top_n)
                
                axes[0].barh(feature_df['feature'], feature_df['importance'])
                axes[0].set_xlabel('Importance')
                axes[0].set_title(f'Direction Model Feature Importance (Horizon {horizon})')
                axes[0].invert_yaxis()
        
        # Return model importance
        if horizon in self.models['return']:
            model_info = self.models['return'][horizon]
            model = model_info['model']
            features = model_info['features']
            
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                feature_df = pd.DataFrame({
                    'feature': features,
                    'importance': importance
                }).sort_values('importance', ascending=False).head(top_n)
                
                axes[1].barh(feature_df['feature'], feature_df['importance'])
                axes[1].set_xlabel('Importance')
                axes[1].set_title(f'Return Model Feature Importance (Horizon {horizon})')
                axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.show()
    
    def save_ensemble_models(self, filepath):
        """Save ensemble models and metadata"""
        if not self.models_trained:
            print("No models to save")
            return
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'models': self.models,
            'scalers': self.scalers,
            'feature_selectors': self.feature_selectors,
            'feature_columns': self.feature_columns,
            'models_trained': self.models_trained,
            'timestamp': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        print(f"Enhanced models saved to {filepath}")
    
    def load_ensemble_models(self, filepath):
        """Load ensemble models and metadata"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.models = model_data['models']
        self.scalers = model_data['scalers']
        self.feature_selectors = model_data['feature_selectors']
        self.feature_columns = model_data['feature_columns']
        self.models_trained = model_data['models_trained']
        
        print(f"Enhanced models loaded from {filepath}")
        if 'timestamp' in model_data:
            print(f"Models trained on: {model_data['timestamp']}")


if __name__ == "__main__":
    print("Enhanced Gold Forecasting System - ML Module")
    print("Use this module with the complete trading system for full functionality")