import streamlit as st
import yfinance as yf
import pandas as pd
import joblib
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import mplfinance as mpf
import matplotlib.pyplot as plt
import io
import numpy as np
from sklearn.metrics import mean_squared_error
import warnings
from typing import Dict, List, Optional, Tuple, Any
import logging
from scipy.signal import argrelextrema

warnings.filterwarnings('ignore')

# ==============================
# Authentication System
# ==============================
def check_authentication():
    """Check if user is authenticated."""
    return st.session_state.get('authenticated', False)

def show_login_popup():
    """Display simple login form for secret key authentication."""
    # Create centered container for login form
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("### 🔑 Masukkan Secret Key")
        st.markdown("Aplikasi ini memerlukan secret key untuk mengakses fitur prediksi saham.")
        
        # Secret key input
        secret_key = st.text_input(
            "Secret Key", 
            type="password",
            placeholder="Masukkan secret key...",
            key="secret_key_input"
        )
        
        # Login button
        if st.button("🚀 Masuk", use_container_width=True, type="primary"):
            if secret_key == Config.SECRET_KEY:
                st.session_state['authenticated'] = True
                st.rerun()
            else:
                st.error("❌ Maaf, secret key yang Anda masukkan salah! Silakan coba lagi.")
        
        # Info section
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #666; font-size: 0.9em;">
            <p>📊 <strong>Aplikasi Prediksi Saham Indonesia</strong></p>
            <p>Hubungi administrator untuk mendapatkan secret key</p>
        </div>
        """, unsafe_allow_html=True)

def logout():
    """Logout function to clear authentication."""
    st.session_state['authenticated'] = False
    st.rerun()

# ==============================
# Konfigurasi dan Setup
# ==============================
st.set_page_config(
    page_title="Prediksi Saham Indonesia", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==============================
# Constants
# ==============================
class Config:
    DEFAULT_TICKER = "BBCA"
    CACHE_TTL = 3600  # 1 hour
    MAX_NEWS_ITEMS = 10
    MIN_DATA_POINTS = 21
    RSI_PERIOD = 14
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    BB_PERIOD = 20
    BB_STD = 2
    # Authentication
    SECRET_KEY = "TERIMAKASIH_GURUNDASEKOPONG"  # Ganti dengan secret key yang diinginkan

# ==============================
# Model Loading
# ==============================
@st.cache_resource
def load_prediction_model():
    """Load the trained ML model with error handling."""
    try:
        return joblib.load("stock_price_pipeline_updated.pkl")
    except FileNotFoundError:
        st.error("❌ Model file tidak ditemukan. Pastikan 'stock_price_pipeline_updated.pkl' ada di direktori.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()

# ==============================
# Data Processing Classes
# ==============================
class StockDataProcessor:
    """Handles stock data fetching and processing."""
    
    @staticmethod
    @st.cache_data(ttl=Config.CACHE_TTL)
    def fetch_stock_data(ticker: str, days: int = 365) -> pd.DataFrame:
        """Fetch stock data with fallback mechanisms and improved error handling."""
        end_date = datetime.today().date()
        start_date = end_date - timedelta(days=days)
        
        try:
            # Ensure ticker format
            original_ticker = ticker
            if not ticker.endswith('.JK'):
                ticker = f"{ticker}.JK"
            
            # Create ticker object (yfinance 0.2.66+ handles sessions internally)
            ticker_obj = yf.Ticker(ticker)
            
            # Primary fetch with date range
            data = ticker_obj.history(
                start=start_date, 
                end=end_date,
                interval="1d",
                auto_adjust=True,
                prepost=True
            )
            
            # Fallback strategies if data is empty
            if data.empty:
                logger.warning(f"Empty data for {ticker}, trying period-based fallback")
                # Try different periods
                for period in ["1y", "6mo", "3mo", "1mo"]:
                    try:
                        data = ticker_obj.history(period=period, auto_adjust=True)
                        if not data.empty:
                            logger.info(f"Successfully fetched data for {ticker} using period: {period}")
                            break
                    except Exception as period_error:
                        logger.warning(f"Failed to fetch data for period {period}: {str(period_error)}")
                        continue
            
            # Try alternative ticker formats if still empty
            if data.empty:
                alternative_tickers = [
                    original_ticker,  # Without .JK
                    f"{original_ticker}.JK",  # With .JK
                    f"{original_ticker}.JKSE"  # Alternative format
                ]
                
                for alt_ticker in alternative_tickers:
                    if alt_ticker == ticker:  # Skip already tried ticker
                        continue
                    try:
                        logger.info(f"Trying alternative ticker format: {alt_ticker}")
                        alt_ticker_obj = yf.Ticker(alt_ticker)
                        data = alt_ticker_obj.history(period="1y", auto_adjust=True)
                        if not data.empty:
                            logger.info(f"Successfully fetched data using alternative ticker: {alt_ticker}")
                            break
                    except Exception as alt_error:
                        logger.warning(f"Failed to fetch data for alternative ticker {alt_ticker}: {str(alt_error)}")
                        continue
            
            if data.empty:
                raise ValueError("No data available after all fallback attempts")
            
            # Validate data quality
            if len(data) < 5:
                raise ValueError(f"Insufficient data points: {len(data)} (minimum 5 required)")
                
            return data.dropna()
            
        except Exception as e:
            logger.error(f"Failed to fetch data for {ticker}: {str(e)}")
            return pd.DataFrame()
    
    @staticmethod
    def calculate_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
        """Calculate comprehensive technical indicators."""
        if data.empty:
            return data
            
        data = data.copy()
        
        try:
            # Moving Averages - Small (3, 5, 10, 20)
            for period in [3, 5, 10, 20]:
                data[f"MA_{period}"] = data["Close"].rolling(window=period).mean().shift(1)
            
            # Moving Averages - Large (60, 100, 200)
            for period in [60, 100, 200]:
                data[f"MA_{period}"] = data["Close"].rolling(window=period).mean().shift(1)
            
            # Bollinger Bands
            bb_middle = data["Close"].rolling(window=Config.BB_PERIOD).mean()
            bb_std = data["Close"].rolling(window=Config.BB_PERIOD).std()
            data["BB_Middle"] = bb_middle
            data["BB_Upper"] = bb_middle + (bb_std * Config.BB_STD)
            data["BB_Lower"] = bb_middle - (bb_std * Config.BB_STD)
            
            # Returns and Volatility
            data["Return"] = data["Close"].pct_change().shift(1)
            data["Volatility"] = data["Return"].rolling(window=10).std().shift(1)
            
            # Volume Analysis - Calculate volume moving average for trend analysis
            data["Volume_MA_10"] = data["Volume"].rolling(window=10).mean().shift(1)
            data["Volume_Ratio"] = (data["Volume"] / data["Volume_MA_10"]).shift(1)
            data["Volume_Trend"] = (data["Volume_MA_10"] > data["Volume"].rolling(window=20).mean()).shift(1)
            
            # RSI
            delta = data["Close"].diff()
            gain = delta.where(delta > 0, 0).rolling(window=Config.RSI_PERIOD).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=Config.RSI_PERIOD).mean()
            rs = gain / loss
            data["RSI"] = (100 - (100 / (1 + rs))).shift(1)
            
            # MACD
            exp1 = data["Close"].ewm(span=Config.MACD_FAST).mean()
            exp2 = data["Close"].ewm(span=Config.MACD_SLOW).mean()
            data["MACD"] = (exp1 - exp2).shift(1)
            data["MACD_Signal"] = data["MACD"].ewm(span=Config.MACD_SIGNAL).mean().shift(1)
            data["MACD_Hist"] = data["MACD"] - data["MACD_Signal"]
            
            return data.fillna(0)
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {str(e)}")
            return data

class CandlestickPatternAnalyzer:
    """Analyzes candlestick patterns for trading signals."""
    
    @staticmethod
    def detect_patterns(data: pd.DataFrame) -> Dict[str, Any]:
        """Detect various candlestick patterns."""
        if len(data) < 3:
            return {"patterns": [], "signals": []}
        
        patterns = []
        signals = []
        
        # Get last few candles for pattern analysis
        recent_data = data.tail(5).copy()
        
        for i in range(1, len(recent_data)):
            current = recent_data.iloc[i]
            prev = recent_data.iloc[i-1] if i > 0 else None
            
            # Calculate candle properties
            body_size = abs(current['Close'] - current['Open'])
            upper_shadow = current['High'] - max(current['Open'], current['Close'])
            lower_shadow = min(current['Open'], current['Close']) - current['Low']
            total_range = current['High'] - current['Low']
            
            # Avoid division by zero
            if total_range == 0:
                continue
                
            body_ratio = body_size / total_range
            upper_shadow_ratio = upper_shadow / total_range
            lower_shadow_ratio = lower_shadow / total_range
            
            # Pattern detection
            pattern_found = None
            signal = "HOLD"
            
            # 1. DOJI Pattern
            if body_ratio < 0.1:  # Very small body
                pattern_found = "DOJI"
                signal = "REVERSAL"
                
            # 2. HAMMER Pattern (Bullish reversal)
            elif (lower_shadow_ratio > 0.6 and upper_shadow_ratio < 0.1 and 
                  body_ratio < 0.3):
                pattern_found = "HAMMER"
                signal = "BUY"
                
            # 3. SHOOTING STAR Pattern (Bearish reversal)
            elif (upper_shadow_ratio > 0.6 and lower_shadow_ratio < 0.1 and 
                  body_ratio < 0.3):
                pattern_found = "SHOOTING_STAR"
                signal = "SELL"
                
            # 4. ENGULFING Patterns (need previous candle)
            elif prev is not None:
                prev_body = abs(prev['Close'] - prev['Open'])
                current_bullish = current['Close'] > current['Open']
                prev_bullish = prev['Close'] > prev['Open']
                
                # Bullish Engulfing
                if (not prev_bullish and current_bullish and 
                    body_size > prev_body * 1.2 and
                    current['Close'] > prev['Open'] and 
                    current['Open'] < prev['Close']):
                    pattern_found = "BULLISH_ENGULFING"
                    signal = "BUY"
                    
                # Bearish Engulfing
                elif (prev_bullish and not current_bullish and 
                      body_size > prev_body * 1.2 and
                      current['Close'] < prev['Open'] and 
                      current['Open'] > prev['Close']):
                    pattern_found = "BEARISH_ENGULFING"
                    signal = "SELL"
            
            # 5. MARUBOZU Patterns (long body, minimal shadows)
            if body_ratio > 0.8:
                if current['Close'] > current['Open']:
                    pattern_found = "BULLISH_MARUBOZU"
                    signal = "BUY"
                else:
                    pattern_found = "BEARISH_MARUBOZU"
                    signal = "SELL"
            
            if pattern_found:
                patterns.append({
                    'pattern': pattern_found,
                    'signal': signal,
                    'date': current.name,
                    'confidence': CandlestickPatternAnalyzer._calculate_confidence(
                        pattern_found, current, prev, data
                    )
                })
                signals.append(signal)
        
        return {
            'patterns': patterns,
            'signals': signals,
            'latest_pattern': patterns[-1] if patterns else None
        }
    
    @staticmethod
    def _calculate_confidence(pattern: str, current, prev, data: pd.DataFrame) -> float:
        """Calculate confidence score for pattern based on volume and context."""
        confidence = 0.5  # Base confidence
        
        # Volume confirmation
        if len(data) >= 10:
            avg_volume = data['Volume'].tail(10).mean()
            if current['Volume'] > avg_volume * 1.2:
                confidence += 0.2
        
        # Trend context
        if len(data) >= 20:
            ma_20 = data['Close'].tail(20).mean()
            if pattern in ['HAMMER', 'BULLISH_ENGULFING', 'BULLISH_MARUBOZU']:
                if current['Close'] > ma_20:
                    confidence += 0.1
            elif pattern in ['SHOOTING_STAR', 'BEARISH_ENGULFING', 'BEARISH_MARUBOZU']:
                if current['Close'] < ma_20:
                    confidence += 0.1
        
        return min(confidence, 1.0)

class SupportResistanceAnalyzer:
    """Analyzes support and resistance levels."""
    
    @staticmethod
    def find_support_resistance(data: pd.DataFrame, window: int = 10) -> Dict[str, List[float]]:
        """Find support and resistance levels using local extrema."""
        if len(data) < window * 2:
            return {"support": [], "resistance": []}
        
        # Find local minima (support) and maxima (resistance)
        highs = data['High'].values
        lows = data['Low'].values
        
        # Find local extrema
        resistance_indices = argrelextrema(highs, np.greater, order=window)[0]
        support_indices = argrelextrema(lows, np.less, order=window)[0]
        
        # Get the actual price levels
        resistance_levels = [highs[i] for i in resistance_indices]
        support_levels = [lows[i] for i in support_indices]
        
        # Filter and sort levels
        current_price = data['Close'].iloc[-1]
        
        # Keep only significant levels (within reasonable range)
        price_range = data['High'].max() - data['Low'].min()
        min_significance = price_range * 0.02  # 2% of total range
        
        # Filter resistance levels above current price
        resistance_levels = [r for r in resistance_levels 
                           if r > current_price and abs(r - current_price) > min_significance]
        
        # Filter support levels below current price
        support_levels = [s for s in support_levels 
                         if s < current_price and abs(current_price - s) > min_significance]
        
        # Sort and take most relevant levels
        resistance_levels = sorted(resistance_levels)[:3]  # Closest 3 resistance levels
        support_levels = sorted(support_levels, reverse=True)[:3]  # Closest 3 support levels
        
        return {
            "support": support_levels,
            "resistance": resistance_levels,
            "current_price": current_price
        }
    
    @staticmethod
    def calculate_fibonacci_levels(data: pd.DataFrame, period: int = 50) -> Dict[str, float]:
        """Calculate Fibonacci retracement levels."""
        if len(data) < period:
            return {}
        
        recent_data = data.tail(period)
        high = recent_data['High'].max()
        low = recent_data['Low'].min()
        
        diff = high - low
        
        # Fibonacci ratios
        fib_levels = {
            'High': high,
            'Low': low,
            '23.6%': high - (diff * 0.236),
            '38.2%': high - (diff * 0.382),
            '50.0%': high - (diff * 0.500),
            '61.8%': high - (diff * 0.618),
            '78.6%': high - (diff * 0.786)
        }
        
        return fib_levels

class TrendAnalyzer:
    """Analyzes market trends and trendlines."""
    
    @staticmethod
    def detect_trend(data: pd.DataFrame, period: int = 20) -> Dict[str, Any]:
        """Detect overall market trend."""
        if len(data) < period:
            return {"trend": "SIDEWAYS", "strength": 0}
        
        recent_data = data.tail(period)
        
        # Calculate trend using linear regression on closing prices
        x = np.arange(len(recent_data))
        y = recent_data['Close'].values
        
        # Simple linear regression
        slope = np.polyfit(x, y, 1)[0]
        
        # Normalize slope by price to get percentage change per day
        avg_price = y.mean()
        slope_pct = (slope / avg_price) * 100
        
        # Determine trend
        if slope_pct > 0.1:
            trend = "UPTREND"
        elif slope_pct < -0.1:
            trend = "DOWNTREND"
        else:
            trend = "SIDEWAYS"
        
        # Calculate trend strength (0-1)
        strength = min(abs(slope_pct) / 2.0, 1.0)  # Normalize to 0-1
        
        return {
            "trend": trend,
            "strength": strength,
            "slope_pct_per_day": slope_pct
        }

class SentimentAnalyzer:
    """Handles sentiment analysis of news."""
    
    POSITIVE_WORDS = {
        'naik', 'meningkat', 'profit', 'laba', 'positif', 'baik', 'bagus', 'sukses', 
        'rekord', 'tertinggi', 'bullish', 'buy', 'rekomendasi', 'target', 'upside', 
        'growth', 'expand', 'akuisisi', 'merger', 'dividen', 'bonus', 'award', 
        'rating', 'upgrade'
    }
    
    NEGATIVE_WORDS = {
        'turun', 'menurun', 'rugi', 'kerugian', 'negatif', 'buruk', 'jelek', 'gagal', 
        'terendah', 'bearish', 'sell', 'downgrade', 'risiko', 'krisis', 'skandal', 
        'denda', 'tuntutan', 'penurunan', 'kontrak', 'pemutusan', 'restrukturisasi', 
        'layoff'
    }
    
    @classmethod
    def analyze_text(cls, text: str) -> Dict[str, Any]:
        """Analyze sentiment of a single text."""
        words = text.lower().split()
        pos_count = sum(1 for word in words if word in cls.POSITIVE_WORDS)
        neg_count = sum(1 for word in words if word in cls.NEGATIVE_WORDS)
        
        compound = (pos_count - neg_count) / max(len(words), 1)
        
        if compound >= 0.1:
            label = "Positif"
        elif compound <= -0.1:
            label = "Negatif"
        else:
            label = "Netral"
        
        return {
            "compound": compound,
            "label": label,
            "pos_count": pos_count,
            "neg_count": neg_count
        }
    
    @classmethod
    def analyze_news_batch(cls, news_items: List[Dict]) -> Dict[str, Any]:
        """Analyze sentiment from multiple news items."""
        if not news_items:
            return {
                "compound": 0.0, 
                "label": "Netral", 
                "note": "Tidak ada berita untuk dianalisis."
            }
        
        sentiments = []
        for item in news_items:
            score = cls.analyze_text(item.get('title', ''))
            sentiments.append(score['compound'])
        
        avg_compound = np.mean(sentiments)
        
        if avg_compound >= 0.1:
            label = "Positif"
        elif avg_compound <= -0.1:
            label = "Negatif"
        else:
            label = "Netral"
        
        return {
            "compound": avg_compound,
            "label": label,
            "note": f"Rata-rata sentimen dari {len(news_items)} berita: {avg_compound:.3f}"
        }

class NewsProvider:
    """Handles news fetching and formatting."""
    
    @staticmethod
    @st.cache_data(ttl=Config.CACHE_TTL)
    def fetch_stock_news(ticker: str, max_items: int = 5) -> List[Dict]:
        """Fetch recent stock news with error handling and session."""
        try:
            # Remove session parameter for yfinance 0.2.66+
            ticker_obj = yf.Ticker(ticker)
            news = ticker_obj.news
            
            if not news:
                logger.info(f"No news found for {ticker}")
                return []
            
            formatted_news = []
            for item in news[:max_items]:
                try:
                    if 'providerPublishTime' in item and item['providerPublishTime']:
                        pub_time = datetime.fromtimestamp(item['providerPublishTime'])
                        time_str = pub_time.strftime('%Y-%m-%d %H:%M')
                    else:
                        time_str = 'Waktu tidak tersedia'
                except (KeyError, ValueError, TypeError):
                    time_str = 'Waktu tidak tersedia'
                
                formatted_news.append({
                    'title': item.get('title', 'Judul tidak tersedia'),
                    'publisher': item.get('publisher', 'Sumber tidak diketahui'),
                    'link': item.get('link', '#'),
                    'time': time_str,
                    'uuid': item.get('uuid', '')
                })
            
            logger.info(f"Successfully fetched {len(formatted_news)} news items for {ticker}")
            return formatted_news
            
        except Exception as e:
            logger.error(f"Failed to fetch news for {ticker}: {str(e)}")
            return []

class RecommendationEngine:
    """Generates investment recommendations."""
    
    @staticmethod
    def generate_recommendation(
        prediction: float, 
        current_price: float, 
        rsi: float, 
        sentiment_label: str, 
        backtest_rmse: float,
        latest_data: pd.Series = None,
        stock_data: pd.DataFrame = None
    ) -> Dict[str, Any]:
        """Generate enhanced investment recommendation with candlestick patterns and technical analysis."""
        
        change_pct = ((prediction - current_price) / current_price) * 100
        scores = []
        reasons = []
        
        # Enhanced analysis results
        candlestick_analysis = {}
        support_resistance = {}
        fibonacci_levels = {}
        trend_analysis = {}
        
        # Perform advanced technical analysis if stock data is available
        if stock_data is not None and len(stock_data) > 20:
            # Candlestick pattern analysis
            candlestick_analysis = CandlestickPatternAnalyzer.detect_patterns(stock_data)
            
            # Support/Resistance analysis
            support_resistance = SupportResistanceAnalyzer.find_support_resistance(stock_data)
            
            # Fibonacci levels
            fibonacci_levels = SupportResistanceAnalyzer.calculate_fibonacci_levels(stock_data)
            
            # Trend analysis
            trend_analysis = TrendAnalyzer.detect_trend(stock_data)
        
        # New Trading Rules Implementation
        ma_small_signals = []
        ma_large_signals = []
        volume_signal = None
        
        if latest_data is not None:
            # Rule 1: Price above 4 Small Moving Averages (3, 5, 10, 20)
            ma_small_periods = [3, 5, 10, 20]
            for period in ma_small_periods:
                ma_col = f"MA_{period}"
                if ma_col in latest_data and pd.notna(latest_data[ma_col]):
                    if current_price > latest_data[ma_col]:
                        ma_small_signals.append(True)
                    else:
                        ma_small_signals.append(False)
            
            # Rule 2: Price above 3 Large Moving Averages (60, 100, 200)
            ma_large_periods = [60, 100, 200]
            for period in ma_large_periods:
                ma_col = f"MA_{period}"
                if ma_col in latest_data and pd.notna(latest_data[ma_col]):
                    if current_price > latest_data[ma_col]:
                        ma_large_signals.append(True)
                    else:
                        ma_large_signals.append(False)
            
            # Rule 3: Volume increase analysis
            if 'Volume_Ratio' in latest_data and 'Volume_Trend' in latest_data:
                volume_ratio = latest_data.get('Volume_Ratio', 1.0)
                volume_trend = latest_data.get('Volume_Trend', False)
                
                # Volume is increasing if:
                # 1. Current volume is above 10-day average (ratio > 1.2)
                # 2. Volume trend is positive (10-day MA > 20-day MA)
                if pd.notna(volume_ratio) and pd.notna(volume_trend):
                    if volume_ratio > 1.2 and volume_trend:
                        volume_signal = True
                    else:
                        volume_signal = False
                else:
                    volume_signal = None
            else:
                volume_signal = None
        
        # Evaluate MA Small Rule (all 4 must be above)
        if len(ma_small_signals) == 4 and all(ma_small_signals):
            scores.append("Buy")
            reasons.append("Harga di atas semua MA kecil (3,5,10,20)")
        elif len(ma_small_signals) == 4 and not any(ma_small_signals):
            scores.append("Sell")
            reasons.append("Harga di bawah semua MA kecil (3,5,10,20)")
        else:
            scores.append("Hold")
            if len(ma_small_signals) > 0:
                above_count = sum(ma_small_signals)
                reasons.append(f"Harga di atas {above_count}/4 MA kecil")
        
        # Evaluate MA Large Rule (all 3 must be above)
        if len(ma_large_signals) == 3 and all(ma_large_signals):
            scores.append("Buy")
            reasons.append("Harga di atas semua MA besar (60,100,200)")
        elif len(ma_large_signals) == 3 and not any(ma_large_signals):
            scores.append("Sell")
            reasons.append("Harga di bawah semua MA besar (60,100,200)")
        else:
            scores.append("Hold")
            if len(ma_large_signals) > 0:
                above_count = sum(ma_large_signals)
                reasons.append(f"Harga di atas {above_count}/3 MA besar")
        
        # Volume Rule
        if volume_signal is True:
            scores.append("Buy")
            reasons.append("Volume menunjukkan peningkatan signifikan")
        elif volume_signal is False:
            scores.append("Sell")
            reasons.append("Volume menunjukkan penurunan")
        else:
            scores.append("Hold")
            reasons.append("Volume data tidak tersedia atau tidak jelas")
        
        # Original rules (keep for backward compatibility)
        # Price prediction score
        if change_pct > 2:
            scores.append("Buy")
            reasons.append(f"Prediksi naik {change_pct:.1f}%")
        elif change_pct < -2:
            scores.append("Sell")
            reasons.append(f"Prediksi turun {change_pct:.1f}%")
        else:
            scores.append("Hold")
            reasons.append(f"Prediksi stabil ({change_pct:.1f}%)")
        
        # RSI score
        if rsi < 30:
            scores.append("Buy")
            reasons.append("RSI oversold (<30)")
        elif rsi > 70:
            scores.append("Sell")
            reasons.append("RSI overbought (>70)")
        else:
            scores.append("Hold")
            reasons.append(f"RSI netral ({rsi:.1f})")
        
        # Sentiment score
        if sentiment_label == "Positif":
            scores.append("Buy")
            reasons.append("Sentimen berita positif")
        elif sentiment_label == "Negatif":
            scores.append("Sell")
            reasons.append("Sentimen berita negatif")
        else:
            scores.append("Hold")
            reasons.append("Sentimen berita netral")
        
        # ==============================
        # ENHANCED TECHNICAL ANALYSIS SCORING
        # ==============================
        
        # Candlestick Pattern Analysis
        if candlestick_analysis and candlestick_analysis.get('latest_pattern'):
            pattern = candlestick_analysis['latest_pattern']
            pattern_signal = pattern['signal']
            confidence = pattern['confidence']
            
            if pattern_signal == "BUY" and confidence > 0.6:
                scores.append("Buy")
                reasons.append(f"Pola candlestick bullish: {pattern['pattern']} (confidence: {confidence:.1%})")
            elif pattern_signal == "SELL" and confidence > 0.6:
                scores.append("Sell")
                reasons.append(f"Pola candlestick bearish: {pattern['pattern']} (confidence: {confidence:.1%})")
            elif pattern_signal == "REVERSAL":
                scores.append("Hold")
                reasons.append(f"Pola reversal: {pattern['pattern']} - tunggu konfirmasi")
        
        # Support/Resistance Analysis
        if support_resistance and support_resistance.get('current_price'):
            current = support_resistance['current_price']
            supports = support_resistance.get('support', [])
            resistances = support_resistance.get('resistance', [])
            
            # Check proximity to support/resistance levels
            for support in supports[:1]:  # Check closest support
                distance_pct = abs(current - support) / current * 100
                if distance_pct < 2:  # Within 2% of support
                    scores.append("Buy")
                    reasons.append(f"Harga mendekati support level Rp{support:,.0f}")
                    break
            
            for resistance in resistances[:1]:  # Check closest resistance
                distance_pct = abs(resistance - current) / current * 100
                if distance_pct < 2:  # Within 2% of resistance
                    scores.append("Sell")
                    reasons.append(f"Harga mendekati resistance level Rp{resistance:,.0f}")
                    break
        
        # Fibonacci Level Analysis
        if fibonacci_levels:
            current = current_price
            fib_38 = fibonacci_levels.get('38.2%', 0)
            fib_61 = fibonacci_levels.get('61.8%', 0)
            
            # Check if price is near key Fibonacci levels
            if fib_38 and abs(current - fib_38) / current * 100 < 1:
                scores.append("Buy")
                reasons.append("Harga di level Fibonacci 38.2% (support potensial)")
            elif fib_61 and abs(current - fib_61) / current * 100 < 1:
                scores.append("Buy")
                reasons.append("Harga di level Fibonacci 61.8% (support kuat)")
        
        # Trend Analysis
        if trend_analysis:
            trend = trend_analysis.get('trend', 'SIDEWAYS')
            strength = trend_analysis.get('strength', 0)
            
            if trend == "UPTREND" and strength > 0.5:
                scores.append("Buy")
                reasons.append(f"Trend naik kuat (strength: {strength:.1%})")
            elif trend == "DOWNTREND" and strength > 0.5:
                scores.append("Sell")
                reasons.append(f"Trend turun kuat (strength: {strength:.1%})")
            elif trend == "SIDEWAYS":
                scores.append("Hold")
                reasons.append("Trend sideways - tunggu breakout")
        
        # Calculate majority with weighted scoring
        buy_count = scores.count("Buy")
        sell_count = scores.count("Sell")
        hold_count = scores.count("Hold")
        
        # Enhanced recommendation logic
        if buy_count >= 4:  # Strong buy signal
            recommendation = "STRONG BUY"
            reason = "Sinyal beli kuat: " + "; ".join(reasons[:3])
        elif buy_count > sell_count and buy_count >= 3:
            recommendation = "BUY"
            reason = "Sinyal beli: " + "; ".join([r for r in reasons if "naik" in r or "di atas" in r or "positif" in r][:2])
        elif sell_count >= 4:  # Strong sell signal
            recommendation = "STRONG SELL"
            reason = "Sinyal jual kuat: " + "; ".join(reasons[:3])
        elif sell_count > buy_count and sell_count >= 3:
            recommendation = "SELL"
            reason = "Sinyal jual: " + "; ".join([r for r in reasons if "turun" in r or "di bawah" in r or "negatif" in r][:2])
        else:
            recommendation = "HOLD"
            reason = "Sinyal campur aduk, tunggu konfirmasi: " + "; ".join(reasons[:2])
        
        # Adjust based on model accuracy
        if backtest_rmse > 100:
            reason += " (Catatan: Model akurasi sedang)"
        
        return {
            "recommendation": recommendation,
            "reason": reason,
            "change_pct": change_pct,
            "buy_score": buy_count,
            "sell_score": sell_count,
            "hold_score": hold_count,
            "ma_small_signals": ma_small_signals,
            "ma_large_signals": ma_large_signals,
            "detailed_reasons": reasons,
            "candlestick_analysis": candlestick_analysis,
            "support_resistance": support_resistance,
            "fibonacci_levels": fibonacci_levels,
            "trend_analysis": trend_analysis
        }

class ModelValidator:
    """Handles model validation and backtesting."""
    
    @staticmethod
    def backtest_model(data: pd.DataFrame, pipeline) -> Dict[str, Any]:
        """Perform simple backtesting for model accuracy evaluation."""
        if len(data) < Config.MIN_DATA_POINTS:
            return {
                "rmse": 0, 
                "accuracy_note": f"Data tidak cukup untuk backtesting (minimal {Config.MIN_DATA_POINTS} hari)."
            }
        
        try:
            features = StockDataProcessor.calculate_technical_indicators(data)
            n = len(features)
            num_test = min(20, n - 1)
            predictions = []
            actuals = []
            
            for test_idx in range(n - num_test, n):
                train_slice = features.iloc[:test_idx]
                if len(train_slice) == 0:
                    continue
                    
                latest = train_slice.iloc[-1]
                input_data = pd.DataFrame([{
                    "Open": float(latest["Open"]),
                    "High": float(latest["High"]),
                    "Low": float(latest["Low"]),
                    "Close": float(latest["Close"]),
                    "Volume": float(latest["Volume"]),
                    "MA_3": float(latest["MA_3"]),
                    "MA_5": float(latest["MA_5"]),
                    "MA_10": float(latest["MA_10"]),
                    "Return": float(latest["Return"]),
                    "Volatility": float(latest["Volatility"]),
                    "RSI": float(latest["RSI"]),
                    "MACD": float(latest["MACD"]),
                    "MACD_Signal": float(latest["MACD_Signal"])
                }])
                
                pred = pipeline.predict(input_data)[0]
                actual = float(features.iloc[test_idx]["Close"])
                predictions.append(pred)
                actuals.append(actual)
            
            if len(predictions) > 0:
                rmse = np.sqrt(mean_squared_error(actuals, predictions))
                note = f"RMSE Backtest ({len(predictions)} hari terakhir): {rmse:.2f} IDR"
            else:
                rmse = 0
                note = "Tidak dapat melakukan backtesting."
            
            return {"rmse": rmse, "accuracy_note": note}
            
        except Exception as e:
            logger.error(f"Backtesting error: {str(e)}")
            return {"rmse": 0, "accuracy_note": "Error dalam backtesting."}

class ChartGenerator:
    """Handles chart generation."""
    
    @staticmethod
    def create_interactive_chart(data: pd.DataFrame, prediction: float, ticker: str, 
                               support_resistance: Dict = None, fibonacci_levels: Dict = None,
                               show_bollinger: bool = True, show_ma: bool = True, 
                               show_fibonacci: bool = True, show_support_resistance: bool = True,
                               show_rsi: bool = True, show_macd: bool = True, show_volume: bool = True):
        """Create comprehensive interactive candlestick chart with technical analysis lines."""
        try:
            # Calculate features if not present
            if 'RSI' not in data.columns:
                data = StockDataProcessor.calculate_technical_indicators(data)
            
            # Validate required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in data.columns for col in required_cols):
                logger.warning("Missing OHLC columns for candlestick chart")
                return None
            
            # Clean data
            data_clean = data[required_cols].dropna()
            if len(data_clean) < 5:
                logger.warning("Insufficient data for chart")
                return None
            
            # Align features to clean data
            common_index = data_clean.index.intersection(data.index)
            data_for_indicators = data.loc[common_index]
            
            # Determine subplot configuration based on enabled indicators
            subplot_titles = [f'Harga {ticker} (Candlestick)']
            row_heights = [0.7]
            rows = 1
            
            if show_volume:
                subplot_titles.append('Volume')
                row_heights.append(0.1)
                rows += 1
                
            if show_rsi:
                subplot_titles.append('RSI')
                row_heights.append(0.1)
                rows += 1
                
            if show_macd:
                subplot_titles.append('MACD')
                row_heights.append(0.1)
                rows += 1
            
            # Adjust row heights to sum to 1.0
            if rows > 1:
                row_heights[0] = 1.0 - sum(row_heights[1:])
            
            # Create subplots with specific subplot types
            subplot_specs = [[{"secondary_y": False}]]  # Main candlestick chart
            
            if show_volume:
                subplot_specs.append([{"secondary_y": False}])  # Volume chart
                
            if show_rsi:
                subplot_specs.append([{"secondary_y": False}])  # RSI chart
                
            if show_macd:
                subplot_specs.append([{"secondary_y": False}])  # MACD chart
            
            fig = make_subplots(
                rows=rows, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                subplot_titles=subplot_titles,
                row_heights=row_heights,
                specs=subplot_specs
            )
            
            # Candlestick chart
            fig.add_trace(
                go.Candlestick(
                    x=data_clean.index,
                    open=data_clean['Open'],
                    high=data_clean['High'],
                    low=data_clean['Low'],
                    close=data_clean['Close'],
                    name='Candlestick',
                    increasing_line_color='#00FF00',
                    decreasing_line_color='#FF0000',
                    hovertext=[f'<b>{date}</b><br>Open: {open_val:.2f}<br>High: {high:.2f}<br>Low: {low:.2f}<br>Close: {close:.2f}' 
                              for date, open_val, high, low, close in zip(data_clean.index, data_clean['Open'], 
                                                                         data_clean['High'], data_clean['Low'], data_clean['Close'])],
                    hoverinfo='text'
                ),
                row=1, col=1
            )
            
            # Conditional indicators on main chart
            if show_bollinger:
                ChartGenerator._add_bollinger_bands(fig, data_for_indicators, row=1)
            
            if show_ma:
                ChartGenerator._add_moving_averages(fig, data_for_indicators, row=1)
            
            # Add Fibonacci and Support/Resistance ONLY to main chart (row=1)
            # These should NOT appear on volume, RSI, or MACD charts
            if show_fibonacci and fibonacci_levels and isinstance(fibonacci_levels, dict):
                ChartGenerator._add_fibonacci_lines(fig, fibonacci_levels, data_clean.index, row=1)
            
            if show_support_resistance and support_resistance and isinstance(support_resistance, dict):
                ChartGenerator._add_support_resistance_lines(fig, support_resistance, data_clean.index, row=1)
            
            # Track current row for subplots
            current_row = 1
            
            # Volume subplot - ONLY volume bars, no other indicators
            if show_volume:
                current_row += 1
                colors = ['green' if close > open_val else 'red' 
                         for open_val, close in zip(data_clean['Open'], data_clean['Close'])]
                fig.add_trace(
                    go.Bar(
                        x=data_clean.index,
                        y=data_clean['Volume'],
                        name='Volume',
                        marker_color=colors,
                        opacity=0.7,
                        visible=True,
                        hovertext=[f'<b>{date}</b><br>Volume: {volume:,.0f}' 
                                  for date, volume in zip(data_clean.index, data_clean['Volume'])],
                        hoverinfo='text',
                        showlegend=True
                    ),
                    row=current_row, col=1
                )
            
            # RSI subplot
            if show_rsi:
                current_row += 1
                ChartGenerator._add_rsi(fig, data_for_indicators, row=current_row)
            
            # MACD subplot
            if show_macd:
                current_row += 1
                ChartGenerator._add_macd(fig, data_for_indicators, row=current_row)
            
            # Update layout
            fig.update_layout(
                title=f"📊 Chart Interaktif Saham {ticker}",
                title_font_size=18,
                height=1400,
                showlegend=True,
                hovermode='x unified'
            )
            
            # Optimize Y-axis range for better precision
            # Calculate optimal Y-axis range based on actual data AND indicators
            price_data = data_clean[['High', 'Low', 'Close']].values.flatten()
            price_min = np.min(price_data)
            price_max = np.max(price_data)
            
            # Include Fibonacci and Support/Resistance levels in Y-axis calculation
            all_levels = []
            if fibonacci_levels and isinstance(fibonacci_levels, dict):
                for key, value in fibonacci_levels.items():
                    if key not in ['High', 'Low'] and isinstance(value, (int, float)):
                        all_levels.append(value)
            
            if support_resistance and isinstance(support_resistance, dict):
                if 'support' in support_resistance:
                    all_levels.extend([s for s in support_resistance['support'] if isinstance(s, (int, float))])
                if 'resistance' in support_resistance:
                    all_levels.extend([r for r in support_resistance['resistance'] if isinstance(r, (int, float))])
            
            # Expand Y-axis range to include all levels
            if all_levels:
                indicator_min = min(all_levels)
                indicator_max = max(all_levels)
                price_min = min(price_min, indicator_min)
                price_max = max(price_max, indicator_max)
            
            # Add 10% padding for better visualization of indicators
            price_range = price_max - price_min
            padding = price_range * 0.10  # Increased padding
            y_min = max(0, price_min - padding)  # Don't go below 0
            y_max = price_max + padding
            
            # Update Y-axis range for the main price chart
            fig.update_yaxes(
                range=[y_min, y_max],
                row=1, col=1
            )
            
            # Configure Y-axis for volume chart if volume is shown
            if show_volume and len(data_clean) > 0:
                volume_data = data_clean['Volume']
                volume_min = volume_data.min()
                volume_max = volume_data.max()
                volume_range = volume_max - volume_min
                volume_padding = volume_range * 0.1  # 10% padding
                
                fig.update_yaxes(
                    range=[max(0, volume_min - volume_padding), volume_max + volume_padding],
                    title_text="Volume",
                    row=2, col=1
                )
            
            # Optimize X-axis range for tighter horizontal spacing
            # Calculate optimal X-axis range based on actual data dates
            if len(data_clean) > 0:
                x_min = data_clean.index.min()
                x_max = data_clean.index.max()
                
                # Add minimal padding (1-2 days) for better visualization
                time_range = x_max - x_min
                padding_days = max(1, int(len(data_clean) * 0.02))  # 2% of data length or minimum 1 day
                x_padding = pd.Timedelta(days=padding_days)
                
                x_start = x_min - x_padding
                x_end = x_max + x_padding
                
                # Update X-axis range for all subplots
                fig.update_xaxes(range=[x_start, x_end])
            
            return fig
            
        except Exception as e:
            logger.error(f"Chart generation error: {str(e)}")
            return None
    
    @staticmethod
    def create_mplfinance_chart(data: pd.DataFrame, prediction: float, ticker: str):
        """Create candlestick chart using mplfinance library."""
        try:
            # Validate required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in data.columns for col in required_cols):
                logger.warning("Missing OHLC columns for mplfinance chart")
                return None
            
            # Clean data and prepare for mplfinance
            data_clean = data[required_cols].dropna()
            if len(data_clean) < 5:
                logger.warning("Insufficient data for chart")
                return None
            
            # Calculate technical indicators if not present
            if 'RSI' not in data.columns:
                data = StockDataProcessor.calculate_technical_indicators(data)
            
            # Prepare additional plots for technical indicators
            apds = []
            panel_count = 1  # Start with 1 for main candlestick panel
            
            # Add RSI subplot if available
            if 'RSI' in data.columns:
                rsi_data = data['RSI'].dropna()
                if len(rsi_data) > 0:
                    rsi_panel = panel_count  # Use current panel_count as panel number
                    apds.append(mpf.make_addplot(rsi_data, panel=rsi_panel, color='purple', ylabel='RSI'))
                    panel_count += 1
            
            # Add MACD subplot if available
            if all(col in data.columns for col in ['MACD', 'MACD_Signal']):
                macd_data = data['MACD'].dropna()
                macd_signal = data['MACD_Signal'].dropna()
                if len(macd_data) > 0 and len(macd_signal) > 0:
                    macd_panel = panel_count  # Use current panel_count as panel number
                    apds.append(mpf.make_addplot(macd_data, panel=macd_panel, color='blue', ylabel='MACD'))
                    apds.append(mpf.make_addplot(macd_signal, panel=macd_panel, color='red'))
                    panel_count += 1
            
            # Add moving averages if available (these go on main panel)
            ma_colors = {'MA_5': 'orange', 'MA_10': 'green', 'MA_20': 'red'}
            for ma_col, color in ma_colors.items():
                if ma_col in data.columns:
                    ma_data = data[ma_col].dropna()
                    if len(ma_data) > 0:
                        apds.append(mpf.make_addplot(ma_data, color=color, width=1))
            
            # Calculate total panels: main + volume + indicator panels
            # mplfinance panel structure: main panel (0) + volume panel (1) + indicator panels (2, 3, ...)
            # panel_count includes main panel, so indicator panels = panel_count - 1
            indicator_panels = panel_count - 1  # Subtract 1 because panel_count started at 1 (main panel)
            
            # Calculate panel ratios: main + volume + indicators
            # Note: mplfinance automatically adds volume panel, so total = main + volume + indicators
            if indicator_panels == 0:  # Main + Volume only (no indicators)
                panel_ratios = (3, 1)
            elif indicator_panels == 1:  # Main + Volume + 1 indicator (RSI or MACD)
                panel_ratios = (3, 1, 1)
            elif indicator_panels == 2:  # Main + Volume + 2 indicators (RSI + MACD)
                panel_ratios = (3, 1, 1, 1)
            else:  # Fallback for any other case
                panel_ratios = (3, 1) + tuple([1] * indicator_panels)
            
            # Create the plot
            fig, axes = mpf.plot(
                data_clean,
                type='candle',
                style='charles',
                title=f'📊 Chart Candlestick {ticker} (mplfinance)',
                ylabel='Harga (IDR)',
                volume=True,
                addplot=apds if apds else None,
                figsize=(12, 10),
                panel_ratios=panel_ratios,
                returnfig=True,
                warn_too_much_data=False
            )
            
            # Optimize Y-axis range for better precision
            # Calculate optimal Y-axis range based on actual data
            price_data = data_clean[['High', 'Low', 'Close']].values.flatten()
            price_min = np.min(price_data)
            price_max = np.max(price_data)
            
            # Add 5% padding for better visualization
            price_range = price_max - price_min
            padding = price_range * 0.05
            y_min = max(0, price_min - padding)  # Don't go below 0
            y_max = price_max + padding
            
            # Set Y-axis limits for the main price chart (first axis)
            if axes and len(axes) > 0:
                axes[0].set_ylim(y_min, y_max)
                
                # Optimize X-axis range for tighter horizontal spacing
                if len(data_clean) > 0:
                    x_min_idx = 0
                    x_max_idx = len(data_clean) - 1
                    
                    # Add minimal padding for better visualization
                    padding_idx = max(1, int(len(data_clean) * 0.02))  # 2% of data length or minimum 1
                    
                    x_start_idx = max(0, x_min_idx - padding_idx)
                    x_end_idx = min(len(data_clean) - 1, x_max_idx + padding_idx)
                    
                    # Set X-axis limits for the main price chart
                    axes[0].set_xlim(x_start_idx, x_end_idx)
            
            # Add prediction point - REMOVED as requested
            
            # Convert to bytes for Streamlit
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            buf.seek(0)
            
            return buf
            
        except Exception as e:
            logger.error(f"mplfinance chart generation error: {str(e)}")
            return None
    
    @staticmethod
    def _add_bollinger_bands(fig, data, row=1):
        """Add Bollinger Bands to chart."""
        bb_cols = ['BB_Upper', 'BB_Lower', 'BB_Middle']
        if all(col in data.columns for col in bb_cols):
            bb_upper = data['BB_Upper'].dropna()
            bb_lower = data['BB_Lower'].dropna()
            bb_middle = data['BB_Middle'].dropna()
            
            if len(bb_upper) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=bb_upper.index, y=bb_upper,
                        line=dict(color='gray', width=1, dash='dash'),
                        name='BB Upper',
                        visible='legendonly'
                    ), row=row, col=1
                )
                fig.add_trace(
                    go.Scatter(
                        x=bb_lower.index, y=bb_lower,
                        line=dict(color='gray', width=1, dash='dash'),
                        name='BB Lower',
                        visible='legendonly'
                    ), row=row, col=1
                )
                fig.add_trace(
                    go.Scatter(
                        x=bb_middle.index, y=bb_middle,
                        line=dict(color='blue', width=1),
                        name='BB Middle',
                        visible='legendonly'
                    ), row=row, col=1
                )
    
    @staticmethod
    def _add_moving_averages(fig, data, row=1):
        """Add moving averages to chart."""
        ma_configs = [
            ('MA_5', 'orange', 'MA 5'),
            ('MA_10', 'green', 'MA 10'),
            ('MA_20', 'red', 'MA 20')
        ]
        
        for ma_col, color, name in ma_configs:
            if ma_col in data.columns:
                ma_series = data[ma_col].dropna()
                if len(ma_series) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=ma_series.index, y=ma_series,
                            line=dict(color=color, width=2),
                            name=name,
                            mode='lines',
                            visible='legendonly'
                        ), row=row, col=1
                    )
    
    @staticmethod
    def _add_rsi(fig, data, row):
        """Add RSI indicator."""
        if 'RSI' in data.columns:
            rsi_series = data['RSI'].dropna()
            if len(rsi_series) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=rsi_series.index, y=rsi_series,
                        line=dict(color='purple', width=2),
                        name='RSI',
                        visible=True
                    ), row=row, col=1
                )
        
        # Add RSI levels with clear overbought/oversold zones
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=row, col=1, 
                     annotation_text="Overbought (70)", annotation_position="right")
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=row, col=1,
                     annotation_text="Oversold (30)", annotation_position="right")
        fig.add_hline(y=50, line_dash="dot", line_color="gray", row=row, col=1,
                     annotation_text="Neutral (50)", annotation_position="right")
    
    @staticmethod
    def _add_macd(fig, data, row):
        """Add MACD indicator with enhanced visualization."""
        macd_cols = ['MACD', 'MACD_Signal', 'MACD_Hist']
        if all(col in data.columns for col in macd_cols):
            macd_series = data['MACD'].dropna()
            macd_signal = data['MACD_Signal'].dropna()
            macd_hist = data['MACD_Hist'].dropna()
            
            if len(macd_series) > 0:
                # MACD Line
                fig.add_trace(
                    go.Scatter(
                        x=macd_series.index, y=macd_series,
                        line=dict(color='blue', width=2),
                        name='MACD',
                        visible=True
                    ), row=row, col=1
                )
                
                # Signal Line
                fig.add_trace(
                    go.Scatter(
                        x=macd_signal.index, y=macd_signal,
                        line=dict(color='orange', width=2),
                        name='Signal',
                        visible=True
                    ), row=row, col=1
                )
                
                # Histogram with improved colors
                hist_colors = ['green' if val > 0 else 'red' for val in macd_hist]
                fig.add_trace(
                    go.Bar(
                        x=macd_hist.index, y=macd_hist,
                        marker_color=hist_colors,
                        opacity=0.6,
                        name='Histogram',
                        visible=True
                    ), row=row, col=1
                )
                
                # Add zero line for reference
                fig.add_hline(y=0, line_dash="dot", line_color="gray", row=row, col=1)

    @staticmethod
    def _add_fibonacci_lines(fig, fibonacci_levels: Dict, x_range, row=1):
        """Add Fibonacci retracement lines to the chart."""
        if not fibonacci_levels:
            return
            
        # Fibonacci colors and levels
        fib_colors = {
            '23.6%': '#FF6B6B',  # Light red
            '38.2%': '#4ECDC4',  # Teal
            '50.0%': '#45B7D1',  # Blue
            '61.8%': '#96CEB4',  # Light green
            '78.6%': '#FFEAA7'   # Light yellow
        }
        
        # Get x-axis range from the data index
        x_start = x_range[0]
        x_end = x_range[-1]
        
        # Add one main legend entry for all Fibonacci lines
        first_level = True
        
        # Add horizontal lines for each Fibonacci level using go.Scatter
        for level_name, price in fibonacci_levels.items():
            if level_name in fib_colors and isinstance(price, (int, float)):
                
                # Create horizontal line using go.Scatter - ONLY for main chart
                fig.add_trace(
                    go.Scatter(
                        x=[x_start, x_end],
                        y=[price, price],
                        mode='lines+text',
                        line=dict(
                            color=fib_colors[level_name],
                            width=2.5,
                            dash='dash'
                        ),
                        text=[f"Fib {level_name}: Rp{price:,.0f}", ""],
                        textposition="middle right",
                        textfont=dict(
                            size=14, 
                            color='white',  # Warna putih untuk kontras maksimal
                            family="Arial Black"
                        ),
                        name='FIB' if first_level else f'Fib {level_name}',
                        showlegend=first_level,  # Only show legend for first trace
                        legendgroup='fibonacci',
                        visible=True,
                        hovertemplate=f'Fib {level_name}: Rp{price:,.0f}<extra></extra>',
                        xaxis='x',  # Explicitly bind to first subplot x-axis
                        yaxis='y'   # Explicitly bind to first subplot y-axis
                    ), row=row, col=1
                )
                
                first_level = False

    @staticmethod
    def _add_support_resistance_lines(fig, support_resistance: Dict, x_range, row=1):
        """Add support and resistance lines to the chart."""
        if not support_resistance:
            return
            
        # Get x-axis range from the data index
        x_start = x_range[0]
        x_end = x_range[-1]
        
        # Add support lines (green)
        if 'support' in support_resistance and support_resistance['support']:
            for i, support_level in enumerate(support_resistance['support'][:3]):
                if isinstance(support_level, (int, float)):
                    
                    # Create horizontal line using go.Scatter - ONLY for main chart
                    fig.add_trace(
                        go.Scatter(
                            x=[x_start, x_end],
                            y=[support_level, support_level],
                            mode='lines+text',
                            line=dict(
                                color='#2ECC71',  # Green
                                width=3,
                                dash='solid'
                            ),
                            text=[f"Support {i+1}: Rp{support_level:,.0f}", ""],
                            textposition="middle left",
                            textfont=dict(
                                size=14, 
                                color='white',  # Warna putih untuk kontras maksimal
                                family="Arial Black"
                            ),
                            name=f'Support {i+1}',
                            showlegend=True,
                            legendgroup='support_resistance',
                            visible=True,
                            hovertemplate=f'Support {i+1}: Rp{support_level:,.0f}<extra></extra>',
                            xaxis='x',  # Explicitly bind to first subplot x-axis
                            yaxis='y'   # Explicitly bind to first subplot y-axis
                        ), row=row, col=1
                    )
        
        # Add resistance lines (red)
        if 'resistance' in support_resistance and support_resistance['resistance']:
            for i, resistance_level in enumerate(support_resistance['resistance'][:3]):
                if isinstance(resistance_level, (int, float)):
                    
                    # Create horizontal line using go.Scatter - ONLY for main chart
                    fig.add_trace(
                        go.Scatter(
                            x=[x_start, x_end],
                            y=[resistance_level, resistance_level],
                            mode='lines+text',
                            line=dict(
                                color='#E74C3C',  # Red
                                width=3,
                                dash='solid'
                            ),
                            text=[f"Resistance {i+1}: Rp{resistance_level:,.0f}", ""],
                            textposition="middle left",
                            textfont=dict(
                                size=14, 
                                color='white',  # Warna putih untuk kontras maksimal
                                family="Arial Black"
                            ),
                            name=f'Resistance {i+1}',
                            showlegend=True,
                            legendgroup='support_resistance',
                            visible=True,
                            hovertemplate=f'Resistance {i+1}: Rp{resistance_level:,.0f}<extra></extra>',
                            xaxis='x',  # Explicitly bind to first subplot x-axis
                            yaxis='y'   # Explicitly bind to first subplot y-axis
                        ), row=row, col=1
                    )

# ==============================
# Utility Functions
# ==============================
def safe_float(val: Any) -> float:
    """Safely convert value to float."""
    if isinstance(val, (pd.Series, pd.DataFrame)):
        return float(val.iloc[-1])
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0

def prepare_model_input(latest_data: pd.Series) -> pd.DataFrame:
    """Prepare input data for model prediction."""
    return pd.DataFrame([{
        "Open": safe_float(latest_data.get("Open")),
        "High": safe_float(latest_data.get("High")),
        "Low": safe_float(latest_data.get("Low")),
        "Close": safe_float(latest_data.get("Close")),
        "Volume": safe_float(latest_data.get("Volume")),
        "MA_3": safe_float(latest_data.get("MA_3")),
        "MA_5": safe_float(latest_data.get("MA_5")),
        "MA_10": safe_float(latest_data.get("MA_10")),
        "Return": safe_float(latest_data.get("Return")),
        "Volatility": safe_float(latest_data.get("Volatility")),
        "RSI": safe_float(latest_data.get("RSI")),
        "MACD": safe_float(latest_data.get("MACD")),
        "MACD_Signal": safe_float(latest_data.get("MACD_Signal"))
    }])

# ==============================
# Main Application
# ==============================
def main():
    """Main application function."""
    
    # Check authentication first
    if not check_authentication():
        show_login_popup()
        return
    
    # Add logout button in sidebar
    with st.sidebar:
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            logout()
    
    # Load model
    pipeline = load_prediction_model()
    
    # Sidebar
    st.sidebar.header("📊 Input Saham (IDX)")
    ticker_input = st.sidebar.text_input(
        "Kode Saham (tanpa .JK)", 
        value=Config.DEFAULT_TICKER, 
        help="Masukkan kode saham IDX, misal: BBCA, BBRI, BMRI, TLKM"
    )
    
    period = st.sidebar.selectbox(
        "Periode Data",
        options=["1Y", "6M", "3M", "1M"],
        index=0,
        help="Pilih rentang data untuk chart"
    )
    
    days_map = {"1Y": 365, "6M": 180, "3M": 90, "1M": 30}
    days = days_map[period]
    
    chart_type = st.sidebar.radio(
        "Jenis Chart", 
        ["Candlestick (Interaktif)", "Candlestick (mplfinance)", "Line (Sederhana)"], 
        index=0
    )
    
    st.sidebar.markdown("---")
    
    news_count = st.sidebar.slider(
        "Jumlah Berita", 
        min_value=1, 
        max_value=Config.MAX_NEWS_ITEMS, 
        value=5
    )
    
    predict_button = st.sidebar.button("🔮 Prediksi Harga Saham")
    
    # Main content
    st.title("📈 Prediksi dan Teknikal Rencong Trade")
    st.write("""
    Aplikasi ini memprediksi **harga penutupan saham IDX** menggunakan machine learning 
    dengan analisis teknis lengkap, sentimen berita, dan rekomendasi investasi.
    
    **⚠️ Disclaimer:** Ini bukan saran keuangan profesional, gunakan untuk edukasi saja.
    """)
    
    if predict_button:
        with st.spinner(f"Mengambil data {period} dan berita dari {ticker_input.upper()}..."):
            ticker = f"{ticker_input.strip().upper()}.JK"
            
            # Fetch and process data
            stock_data = StockDataProcessor.fetch_stock_data(ticker, days)
            
            if stock_data.empty:
                st.error(f"❌ Tidak ada data untuk {ticker_input.upper()}. Pastikan kode saham benar.")
                return
            
            st.success(f"✅ Data berhasil diambil ({len(stock_data)} baris)")
            st.write(f"📅 Periode: {stock_data.index.min().date()} — {stock_data.index.max().date()}")
            
            # Calculate technical indicators
            stock_data = StockDataProcessor.calculate_technical_indicators(stock_data)
            latest_data = stock_data.iloc[-1]
            
            # Initialize analysis variables
            support_resistance = {}
            fibonacci_levels = {}
            
            # Perform advanced technical analysis if stock data is available
            if len(stock_data) > 20:
                # Support/Resistance analysis
                support_resistance = SupportResistanceAnalyzer.find_support_resistance(stock_data)
                
                # Fibonacci levels
                fibonacci_levels = SupportResistanceAnalyzer.calculate_fibonacci_levels(stock_data)
                

                
                # Ensure we have valid data, if not create fallback
                if not support_resistance or (not support_resistance.get('support') and not support_resistance.get('resistance')):
                    current_price = stock_data['Close'].iloc[-1]
                    price_range = stock_data['High'].max() - stock_data['Low'].min()
                    
                    # Create fallback support/resistance levels
                    support_resistance = {
                        'support': [current_price - price_range * 0.05, current_price - price_range * 0.10],
                        'resistance': [current_price + price_range * 0.05, current_price + price_range * 0.10],
                        'current_price': current_price
                    }
                    st.info("📊 Menggunakan level Support/Resistance fallback")
                
                if not fibonacci_levels:
                    # Create fallback Fibonacci levels
                    high = stock_data['High'].max()
                    low = stock_data['Low'].min()
                    diff = high - low
                    
                    fibonacci_levels = {
                        'High': high,
                        'Low': low,
                        '23.6%': high - (diff * 0.236),
                        '38.2%': high - (diff * 0.382),
                        '50.0%': high - (diff * 0.500),
                        '61.8%': high - (diff * 0.618),
                        '78.6%': high - (diff * 0.786)
                    }
                    st.info("📐 Menggunakan level Fibonacci fallback")
            
            # Make prediction
            input_data = prepare_model_input(latest_data)
            prediction = safe_float(pipeline.predict(input_data)[0])
            
            # Backtesting
            backtest_results = ModelValidator.backtest_model(stock_data, pipeline)
            st.info(backtest_results["accuracy_note"])
            
            # Display chart
            st.subheader(f"📊 Chart {ticker}")
            
            # All Technical Indicators are now permanently enabled
            st.markdown("### 📊 Chart dengan Semua Indikator Teknikal")
            st.info("📈 Bollinger Bands | 📊 Moving Averages | 🌀 Fibonacci | 🔗 Support/Resistance | ⚡ RSI | 📉 MACD | 📊 Volume")
            
            # Set all indicators to True permanently
            show_bollinger = True
            show_ma = True
            show_fibonacci = True
            show_support_resistance = True
            show_rsi = True
            show_macd = True
            show_volume = True
            
            st.markdown("---")
            if chart_type == "Candlestick (Interaktif)":
                fig = ChartGenerator.create_interactive_chart(
                    stock_data, prediction, ticker, 
                    support_resistance, fibonacci_levels,
                    show_bollinger=show_bollinger,
                    show_ma=show_ma,
                    show_fibonacci=show_fibonacci,
                    show_support_resistance=show_support_resistance,
                    show_rsi=show_rsi,
                    show_macd=show_macd,
                    show_volume=show_volume
                )
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Gagal membuat chart interaktif, menggunakan chart sederhana.")
            elif chart_type == "Candlestick (mplfinance)":
                chart_buffer = ChartGenerator.create_mplfinance_chart(stock_data, prediction, ticker)
                if chart_buffer:
                    st.image(chart_buffer, caption=f"Chart Candlestick {ticker} menggunakan mplfinance")
                else:
                    st.warning("Gagal membuat chart mplfinance, menggunakan chart interaktif sebagai alternatif.")
                    # Clear any previous charts before showing fallback
                    st.empty()
                    # Fallback to interactive chart
                    interactive_fig = ChartGenerator.create_interactive_chart(
                        stock_data, prediction, ticker,
                        support_resistance, fibonacci_levels,
                        show_bollinger=show_bollinger,
                        show_ma=show_ma,
                        show_fibonacci=show_fibonacci,
                        show_support_resistance=show_support_resistance,
                        show_rsi=show_rsi,
                        show_macd=show_macd,
                        show_volume=show_volume
                    )
                    if interactive_fig:
                        st.plotly_chart(interactive_fig, use_container_width=True)
                    else:
                        st.error("Gagal membuat semua jenis chart.")
            
            # Display metrics
            display_prediction_metrics(latest_data, prediction)
            
            # Technical indicators
            display_technical_indicators(latest_data)
            
            # News and sentiment
            news_items = NewsProvider.fetch_stock_news(ticker, news_count)
            sentiment_results = display_news_and_sentiment(news_items)
            
            # Investment recommendation
            display_investment_recommendation(
                prediction, 
                safe_float(latest_data.get("Close")), 
                safe_float(latest_data.get("RSI")), 
                sentiment_results["label"], 
                backtest_results["rmse"],
                ticker,
                latest_data,
                stock_data
            )
            
            # ==============================
            # 4. FUNDAMENTAL
            # ==============================
            st.subheader("💹 Fundamental")
            
            @st.cache_data
            def get_fundamental(ticker):
                stock = yf.Ticker(ticker)
                info = stock.info
                keys = ["trailingPE", "forwardPE", "priceToBook", "dividendYield", "marketCap"]
                return {k: info.get(k, None) for k in keys}
            
            fund = get_fundamental(ticker)
            df_fund = pd.DataFrame([fund]).T.reset_index()
            df_fund.columns = ["Indikator", "Nilai"]
            st.table(df_fund)
            
            # ==============================
            # 5. BROKER SUMMARY
            # ==============================
            st.subheader("🏦 Broker Summary (Top 3 Buy & Sell)")
            
            @st.cache_data
            def get_brokersum(ticker_code):
                """
                Contoh fungsi simulasi (karena data broker summary IDX real-time butuh scraping atau API berbayar)
                Kamu bisa ganti dengan API IndoPremier, RTI, atau IDX Broker Summary resmi.
                """
                # Simulasi data
                data = {
                    "Broker": ["YP", "CC", "MG", "DX", "NI"],
                    "Buy_Lot": [120000, 90000, 85000, 60000, 50000],
                    "Sell_Lot": [100000, 110000, 95000, 40000, 30000]
                }
                df = pd.DataFrame(data)
                top_buy = df.nlargest(3, "Buy_Lot")
                top_sell = df.nlargest(3, "Sell_Lot")
                return top_buy, top_sell
            
            top_buy, top_sell = get_brokersum(ticker)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 🟢 Top 3 Buyer")
                st.dataframe(top_buy)
            with col2:
                st.markdown("### 🔴 Top 3 Seller")
                st.dataframe(top_sell)
    
    else:
        st.info("💡 Masukkan kode saham di sidebar dan tekan **Prediksi Harga Saham** untuk memulai.")

def display_prediction_metrics(latest_data: pd.Series, prediction: float):
    """Display prediction metrics."""
    st.subheader("🔮 Hasil Prediksi & Analisis")
    
    col1, col2, col3 = st.columns(3)
    
    close_value = safe_float(latest_data.get("Close"))
    rsi_value = safe_float(latest_data.get("RSI"))
    
    change = prediction - close_value
    change_pct = (change / close_value) * 100 if close_value != 0 else 0
    
    col1.metric("Harga Saat Ini", f"Rp{close_value:,.0f}")
    col2.metric("Prediksi Harga", f"Rp{prediction:,.0f}", delta=f"{change_pct:+.2f}%")
    col3.metric("RSI Saat Ini", f"{rsi_value:.1f}", delta="Overbought >70 / Oversold <30")

def display_technical_indicators(latest_data: pd.Series):
    """Display technical indicators with detailed explanations."""
    st.subheader("📋 Indikator Teknis")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # MACD
    macd_value = safe_float(latest_data.get("MACD"))
    col1.metric("MACD", f"{macd_value:.2f}")
    with col1.expander("ℹ️ Apa itu MACD?"):
        st.write("""
        **MACD (Moving Average Convergence Divergence)**
        
        📊 **Fungsi:** Mengukur momentum dan trend perubahan harga
        
        📈 **Cara Kerja:** 
        - Menghitung selisih antara EMA 12 hari dan EMA 26 hari
        - Nilai positif = momentum naik
        - Nilai negatif = momentum turun
        
        🎯 **Interpretasi:**
        - MACD > 0: Sinyal bullish (harga cenderung naik)
        - MACD < 0: Sinyal bearish (harga cenderung turun)
        - Crossover dengan signal line = sinyal beli/jual
        """)
    
    # MACD Signal
    macd_signal_value = safe_float(latest_data.get("MACD_Signal"))
    col2.metric("MACD Signal", f"{macd_signal_value:.2f}")
    with col2.expander("ℹ️ Apa itu MACD Signal?"):
        st.write("""
        **MACD Signal Line**
        
        📊 **Fungsi:** Garis sinyal untuk konfirmasi perubahan trend
        
        📈 **Cara Kerja:**
        - EMA 9 hari dari nilai MACD
        - Digunakan untuk menghaluskan sinyal MACD
        
        🎯 **Interpretasi:**
        - MACD > Signal: Sinyal beli (bullish crossover)
        - MACD < Signal: Sinyal jual (bearish crossover)
        - Semakin jauh jarak = semakin kuat momentum
        """)
    
    # Volatilitas
    volatility_value = safe_float(latest_data.get("Volatility")) * 100
    col3.metric("Volatilitas", f"{volatility_value:.2f}%")
    with col3.expander("ℹ️ Apa itu Volatilitas?"):
        st.write("""
        **Volatilitas (10 Hari)**
        
        📊 **Fungsi:** Mengukur tingkat fluktuasi harga saham
        
        📈 **Cara Kerja:**
        - Standar deviasi return harian selama 10 hari
        - Dinyatakan dalam persentase
        
        🎯 **Interpretasi:**
        - Volatilitas tinggi (>3%): Harga sangat berfluktuasi, risiko tinggi
        - Volatilitas sedang (1-3%): Pergerakan normal
        - Volatilitas rendah (<1%): Harga relatif stabil
        
        ⚠️ **Catatan:** Volatilitas tinggi = peluang profit besar tapi risiko juga besar
        """)
    
    # MA 20
    ma20_value = safe_float(latest_data.get("MA_20"))
    col4.metric("MA 20", f"Rp{ma20_value:,.0f}")
    with col4.expander("ℹ️ Apa itu MA 20?"):
        st.write(f"""
        **Moving Average 20 Hari**
        
        📊 **Fungsi:** Menunjukkan trend harga jangka menengah
        
        📈 **Cara Kerja:**
        - Rata-rata harga penutupan 20 hari terakhir
        - Menghaluskan fluktuasi harga harian
        
        🎯 **Interpretasi:**
        - Harga > MA 20: Trend bullish (naik)
        - Harga < MA 20: Trend bearish (turun)
        - MA 20 naik: Momentum positif
        - MA 20 turun: Momentum negatif
        
        📊 **Status Saat Ini:**
        - Harga sekarang: Rp{safe_float(latest_data.get("Close")):,.0f}
        - {"🟢 Di atas MA 20 (Bullish)" if safe_float(latest_data.get("Close")) > ma20_value else "🔴 Di bawah MA 20 (Bearish)"}
        """)
    
    # Tambahan penjelasan umum
    st.info("""
    💡 **Tips Penggunaan Indikator Teknis:**
    - Gunakan kombinasi beberapa indikator untuk konfirmasi sinyal
    - MACD bagus untuk momentum, MA untuk trend, Volatilitas untuk risk management
    - Indikator teknis tidak 100% akurat, selalu pertimbangkan faktor fundamental
    - Cocokkan dengan analisis volume dan sentimen berita untuk hasil terbaik
    """)

def display_news_and_sentiment(news_items: List[Dict]) -> Dict[str, Any]:
    """Display news and sentiment analysis."""
    st.subheader("📰 Berita & Sentimen")
    
    if news_items:
        sentiment_results = SentimentAnalyzer.analyze_news_batch(news_items)
        
        col1, col2 = st.columns(2)
        col1.metric("Sentimen Keseluruhan", sentiment_results["label"])
        col2.metric("Skor Sentimen", f"{sentiment_results['compound']:.3f}")
        
        st.write("**Berita Terkini:**")
        for item in news_items:
            with st.expander(f"**{item['title']}**"):
                item_sentiment = SentimentAnalyzer.analyze_text(item["title"])
                st.caption(f"**Sumber:** {item['publisher']} | **Waktu:** {item['time']}")
                st.caption(f"**Sentimen:** {item_sentiment['label']} (skor: {item_sentiment['compound']:.3f})")
                st.markdown(f"[Baca Selengkapnya]({item['link']})")
        
        return sentiment_results
    else:
        st.warning("Tidak ada berita tersedia.")
        return {"label": "Netral", "compound": 0.0}

def display_investment_recommendation(
    prediction: float, 
    current_price: float, 
    rsi: float, 
    sentiment_label: str, 
    rmse: float, 
    ticker: str,
    latest_data: pd.Series = None,
    stock_data: pd.DataFrame = None
):
    """Display investment recommendation with enhanced trading rules."""
    st.subheader("💡 Rekomendasi Investasi")
    
    reco_results = RecommendationEngine.generate_recommendation(
        prediction, current_price, rsi, sentiment_label, rmse, latest_data, stock_data
    )
    
    # Display main recommendation with color coding
    recommendation = reco_results["recommendation"]
    if "STRONG BUY" in recommendation:
        st.success(f"🚀 **{recommendation}** untuk {ticker}")
    elif "BUY" in recommendation:
        st.success(f"📈 **{recommendation}** untuk {ticker}")
    elif "STRONG SELL" in recommendation:
        st.error(f"📉 **{recommendation}** untuk {ticker}")
    elif "SELL" in recommendation:
        st.warning(f"⚠️ **{recommendation}** untuk {ticker}")
    else:
        st.info(f"⏸️ **{recommendation}** untuk {ticker}")
    
    st.metric(
        "Perubahan Prediksi",
        f"{reco_results['change_pct']:+.2f}%",
        delta=f"Target: Rp{prediction:,.0f}"
    )
    
    st.info(f"**Alasan:** {reco_results['reason']}")
    
    # Enhanced Breakdown with new trading rules
    st.write("**📊 Breakdown Indikator Trading:**")
    
    # Create detailed breakdown
    breakdown_data = {
        "Kategori": [],
        "Indikator": [],
        "Status": [],
        "Sinyal": []
    }
    
    # Candlestick Pattern Analysis
    if 'candlestick_analysis' in reco_results and reco_results['candlestick_analysis']:
        candlestick = reco_results['candlestick_analysis']
        if candlestick['patterns']:
            for pattern in candlestick['patterns'][:3]:  # Show top 3 patterns
                breakdown_data["Kategori"].append("Candlestick")
                breakdown_data["Indikator"].append(pattern['pattern'])
                breakdown_data["Status"].append(f"Confidence: {pattern['confidence']:.1%}")
                breakdown_data["Sinyal"].append(
                    "🟢 BUY" if pattern['signal'] == "BUY" else 
                    "🔴 SELL" if pattern['signal'] == "SELL" else "🟡 HOLD"
                )
    
    # Support/Resistance Analysis
    if 'support_resistance' in reco_results and reco_results['support_resistance']:
        sr = reco_results['support_resistance']
        
        # Check if we have support levels
        if 'support' in sr and sr['support']:
            closest_support = sr['support'][0]  # First element is closest
            breakdown_data["Kategori"].append("Support/Resistance")
            breakdown_data["Indikator"].append("Closest Support")
            breakdown_data["Status"].append(f"Rp{closest_support:,.0f}")
            distance = abs(current_price - closest_support) / current_price
            breakdown_data["Sinyal"].append(
                "🟢 BUY" if distance < 0.02 else "🟡 HOLD"
            )
        
        # Check if we have resistance levels
        if 'resistance' in sr and sr['resistance']:
            closest_resistance = sr['resistance'][0]  # First element is closest
            breakdown_data["Kategori"].append("Support/Resistance")
            breakdown_data["Indikator"].append("Closest Resistance")
            breakdown_data["Status"].append(f"Rp{closest_resistance:,.0f}")
            distance = abs(current_price - closest_resistance) / current_price
            breakdown_data["Sinyal"].append(
                "🔴 SELL" if distance < 0.02 else "🟡 HOLD"
            )
    
    # Fibonacci Analysis
    if 'fibonacci_levels' in reco_results and reco_results['fibonacci_levels']:
        fib = reco_results['fibonacci_levels']
        if fib:  # Check if fibonacci_levels dict is not empty
            breakdown_data["Kategori"].append("Fibonacci")
            breakdown_data["Indikator"].append("Key Levels")
            
            # Check proximity to key Fibonacci levels
            current = current_price
            key_levels_near = []
            
            if '38.2%' in fib:
                distance = abs(current - fib['38.2%']) / current * 100
                if distance < 1:
                    key_levels_near.append("38.2%")
            
            if '61.8%' in fib:
                distance = abs(current - fib['61.8%']) / current * 100
                if distance < 1:
                    key_levels_near.append("61.8%")
            
            breakdown_data["Status"].append(f"Near: {', '.join(key_levels_near) if key_levels_near else 'None'}")
            breakdown_data["Sinyal"].append("🟢 BUY" if key_levels_near else "🟡 HOLD")
    
    # Trend Analysis
    if 'trend_analysis' in reco_results and reco_results['trend_analysis']:
        trend = reco_results['trend_analysis']
        breakdown_data["Kategori"].append("Trend")
        breakdown_data["Indikator"].append("Market Trend")
        breakdown_data["Status"].append(f"{trend['trend']} ({trend['strength']:.1%})")
        if trend['trend'] == "UPTREND":
            breakdown_data["Sinyal"].append("🟢 BUY")
        elif trend['trend'] == "DOWNTREND":
            breakdown_data["Sinyal"].append("🔴 SELL")
        else:
            breakdown_data["Sinyal"].append("🟡 HOLD")
    
    # Moving Average Analysis
    if 'ma_small_signals' in reco_results and reco_results['ma_small_signals']:
        ma_small = reco_results['ma_small_signals']
        above_small = sum(ma_small)
        breakdown_data["Kategori"].append("Moving Average")
        breakdown_data["Indikator"].append("MA Kecil (3,5,10,20)")
        breakdown_data["Status"].append(f"{above_small}/4 di atas")
        if above_small == 4:
            breakdown_data["Sinyal"].append("🟢 BUY")
        elif above_small == 0:
            breakdown_data["Sinyal"].append("🔴 SELL")
        else:
            breakdown_data["Sinyal"].append("🟡 HOLD")
    
    if 'ma_large_signals' in reco_results and reco_results['ma_large_signals']:
        ma_large = reco_results['ma_large_signals']
        above_large = sum(ma_large)
        breakdown_data["Kategori"].append("Moving Average")
        breakdown_data["Indikator"].append("MA Besar (60,100,200)")
        breakdown_data["Status"].append(f"{above_large}/3 di atas")
        if above_large == 3:
            breakdown_data["Sinyal"].append("🟢 BUY")
        elif above_large == 0:
            breakdown_data["Sinyal"].append("🔴 SELL")
        else:
            breakdown_data["Sinyal"].append("🟡 HOLD")
    
    # Volume Analysis
    if latest_data is not None and 'Volume_Ratio' in latest_data:
        volume_ratio = latest_data.get('Volume_Ratio', 1.0)
        volume_trend = latest_data.get('Volume_Trend', False)
        breakdown_data["Kategori"].append("Volume")
        breakdown_data["Indikator"].append("Volume Trend")
        breakdown_data["Status"].append(f"Ratio: {volume_ratio:.2f}")
        if pd.notna(volume_ratio) and volume_ratio > 1.2 and volume_trend:
            breakdown_data["Sinyal"].append("🟢 BUY")
        elif pd.notna(volume_ratio) and volume_ratio < 0.8:
            breakdown_data["Sinyal"].append("🔴 SELL")
        else:
            breakdown_data["Sinyal"].append("🟡 HOLD")
    
    # Traditional indicators
    breakdown_data["Kategori"].extend(["Teknis", "Teknis", "Sentimen"])
    breakdown_data["Indikator"].extend(["Prediksi Harga", "RSI", "Berita"])
    breakdown_data["Status"].extend([
        f"{reco_results['change_pct']:+.1f}%",
        f"{rsi:.1f}",
        sentiment_label
    ])
    breakdown_data["Sinyal"].extend([
        "🟢 BUY" if reco_results['change_pct'] > 2 else "🔴 SELL" if reco_results['change_pct'] < -2 else "🟡 HOLD",
        "🟢 BUY" if rsi < 30 else "🔴 SELL" if rsi > 70 else "🟡 HOLD",
        "🟢 BUY" if sentiment_label == "Positif" else "🔴 SELL" if sentiment_label == "Negatif" else "🟡 HOLD"
    ])
    
    # Display breakdown table
    df_breakdown = pd.DataFrame(breakdown_data)
    st.dataframe(df_breakdown, use_container_width=True, hide_index=True)
    
    # Summary scores
    col1, col2, col3 = st.columns(3)
    col1.metric("Sinyal BUY", reco_results['buy_score'], delta="Indikator positif")
    col2.metric("Sinyal SELL", reco_results['sell_score'], delta="Indikator negatif")
    col3.metric("Sinyal HOLD", reco_results['hold_score'], delta="Indikator netral")
    
    # Display detailed analysis sections
    if 'candlestick_analysis' in reco_results and reco_results['candlestick_analysis']:
        display_candlestick_analysis(reco_results['candlestick_analysis'])
    
    if 'support_resistance' in reco_results and reco_results['support_resistance']:
        display_support_resistance_analysis(reco_results['support_resistance'], current_price)
    
    if 'fibonacci_levels' in reco_results and reco_results['fibonacci_levels']:
        display_fibonacci_analysis(reco_results['fibonacci_levels'], current_price)

def display_candlestick_analysis(candlestick_analysis: Dict):
    """Display detailed candlestick pattern analysis."""
    st.subheader("🕯️ Analisis Pola Candlestick")
    
    if candlestick_analysis['patterns']:
        st.write("**Pola Candlestick Terdeteksi:**")
        
        for i, pattern in enumerate(candlestick_analysis['patterns'][:5], 1):
            with st.expander(f"{i}. {pattern['pattern']} - Confidence: {pattern['confidence']:.1%}"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Sinyal", pattern['signal'])
                    st.metric("Confidence", f"{pattern['confidence']:.1%}")
                
                with col2:
                    st.write("**Interpretasi:**")
                    if pattern['pattern'] == "DOJI":
                        st.write("• Indikator ketidakpastian pasar")
                        st.write("• Potensi pembalikan trend")
                    elif pattern['pattern'] == "HAMMER":
                        st.write("• Sinyal bullish setelah downtrend")
                        st.write("• Konfirmasi dengan volume tinggi")
                    elif pattern['pattern'] == "SHOOTING_STAR":
                        st.write("• Sinyal bearish setelah uptrend")
                        st.write("• Potensi koreksi harga")
                    elif "ENGULFING" in pattern['pattern']:
                        st.write("• Sinyal pembalikan trend kuat")
                        st.write("• Perhatikan volume konfirmasi")
                    elif pattern['pattern'] == "MARUBOZU":
                        st.write("• Momentum kuat searah trend")
                        st.write("• Kontinuasi pergerakan harga")
    else:
        st.info("Tidak ada pola candlestick signifikan terdeteksi.")

def display_support_resistance_analysis(sr_analysis: Dict, current_price: float):
    """Display support and resistance analysis."""
    st.subheader("📊 Analisis Support & Resistance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Level Support:**")
        if 'support' in sr_analysis and sr_analysis['support']:
            for i, level in enumerate(sr_analysis['support'][:3], 1):
                distance = (current_price - level) / current_price * 100
                st.write(f"{i}. Rp{level:,.0f} ({distance:+.1f}%)")
        else:
            st.write("Tidak ada level support terdeteksi")
    
    with col2:
        st.write("**Level Resistance:**")
        if 'resistance' in sr_analysis and sr_analysis['resistance']:
            for i, level in enumerate(sr_analysis['resistance'][:3], 1):
                distance = (level - current_price) / current_price * 100
                st.write(f"{i}. Rp{level:,.0f} (+{distance:.1f}%)")
        else:
            st.write("Tidak ada level resistance terdeteksi")
    
    # Trading implications
    st.write("**Implikasi Trading:**")
    if 'support' in sr_analysis and sr_analysis['support']:
        closest_support = sr_analysis['support'][0]
        support_distance = abs(current_price - closest_support) / current_price
        if support_distance < 0.02:
            st.success("🟢 Harga mendekati support - potensi bounce")
    
    if 'resistance' in sr_analysis and sr_analysis['resistance']:
        closest_resistance = sr_analysis['resistance'][0]
        resistance_distance = abs(closest_resistance - current_price) / current_price
        if resistance_distance < 0.02:
            st.warning("🔴 Harga mendekati resistance - potensi koreksi")

def display_fibonacci_analysis(fib_analysis: Dict, current_price: float):
    """Display Fibonacci retracement analysis."""
    st.subheader("📐 Analisis Fibonacci Retracement")
    
    if fib_analysis:  # Check if fibonacci dict is not empty
        st.write("**Level Fibonacci:**")
        
        # Display key Fibonacci levels
        key_levels = ['23.6%', '38.2%', '50.0%', '61.8%', '78.6%']
        for level_key in key_levels:
            if level_key in fib_analysis:
                level_price = fib_analysis[level_key]
                distance = abs(current_price - level_price) / current_price * 100
                
                if distance < 2:  # Within 2% of Fibonacci level
                    st.success(f"🎯 {level_key}: Rp{level_price:,.0f} (Distance: {distance:.1f}%)")
                else:
                    st.write(f"• {level_key}: Rp{level_price:,.0f}")
        
        st.info("""
        **Interpretasi Fibonacci:**
        • 38.2% & 61.8%: Level retracement paling signifikan
        • 50%: Level psikologis penting
        • Harga mendekati level Fibonacci sering mengalami support/resistance
        """)
    else:
        st.info("Data tidak cukup untuk menghitung level Fibonacci")

if __name__ == "__main__":
    main()
