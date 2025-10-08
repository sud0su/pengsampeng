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
        latest_data: pd.Series = None
    ) -> Dict[str, Any]:
        """Generate investment recommendation based on multiple indicators including MA and volume rules."""
        
        change_pct = ((prediction - current_price) / current_price) * 100
        scores = []
        reasons = []
        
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
            "detailed_reasons": reasons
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
    def create_interactive_chart(data: pd.DataFrame, prediction: float, ticker: str):
        """Create comprehensive interactive candlestick chart."""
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
            
            # Create subplots
            fig = make_subplots(
                rows=4, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                subplot_titles=(
                    f'Harga {ticker} (Candlestick + Bollinger Bands)', 
                    'Volume', 
                    'RSI', 
                    'MACD'
                ),
                row_heights=[0.6, 0.1, 0.15, 0.15]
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
            
            # Bollinger Bands
            ChartGenerator._add_bollinger_bands(fig, data_for_indicators)
            
            # Moving Averages
            ChartGenerator._add_moving_averages(fig, data_for_indicators)
            
            # Prediction point
            future_date = data.index[-1] + timedelta(days=1)
            fig.add_trace(
                go.Scatter(
                    x=[future_date], y=[prediction],
                    mode='markers+text',
                    marker=dict(size=15, color='purple', symbol='diamond'),
                    text=[f'Prediksi: Rp{prediction:,.0f}'],
                    textposition='top center',
                    name='Prediksi',
                    hovertext=f'<b>{future_date.date()}</b><br>Prediksi: Rp{prediction:,.2f}',
                    hoverinfo='text'
                ),
                row=1, col=1
            )
            
            # Volume
            colors = ['green' if close > open_val else 'red' 
                     for open_val, close in zip(data_clean['Open'], data_clean['Close'])]
            fig.add_trace(
                go.Bar(
                    x=data_clean.index,
                    y=data_clean['Volume'],
                    name='Volume',
                    marker_color=colors,
                    opacity=0.7,
                    hovertext=[f'<b>{date}</b><br>Volume: {volume:,.0f}' 
                              for date, volume in zip(data_clean.index, data_clean['Volume'])],
                    hoverinfo='text'
                ),
                row=2, col=1
            )
            
            # RSI
            ChartGenerator._add_rsi(fig, data_for_indicators)
            
            # MACD
            ChartGenerator._add_macd(fig, data_for_indicators)
            
            # Update layout
            fig.update_layout(
                title=f"📊 Chart Interaktif Saham {ticker}",
                title_font_size=18,
                height=1400,
                showlegend=True,
                hovermode='x unified'
            )
            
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
                    apds.append(mpf.make_addplot(rsi_data, panel=1, color='purple', ylabel='RSI'))
                    panel_count += 1
            
            # Add MACD subplot if available
            if all(col in data.columns for col in ['MACD', 'MACD_Signal']):
                macd_data = data['MACD'].dropna()
                macd_signal = data['MACD_Signal'].dropna()
                if len(macd_data) > 0 and len(macd_signal) > 0:
                    macd_panel = panel_count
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
            # mplfinance always creates: main panel + volume panel + indicator panels
            total_panels = 1 + 1 + (panel_count - 1)  # main + volume + indicators
            
            # Calculate panel ratios based on total panel count
            if total_panels == 2:  # Main + Volume only
                panel_ratios = (3, 1)
            elif total_panels == 3:  # Main + Volume + 1 indicator
                panel_ratios = (3, 1, 1)
            elif total_panels == 4:  # Main + Volume + 2 indicators
                panel_ratios = (3, 1, 1, 1)
            else:  # Fallback for any other case
                panel_ratios = (3, 1)
            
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
            
            # Add prediction point
            if axes and len(axes) > 0:
                main_ax = axes[0]
                future_date = data.index[-1] + timedelta(days=1)
                main_ax.scatter([len(data_clean)], [prediction], 
                              color='purple', s=100, marker='D', 
                              label=f'Prediksi: Rp{prediction:,.0f}', zorder=5)
                main_ax.legend()
            
            # Convert to bytes for Streamlit
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            buf.seek(0)
            
            return buf
            
        except Exception as e:
            logger.error(f"mplfinance chart generation error: {str(e)}")
            return None
    
    @staticmethod
    def _add_bollinger_bands(fig, data):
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
                        name='BB Upper'
                    ), row=1, col=1
                )
                fig.add_trace(
                    go.Scatter(
                        x=bb_lower.index, y=bb_lower,
                        line=dict(color='gray', width=1, dash='dash'),
                        name='BB Lower'
                    ), row=1, col=1
                )
                fig.add_trace(
                    go.Scatter(
                        x=bb_middle.index, y=bb_middle,
                        line=dict(color='blue', width=1),
                        name='BB Middle'
                    ), row=1, col=1
                )
    
    @staticmethod
    def _add_moving_averages(fig, data):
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
                            mode='lines'
                        ), row=1, col=1
                    )
    
    @staticmethod
    def _add_rsi(fig, data):
        """Add RSI indicator."""
        if 'RSI' in data.columns:
            rsi_series = data['RSI'].dropna()
            if len(rsi_series) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=rsi_series.index, y=rsi_series,
                        line=dict(color='purple', width=2),
                        name='RSI'
                    ), row=3, col=1
                )
        
        # Add RSI levels
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
        fig.add_hline(y=50, line_dash="dot", line_color="gray", row=3, col=1)
    
    @staticmethod
    def _add_macd(fig, data):
        """Add MACD indicator."""
        macd_cols = ['MACD', 'MACD_Signal', 'MACD_Hist']
        if all(col in data.columns for col in macd_cols):
            macd_series = data['MACD'].dropna()
            macd_signal = data['MACD_Signal'].dropna()
            macd_hist = data['MACD_Hist'].dropna()
            
            if len(macd_series) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=macd_series.index, y=macd_series,
                        line=dict(color='blue', width=2),
                        name='MACD'
                    ), row=4, col=1
                )
                
                fig.add_trace(
                    go.Scatter(
                        x=macd_signal.index, y=macd_signal,
                        line=dict(color='orange', width=1),
                        name='Signal'
                    ), row=4, col=1
                )
                
                hist_colors = ['green' if val > 0 else 'red' for val in macd_hist]
                fig.add_trace(
                    go.Bar(
                        x=macd_hist.index, y=macd_hist,
                        marker_color=hist_colors,
                        opacity=0.6,
                        name='Histogram'
                    ), row=4, col=1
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
            
            # Make prediction
            input_data = prepare_model_input(latest_data)
            prediction = safe_float(pipeline.predict(input_data)[0])
            
            # Backtesting
            backtest_results = ModelValidator.backtest_model(stock_data, pipeline)
            st.info(backtest_results["accuracy_note"])
            
            # Display chart
            st.subheader(f"📊 Chart {ticker}")
            if chart_type == "Candlestick (Interaktif)":
                fig = ChartGenerator.create_interactive_chart(stock_data, prediction, ticker)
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
                    # Fallback to interactive chart
                    interactive_fig = ChartGenerator.create_interactive_chart(stock_data, prediction, ticker)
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
                latest_data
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
    latest_data: pd.Series = None
):
    """Display investment recommendation with enhanced trading rules."""
    st.subheader("💡 Rekomendasi Investasi")
    
    reco_results = RecommendationEngine.generate_recommendation(
        prediction, current_price, rsi, sentiment_label, rmse, latest_data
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

if __name__ == "__main__":
    main()
