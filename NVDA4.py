import os
import pandas as pd
import numpy as np
from datetime import datetime

# Silnik okienkowy i dynamiczne daty
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Alpaca
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

# Scikit-Learn
from sklearn.ensemble import GradientBoostingRegressor

# 1. Konfiguracja
API_KEY = "TUTAJ_WPISZ_SWOJ_KLUCZ"
API_SECRET = "TUTAJ_WPISZ_SWOJ_SECRET"
Symbol = "INTC"

# ZMIANA DNI
Future_Days = 90 

# ZMIANY DAT, mozna dodac datetime.now().strftime('%Y-%m-%d')
Start_Date = "2022-01-01"
End_Date = "2026-04-24" 

# 2. Pobranie najświeższych danych
client = StockHistoricalDataClient(API_KEY, API_SECRET)
request_params = StockBarsRequest(
    symbol_or_symbols=Symbol, timeframe=TimeFrame.Day,
    start=Start_Date, end=End_Date, feed=DataFeed.IEX,
    adjustment=Adjustment.ALL  # <-- TO ZMUSI ALPAKĘ DO NAPRAWY SPLITÓW
)

print(f"Pobieranie najświeższych danych giełdowych do dnia {End_Date}...")
bars = client.get_stock_bars(request_params)
df = bars.df.reset_index()
df = df[df["symbol"] == Symbol]

df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
df.set_index("timestamp", inplace=True)

# 3. Przygotowanie cech
print("Generowanie wskaźników...")
df["return"] = df["close"].pct_change()
df["lag_1_return"] = df["return"].shift(1)
df["lag_2_return"] = df["return"].shift(2)
df["volatility_5d"] = df["return"].rolling(5).std()
df["ma_5_vs_close"] = df["close"].rolling(5).mean() / df["close"]
df["ma_20_vs_close"] = df["close"].rolling(20).mean() / df["close"]

# Target to przesunięty zwrot (ostatni dzień w df dostanie NaN, bo nie znamy jutra)
df["target_return"] = df["return"].shift(-1) 

# BARDZO WAŻNE: Do treningu używamy kopii danych bez pustych wartości (czyli wyrzucamy tylko dzień dzisiejszy)
train_df = df.dropna().copy()

features = ["return", "lag_1_return", "lag_2_return", "volatility_5d", "ma_5_vs_close", "ma_20_vs_close"]
X_train = train_df[features]
y_train = train_df["target_return"]

# 4. Trening na CAŁEJ dostępnej historii
print("Trenowanie modelu potężnym algorytmem (Gradient Boosting)...")
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 5. SYMULACJA W PRAWDZIWĄ PRZYSZŁOŚĆ
print(f"Generowanie wizji na {Future_Days} dni w przód...")

# Ładujemy bufory pamięci z PEŁNYCH DANYCH (df), by uchwycić również dzisiejszy dzień!
hist_prices = list(df["close"].values[-20:])
hist_returns = list(df["return"].values[-5:])

simulated_prices = []
current_price = hist_prices[-1]

# Pętla generująca przyszłość
for _ in range(Future_Days):
    # Wyliczamy wskaźniki na dany moment symulacji
    curr_ret = hist_returns[-1]
    lag_1 = hist_returns[-2]
    lag_2 = hist_returns[-3]
    vol_5d = np.std(hist_returns[-5:], ddof=1)
    ma_5 = np.mean(hist_prices[-5:]) / current_price
    ma_20 = np.mean(hist_prices[-20:]) / current_price
    
    X_pred = np.array([[curr_ret, lag_1, lag_2, vol_5d, ma_5, ma_20]])
    pred_ret = model.predict(X_pred)[0]
    
    next_price = current_price * (1 + pred_ret)
    simulated_prices.append(next_price)
    
    # Aktualizujemy pamięć
    hist_prices.append(next_price)
    hist_prices.pop(0)
    
    hist_returns.append(pred_ret)
    hist_returns.pop(0)
    
    current_price = next_price

# 6. Tworzenie osi czasu dla przyszłości
last_real_date = df.index[-1]
# Tworzymy przyszłe daty (tylko dni robocze, pomijając weekendy)
future_dates = pd.bdate_range(start=last_real_date + pd.Timedelta(days=1), periods=Future_Days)

# 7. Rysowanie wykresu
plt.figure(figsize=(14, 7))

# ZMIANA DAT NA WYKRESIE
plot_start_date = df.index[-1] - pd.Timedelta(days=1820)
past_data = df[df.index >= plot_start_date]

plt.plot(past_data.index, past_data["close"], label="Prawdziwe dane z giełdy", color="black", linewidth=2)
plt.plot(future_dates, simulated_prices, label="PRZYSZŁOŚĆ: Wizja AI", color="orange", linestyle="--", linewidth=2.5)

# Pionowa linia oddzielająca rzeczywistość od predykcji
plt.axvline(last_real_date, color='red', linestyle=':', linewidth=2, label="DZISIAJ (Start predykcji)")

plt.title(f"Prawdziwa Prognoza: Akcje {Symbol} na najbliższe {Future_Days} dni")
plt.ylabel("Cena ($)")

# Naprawa i formatowanie dat
locator = mdates.AutoDateLocator()
formatter = mdates.ConciseDateFormatter(locator)
plt.gca().xaxis.set_major_locator(locator)
plt.gca().xaxis.set_major_formatter(formatter)

plt.legend()
plt.grid(True)
plt.show()

# Wypisanie wyniku w konsoli
print(f"\n---> Aktualna cena ({last_real_date.strftime('%Y-%m-%d')}): ${df['close'].iloc[-1]:.2f}")
print(f"---> Przewidywana cena za {Future_Days} dni ({future_dates[-1].strftime('%Y-%m-%d')}): ${simulated_prices[-1]:.2f}")