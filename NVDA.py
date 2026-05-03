import os
import pandas as pd
import numpy as np

# Poprawka dla okienek z wykresem (musi być przed importem pyplot!)
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt

# Narzędzia Alpaca do połączenia z giełdą
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# Narzędzia sztucznej inteligencji (Machine Learning)
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# 1. Konfiguracja
API_KEY = "TUTAJ_WPISZ_SWOJ_KLUCZ"
API_SECRET = "TUTAJ_WPISZ_SWOJ_SECRET"

Symbol = "NVDA"
Start_Date = "2023-01-01"
End_Date = "2026-04-24" # Zaktualizowana data na jak najświeższą

# 2. Połączenie z giełdą
client = StockHistoricalDataClient(API_KEY, API_SECRET)

request_params = StockBarsRequest(
    symbol_or_symbols=Symbol,
    timeframe=TimeFrame.Day,
    start=Start_Date,
    end=End_Date,
    feed=DataFeed.IEX  # Używamy darmowego strumienia danych, aby uniknąć błędu subskrypcji
)

# 3. Pobranie danych i stworzenie tabeli
print("Pobieranie danych z giełdy...")
bars = client.get_stock_bars(request_params)
df = bars.df.reset_index()
df = df[df["symbol"] == Symbol]

# 4. Inżynieria Cech (Feature Engineering)
print("Przygotowywanie danych dla sztucznej inteligencji...")
df["return"] = df["close"].pct_change()
df["volatility"] = df["return"].rolling(5).std()
df["ma_5"] = df["close"].rolling(5).mean()
df["ma_10"] = df["close"].rolling(10).mean()
df["ma_20"] = df["close"].rolling(20).mean()

# 5. Ustawienie celu (Przewidujemy JUTRO)
df["target"] = df["close"].shift(-1)
df = df.dropna()

# 6. Podział na Pytania (X) i Odpowiedzi (y)
features = ["close", "volume", "volatility", "ma_5", "ma_10", "ma_20"]
X = df[features]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 7. Trening algorytmu
print("Trenowanie modelu Lasu Losowego (Random Forest)...")
model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# 8. Egzamin (Sprawdzenie predykcji)
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
print(f"Średni błąd przewidywania (Mean Absolute Error): ${mae:.2f}")

# 9. Przewidywanie na następny dzień
latest_data = X.iloc[-1:].values
prediction = model.predict(latest_data)[0]
print(f"\n---> Przewidywana cena na następny dzień giełdowy: ${prediction:.2f} <---")

# 10. Rysowanie wykresu
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label="Rzeczywiste Ceny", color="blue")
plt.plot(preds, label="Przewidywania AI", color="orange", linestyle="--")
plt.title(f"Przewidywanie cen akcji {Symbol}")
plt.xlabel("Dni testowe")
plt.ylabel("Cena ($)")
plt.legend()
plt.grid(True)
plt.show()