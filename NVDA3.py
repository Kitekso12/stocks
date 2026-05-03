import os
import pandas as pd
import numpy as np

# Silnik okienkowy i dynamiczne daty
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Alpaca
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# Scikit-Learn
from sklearn.ensemble import GradientBoostingRegressor

# 1. Konfiguracja
API_KEY = "TUTAJ_WPISZ_SWOJ_KLUCZ"
API_SECRET = "TUTAJ_WPISZ_SWOJ_SECRET"
Symbol = "NVDA"

# DATY DO SYMULACJI
Start_Date = "2022-01-01"
End_Date = "2026-05-30"     # Do kiedy pobieramy dane z giełdy (żeby mieć co porównać na końcu)
Cutoff_Date = "2026-01-24"  # ŚCIANA: Model nigdy nie zobaczy danych po tej dacie podczas nauki!

# 2. Pobranie danych
client = StockHistoricalDataClient(API_KEY, API_SECRET)
request_params = StockBarsRequest(
    symbol_or_symbols=Symbol, timeframe=TimeFrame.Day,
    start=Start_Date, end=End_Date, feed=DataFeed.IEX
)

print("Pobieranie i formatowanie danych...")
bars = client.get_stock_bars(request_params)
df = bars.df.reset_index()
df = df[df["symbol"] == Symbol]

df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
df.set_index("timestamp", inplace=True)

# 3. Przygotowanie cech (Wyrzucamy obrót, bo nie znamy go w przyszłości)
print("Generowanie wskaźników...")
df["return"] = df["close"].pct_change()
df["lag_1_return"] = df["return"].shift(1)
df["lag_2_return"] = df["return"].shift(2)
df["volatility_5d"] = df["return"].rolling(5).std()
df["ma_5_vs_close"] = df["close"].rolling(5).mean() / df["close"]
df["ma_20_vs_close"] = df["close"].rolling(20).mean() / df["close"]

df["target_return"] = df["return"].shift(-1) 
df = df.dropna()

features = ["return", "lag_1_return", "lag_2_return", "volatility_5d", "ma_5_vs_close", "ma_20_vs_close"]

# 4. BRUTALNY PODZIAŁ W CZASIE (Zamiast mieszania danych)
# Uczymy model TYLKO na przeszłości (do 1 stycznia 2025)
train_df = df[df.index <= Cutoff_Date].copy()
# To nasza "Ukryta rzeczywistość", którą model spróbuje przewidzieć w ciemno
test_df = df[df.index > Cutoff_Date].copy() 

X_train = train_df[features]
y_train = train_df["target_return"]

# 5. Trening
print(f"Trenowanie modelu (dane tylko do {Cutoff_Date})...")
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 6. SYMULACJA PRZYSZŁOŚCI KROK PO KROKU (Autoregresja)
print("Rozpoczynanie ślepej symulacji w przyszłość...")

# Ładujemy bufory pamięci (ostatnie 20 dni z grudnia 2024 roku)
hist_prices = list(train_df["close"].values[-20:])
hist_returns = list(train_df["return"].values[-5:])

simulated_prices = []
current_price = hist_prices[-1]

# Pętla: Przewidujemy jeden dzień, wstawiamy go do historii i przewidujemy kolejny
for i in range(len(test_df)):
    # Wyliczamy sztuczne wskaźniki na podstawie naszej własnej wirtualnej historii
    curr_ret = hist_returns[-1]
    lag_1 = hist_returns[-2]
    lag_2 = hist_returns[-3]
    vol_5d = np.std(hist_returns[-5:], ddof=1)
    ma_5 = np.mean(hist_prices[-5:]) / current_price
    ma_20 = np.mean(hist_prices[-20:]) / current_price
    
    # Tworzymy wejście dla modelu
    X_pred = np.array([[curr_ret, lag_1, lag_2, vol_5d, ma_5, ma_20]])
    
    # Model zgaduje zwrot na następny dzień
    pred_ret = model.predict(X_pred)[0]
    
    # Przeliczamy to na dolary i zapisujemy wynik
    next_price = current_price * (1 + pred_ret)
    simulated_prices.append(next_price)
    
    # AKTUALIZUJEMY PAMIĘĆ NASZYM WYMYŚLONYM WYNIKIEM (Tworzymy alternatywną rzeczywistość)
    hist_prices.append(next_price)
    hist_prices.pop(0) # Trzymamy tylko 20 ostatnich do średniej
    
    hist_returns.append(pred_ret)
    hist_returns.pop(0) # Trzymamy tylko 5 ostatnich do zmienności
    
    current_price = next_price

# 7. Rysowanie profesjonalnego wykresu z inteligentnymi datami
plt.figure(figsize=(14, 7))

# Rysujemy tylko ostatni kawałek treningu (np. od września 2024), żeby było widać moment odcięcia
plot_start_date = "2024-09-01"
past_data = train_df[train_df.index >= plot_start_date]

plt.plot(past_data.index, past_data["close"], label="Prawdziwe dane (Treningowe)", color="black", linewidth=1.5)
plt.plot(test_df.index, test_df["close"], label="UKRYTA RZECZYWISTOŚĆ (Czego model nie widział)", color="blue", alpha=0.6)
plt.plot(test_df.index, simulated_prices, label="WIZJA AI (Ślepa symulacja)", color="orange", linestyle="--", linewidth=2)

plt.axvline(pd.to_datetime(Cutoff_Date), color='red', linestyle=':', linewidth=2, label=f"MOMENT ODCIĘCIA ({Cutoff_Date})")

plt.title(f"Test Długoterminowy: Symulacja przyszłości akcji {Symbol}")
plt.ylabel("Cena ($)")

# MAGICZNA NAPRAWA DAT: AutoDateLocator sam decyduje ile dat pokazać na dole w zależności od zooma
locator = mdates.AutoDateLocator()
formatter = mdates.ConciseDateFormatter(locator)
plt.gca().xaxis.set_major_locator(locator)
plt.gca().xaxis.set_major_formatter(formatter)

plt.legend()
plt.grid(True)
plt.show()