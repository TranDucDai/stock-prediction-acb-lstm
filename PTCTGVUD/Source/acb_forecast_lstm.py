import torch
print(torch.__version__)
print(torch.cuda.is_available())

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# 1. Đọc dữ liệu
df = pd.read_excel('giacophieu.xlsx')
df = df[['Ngày', 'Đóng cửa']]
df.columns = ['Date', 'Close']
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df.set_index('Date', inplace=True)

# 2. Tính chỉ báo kỹ thuật (MA, RSI, MACD)
df['MA_10'] = df['Close'].rolling(window=10).mean()
df['RSI'] = 100 - (100 / (1 + df['Close'].pct_change().rolling(14).apply(lambda x: (x[x > 0].mean() / abs(x[x < 0].mean())) if abs(x[x < 0].mean()) > 0 else 0)))
df['EMA_12'] = df['Close'].ewm(span=12).mean()
df['EMA_26'] = df['Close'].ewm(span=26).mean()
df['MACD'] = df['EMA_12'] - df['EMA_26']
df = df[['Close', 'MA_10', 'RSI', 'MACD']].dropna()

# 3. Chuẩn hóa
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(df)

# 4. Tạo chuỗi dữ liệu
def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:i+seq_length])
        ys.append(data[i+seq_length][0])  # giá 'Close' là giá trị cần dự đoán
    return np.array(xs), np.array(ys)

SEQ_LENGTH = 30
X, y = create_sequences(data_scaled, SEQ_LENGTH)

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 5. Định nghĩa mô hình LSTM (có Dropout), bạn có thể thay LSTM bằng GRU nếu muốn
class StockPredictor(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=3, use_gru=False):
        super().__init__()
        self.use_gru = use_gru
        rnn_cls = nn.GRU if use_gru else nn.LSTM
        self.rnn = rnn_cls(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

model = StockPredictor(input_size=X_train.shape[2], use_gru=False)  # Đổi `True` nếu muốn dùng GRU
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 6. Huấn luyện
EPOCHS = 300
for epoch in range(1, EPOCHS + 1):
    model.train()
    output = model(X_train)
    loss = criterion(output, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            test_pred = model(X_test)
            test_loss = criterion(test_pred, y_test)
            test_rmse = mean_squared_error(y_test.numpy(), test_pred.numpy(), squared=False)
            test_mae = mean_absolute_error(y_test.numpy(), test_pred.numpy())
        print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {loss.item():.6f} | Test Loss: {test_loss.item():.6f} | RMSE: {test_rmse:.4f} | MAE: {test_mae:.4f}")

# 7. Dự đoán
model.eval()
with torch.no_grad():
    preds = model(X_test).numpy()
    true = y_test.numpy()

# 8. Đưa về giá gốc
preds_full = np.concatenate([np.zeros((SEQ_LENGTH, 1)), preds], axis=0)
true_full = np.concatenate([np.zeros((SEQ_LENGTH, 1)), true], axis=0)
preds_rescaled = scaler.inverse_transform(np.hstack([preds_full, np.zeros((len(preds_full), 3))]))[:, 0]
true_rescaled = scaler.inverse_transform(np.hstack([true_full, np.zeros((len(true_full), 3))]))[:, 0]
#Vẽ Close + MA10
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Close'], label='Close Price')
plt.plot(df.index, df['MA_10'], label='MA 10-day')
plt.title('Giá cổ phiếu và MA 10 ngày')
plt.xlabel('Ngày')
plt.ylabel('Giá')
plt.legend()
plt.tight_layout()
plt.show()

#Vẽ RSI
plt.figure(figsize=(12, 4))
plt.plot(df.index, df['RSI'], label='RSI')
plt.axhline(70, color='red', linestyle='--')  # Overbought
plt.axhline(30, color='green', linestyle='--') # Oversold
plt.title('Chỉ số RSI')
plt.xlabel('Ngày')
plt.ylabel('RSI')
plt.legend()
plt.tight_layout()
plt.show()

#Vẽ MACD
plt.figure(figsize=(12, 4))
plt.plot(df.index, df['MACD'], label='MACD')
plt.axhline(0, color='black', linestyle='--')
plt.title('Chỉ số MACD')
plt.xlabel('Ngày')
plt.ylabel('MACD')
plt.legend()
plt.tight_layout()
plt.show()

# 9. Vẽ biểu đồ
plt.figure(figsize=(12, 6))
plt.plot(true_rescaled, label='True Price')
plt.plot(preds_rescaled, label='Predicted Price')
plt.title('Dự đoán giá cổ phiếu nâng cao với LSTM (Dropout + Indicators)')
plt.xlabel('Thời gian')
plt.ylabel('Giá đóng cửa')
plt.legend()
plt.tight_layout()
plt.show()

#Chuẩn hóa dữ liệu
plt.figure(figsize=(12,6))
plt.plot(data_scaled[:, 0], label='Close (scaled)')
plt.plot(data_scaled[:, 1], label='MA10 (scaled)')
plt.plot(data_scaled[:, 2], label='RSI (scaled)')
plt.plot(data_scaled[:, 3], label='MACD (scaled)')
plt.title('Các đặc trưng sau khi chuẩn hóa')
plt.legend()
plt.show()



train_losses = []
test_losses = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    output = model(X_train)
    loss = criterion(output, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 1 == 0:
        model.eval()
        with torch.no_grad():
            test_pred = model(X_test)
            test_loss = criterion(test_pred, y_test)
        train_losses.append(loss.item())
        test_losses.append(test_loss.item())

# Vẽ loss
plt.figure(figsize=(12,6))
plt.plot(train_losses, label='Train Loss')
plt.plot(test_losses, label='Test Loss')
plt.title('Biến động Loss qua từng Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

#DỰ đoán 100 ngày cuốicuối
plt.figure(figsize=(12, 6))
plt.plot(true_rescaled[-100:], label='True Price')
plt.plot(preds_rescaled[-100:], label='Predicted Price')
plt.title('Dự đoán giá cổ phiếu (Zoom 100 ngày cuối)')
plt.xlabel('Thời gian')
plt.ylabel('Giá đóng cửa')
plt.legend()
plt.tight_layout()
plt.show()
