import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

# --- 1. データの読み込み係 (Dataset) ---
class LidarDataset(Dataset):
    def __init__(self, csv_file):
        # pandasを使わず、numpyのgenfromtxtでCSVを読み込む
        # skip_header=1 でヘッダー行を飛ばす
        data = np.genfromtxt(csv_file, delimiter=',', skip_header=1, dtype=np.float32)
        
        # 1列目:step, 2列目:steer, 3列目:speed, 4列目以降:LiDAR
        self.X = data[:, 3:]  # LiDARデータ
        self.y = data[:, 1:3] # 操作量 (steer, speed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# --- 2. AIの設計図 (Model) ---
class DrivingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1080, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        return self.net(x)

def train():
    batch_size = 32
    epochs = 20
    learning_rate = 0.001
    
    # データ準備
    csv_path = '/workspace/data/driving_log.csv'
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} が見つかりません。Step 1を実行してください。")
        return
        
    dataset = LidarDataset(csv_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = DrivingModel()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"学習を開始します... データ数: {len(dataset)}")
    
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(dataloader):.4f}")

    torch.save(model.state_dict(), 'driving_model.pth')
    print("学習完了！モデルを 'driving_model.pth' として保存しました。")

if __name__ == '__main__':
    train()
