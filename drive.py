import torch
import torch.nn as nn
import gym
import f110_gym
import numpy as np
import time
import os

# --- 1. Step 2と同じモデルの設計図を用意 ---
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

# --- 2. モデルの読み込み ---
model = DrivingModel()
model.load_state_dict(torch.load('driving_model.pth'))
model.eval() # 評価モード（学習をしないモード）に切り替え

# --- 3. シミュレーターの設定 ---
map_path = '/workspace/maps/levine'
env = gym.make('f110_gym:f110-v0', 
               map=map_path, 
               map_ext='.png', 
               num_agents=1)

obs, step_reward, done, info = env.reset(np.array([[0.0, 0.0, 0.0]]))
env.render()

print("AIによる自動運転を開始します！")

# --- 4. 走行ループ ---
try:
    while True:
        # LiDARデータの取得
        scan = obs['scans'][0]
        
        # PyTorchが計算できる形(Tensor)に変換
        # [1080] -> [1, 1080] (バッチサイズの次元を追加)
        input_tensor = torch.from_numpy(scan).float().unsqueeze(0)
        
        # AIに予測させる (推論)
        with torch.no_grad(): # 計算を速くするため勾配計算をオフにする
            prediction = model(input_tensor)
        
        # 結果を取り出す (Tensor -> numpy)
        action_np = prediction.squeeze(0).numpy()
        
        # シミュレーターに反映
        steer = action_np[0]
        speed = action_np[1]
        
        # 安全のため速度を制限（必要に応じて調整）
        speed = np.clip(speed, 0.0, 2.0)
        
        action = np.array([[steer, speed]])
        obs, reward, done, info = env.step(action)
        env.render()
        
        if done:
            print("衝突しました。リセットします。")
            obs, _, _, _ = env.reset(np.array([[0.0, 0.0, 0.0]]))
            
except KeyboardInterrupt:
    print("走行を終了します。")
