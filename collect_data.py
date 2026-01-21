import gym
import f110_gym
import time
import numpy as np
import os
import csv

# 1. データの保存先を作る
data_dir = '/workspace/data'
os.makedirs(data_dir, exist_ok=True)

# ログファイルを開く (csv形式)
csv_file = open(os.path.join(data_dir, 'driving_log.csv'), 'w', newline='')
writer = csv.writer(csv_file)
# ヘッダー: [ステップ数, ステアリング角度, 速度, LiDARデータ(1080個...)]
writer.writerow(['step', 'steer', 'speed'] + [f'lidar_{i}' for i in range(1080)])

# 2. シミュレーション環境の準備
map_path = '/workspace/maps/levine'
# マップがあるか確認
if not os.path.exists(map_path + '.png'):
    print("マップが見つかりません。前回のダウンロード手順を確認してください。")
    exit()

env = gym.make('f110_gym:f110-v0', 
               map=map_path, 
               map_ext='.png', 
               num_agents=1)

obs, step_reward, done, info = env.reset(np.array([[0.0, 0.0, 0.0]]))
env.render()

print("データ収集を開始します... (Ctrl+C で強制終了)")

# 3. 走行ループ (1000ステップ = 約10秒間)
for i in range(1000):
    # --- 簡易的な自動運転ロジック (お手本) ---
    # LiDARデータ(obs['scans'])を取得
    scan = obs['scans'][0]
    
    # 前方(真ん中のインデックス付近)の距離を見る
    center_idx = len(scan) // 2
    front_dist = scan[center_idx]
    
    # 基本は直進、前が近ければ左に避ける (超単純なルール)
    if front_dist < 2.0:
        steer = 0.5  # 左へ
        speed = 1.0
    else:
        steer = 0.0  # 直進
        speed = 2.0
    
    action = np.array([[steer, speed]])
    
    # --- データの保存 ---
    # ここで「今の状況(LiDAR)」と「操作(steer)」を記録！
    # ※学習に必要なのはこのペアです
    row = [i, steer, speed] + scan.tolist()
    writer.writerow(row)
    
    # 次のステップへ
    obs, reward, done, info = env.step(action)
    env.render()
    
    # 壁にぶつかったらリセット
    if done:
        print(f"Collision at step {i}. Resetting.")
        obs, _, done, _ = env.reset(np.array([[0.0, 0.0, 0.0]]))

csv_file.close()
print(f"完了！データは {data_dir} に保存されました。")
