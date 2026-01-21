import gym
import f110_gym  # 重要: これをインポートしないと環境が登録されません
import time
import numpy as np

# マップの読み込み
# F1TENTH Gymは古いgym(0.19/0.21)ベースで作られているため、
# gymnasiumではなくgym.makeを使います。
env = gym.make('f110_gym:f110-v0', 
               map='/root/f1tenth_gym/examples/maps/levine', 
               map_ext='.png', 
               num_agents=1)

# 初期化 (gym 0.19では return が obs, reward, done, info の4つです)
# options引数も古い形式では使えない場合があるため、reset後にポーズを設定するのが無難ですが、
# f1tenth_gymのバージョンによっては引数が通るため一旦このままで試します。
obs, step_reward, done, info = env.reset(np.array([[0.0, 0.0, 0.0]]))
env.render()

print("Simulation Started! (Press Ctrl+C to stop)")

# 200ステップ（約2秒間）走らせる
for i in range(200):
    # ステアリング0(直進), 速度1.0 で進む
    action = np.array([[0.0, 1.0]])
    
    # 古いgymのstepメソッドは戻り値が4つ (obs, reward, done, info)
    obs, reward, done, info = env.step(action)
    
    env.render()
    time.sleep(0.01)

print("Finished.")
