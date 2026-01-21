# ROS 2 Humble Desktop版をベースにする
FROM osrf/ros:humble-desktop-full

# 必要なシステムパッケージのインストール
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    git \
    wget \
    nano \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    x11-apps \
    && rm -rf /var/lib/apt/lists/*

# 【重要修正】gym 0.19.0 の記述ミスを許容するために、pipを 24.1 未満にダウングレードする
RUN pip3 install "pip<24.0"

# PyTorch (CPU版) のインストール
RUN pip3 install --ignore-installed torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# その他のライブラリ
RUN pip3 install gymnasium stable-baselines3 shimmy numpy packaging

# F1TENTH Gym (シミュレータ) のダウンロード
WORKDIR /root
RUN git clone https://github.com/f1tenth/f1tenth_gym.git
WORKDIR /root/f1tenth_gym

# 互換性維持のための setuptools ダウングレード
RUN pip3 install "setuptools==65.5.0" "wheel<0.40.0"

# 隔離環境を作らず、古い pip と setuptools を使って gym 0.19.0 をインストール
RUN pip3 install --no-build-isolation gym==0.19.0

# シミュレータ本体をインストール
RUN pip3 install -e .

# ROS 2のセットアップ
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc

WORKDIR /workspace
CMD ["/bin/bash"]