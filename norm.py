import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_distance_distribution(basis, method, dim, n):
    # ファイルパスの設定
    #file_path = Path(f"./code/point_generation/generated_data/{basis}/{method}/dim_{dim}/n_{n}.csv")
    file_path = Path(f"./code/point_generation/generated_data/thinning/dim_{dim}/n_{n}.csv")
    
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return

    # 1. データの読み込み
    df = pd.read_csv(file_path)
    
    # 2. 座標列の抽出 (coord_1, coord_2, ... , coord_d)
    coord_cols = [c for c in df.columns if c.startswith('coord_')]
    coords = df[coord_cols].values
    coords_1 = (coords+np.array([i*2**0.5 for i in range(dim)])) % 1.0  # (1,0,1,0,...)に近い点を作るための変換
    coords_2 = (coords+np.array([0.3]*dim)) % 1.0
    
    # 3. ユークリッド距離の計算: r = sqrt(x1^2 + x2^2 + ... + xd^2)
    distances_from_1= np.linalg.norm(1-coords, axis=1)
    distances_from_0 = np.linalg.norm(coords, axis=1)
    distances_from_c = np.linalg.norm(coords-0.5, axis=1)
    distances_from_p = np.linalg.norm(coords_2-0.5, axis=1)
    distances_from_q = np.linalg.norm(coords_1-0.5, axis=1)
    
    # 4. プロット
    plt.figure(figsize=(10, 6))
    
    # ヒストグラムと密度の推定 (30試行分すべてを混ぜて全体の傾向を表示)
    #sns.histplot(distances_from_1, bins=50, kde=False, stat="density", color="skyblue", alpha=0.6, label="Distance from $(1,1,\dots,1)$")
    #sns.histplot(distances_from_0, bins=50, kde=False, stat="density", color="lightgreen", alpha=0.6, label="Distance from $(0,0,\dots,0)$")
    sns.histplot(distances_from_c, bins=150, kde=False, stat="density", color="skyblue", alpha=0.6, label="Distance from the center")
    #sns.histplot(distances_from_p, bins=150, kde=False, stat="density", color="aqua", alpha=0.6, label="Distance from p$")
    sns.histplot(distances_from_p, bins=150, kde=False, stat="density", color="lightgreen", alpha=0.6, label="Distance from the center after the shift")
    
    # 理論的な最大距離 (d次元単位立方体の対角線の長さ: sqrt(d))
    max_dist = np.sqrt(len(coord_cols))
    plt.axvline(max_dist, color='red', linestyle='--', label=f'Max possible distance ($\sqrt{{{dim}}}$)')
    #plt.axvline((5/6)**0.5, color='red', linestyle='--', label=f'Theoretical Mode Distance ($\sqrt{{{dim}}}$)')

    
    #plt.title(f"Distribution of Euclidean Distances from Origin and (1,1,,,1)\n({basis} - {method}, dim={dim}, n={n}, 30 trials)")
    plt.title(f"Distribution of Euclidean Distances from Origin and (1,1,,,1)\n({basis} - {method}, dim={dim}, n={n}, 20 trials)")
    plt.xlabel("Euclidean Distance $r$")
    plt.ylabel("Density")
    plt.legend()

    plt.grid(axis='y', alpha=0.3)
    
    # 保存
    save_name = f"./code/exp_result/norm/dist_plot_{basis}_{method}_d{dim}_n{n}_origin.pdf"
    #plt.savefig(save_name)
    plt.show()
    print(f"Saved: {save_name}")

# 実行例
if __name__ == "__main__":
    # 見たいパラメータを指定
    plot_distance_distribution(
        basis="Unanchored_Sob", 
        method="Oscillating",
        dim=10,
        n= 512
    )