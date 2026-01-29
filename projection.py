import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def plot_2d_projection(basis, method, dim, n, trial_id=0):
    # ファイルパスの設定
    file_path = Path(f"./code/point_generation/generated_data/{basis}/{method}/dim_{dim}/n_{n}.csv")
    
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return

    # 1. データの読み込み
    df = pd.read_csv(file_path)
    
    # 2. 特定の試行 (trial_id) のデータを抽出
    df_trial = df[df['trial_id'] == trial_id]
    
    if df_trial.empty:
        print(f"Trial ID {trial_id} not found in the data.")
        return

    # 3. プロット
    plt.figure(figsize=(6, 6))
    
    # x1, x2 座標をプロット
    plt.scatter(df_trial['coord_1'], df_trial['coord_2'], 
                s=20, c='blue', alpha=0.7, edgecolors='none')
    
    # グラフの整形
    plt.title(f"2D Projection ($x_1, x_2$)\n{basis}-{method} (n={n}, dim={dim}, trial={trial_id})")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    
    # 範囲を [0, 1] に固定
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # 正方形にする
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 保存
    save_name = f"projection_{basis}_{method}_d{dim}_n{n}_t{trial_id}.png"
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_name}")

# 実行例
if __name__ == "__main__":
    # 手法ごとに比較できるように呼び出す
    plot_2d_projection("Anchored_Sob", "Oscillating", dim=10, n=128)