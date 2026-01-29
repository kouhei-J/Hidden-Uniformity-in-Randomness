import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import KDTree

def get_graph_labels(points, k, r):
    """
    可視化用に、各点のラベル（色）を直接返す関数
    """
    m, s = points.shape
    tree = KDTree(points)
    _, neighbors = tree.query(points, k=r+1)
    adj = [neighbors[i][1:] for i in range(m)]
    
    labels = np.full(m, -1, dtype=int)
    group_counts = np.zeros(k, dtype=int)
    
    for i in range(m):
        neighbor_colors = {labels[n] for n in adj[i] if labels[n] != -1}
        candidate_colors = [c for c in range(k) if c not in neighbor_colors]
        
        if candidate_colors:
            best_color = candidate_colors[np.argmin(group_counts[candidate_colors])]
        else:
            color_clash_counts = np.array([np.sum(labels[adj[i]] == c) for c in range(k)])
            best_color = np.where(color_clash_counts == np.min(color_clash_counts))[0][np.argmin(group_counts[color_clash_counts == np.min(color_clash_counts)])]
            
        labels[i] = best_color
        group_counts[best_color] += 1
    return labels

# パラメータ設定
m = 128
k = 4
s = 2
r = 3  # 2次元での近傍数設定
np.random.seed(42)
points = np.random.rand(m, s)
labels = get_graph_labels(points, k, r)

# 色の設定
colors = ['#FF4B00', '#005AFF', '#03AF7A', '#F6AA00'] # バリアフリー色覚配慮

# Figureの作成 (2行4列のグリッド)
fig = plt.figure(figsize=(16, 8))
gs = fig.add_gridspec(2, 4)

# ① 全体図 (上段中央の2スパン分を使用)
ax_all = fig.add_subplot(gs[0, 1:3])
for i in range(k):
    idx = (labels == i)
    ax_all.scatter(points[idx, 0], points[idx, 1], c=colors[i], label=f'Group {i+1}', s=40, edgecolors='k', linewidth=0.5)
ax_all.set_title("Overall: 128 Points Partitioned (r=3)", fontsize=14, fontweight='bold')
ax_all.set_aspect('equal')
ax_all.legend(loc='upper right', bbox_to_anchor=(1.5, 1))

# ②〜⑤ 個別図 (下段)
for i in range(k):
    ax = fig.add_subplot(gs[1, i])
    # 全体を薄い灰色でプロット
    ax.scatter(points[:, 0], points[:, 1], c='lightgray', s=20, alpha=0.3)
    # 特定のグループだけを強調
    idx = (labels == i)
    ax.scatter(points[idx, 0], points[idx, 1], c=colors[i], s=50, edgecolors='k', linewidth=0.7)
    
    ax.set_title(f"Subset {i+1} (n=32)", fontsize=12)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([]) # 目盛りを消して見やすく

plt.tight_layout()
plt.show()

# 保存
fig.savefig("visual.pdf")