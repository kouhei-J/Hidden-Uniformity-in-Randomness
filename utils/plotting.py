import numpy as np
import matplotlib.pyplot as plt
import os
import math

def plot_point_sets(point_sets: list[np.ndarray], 
                      titles: list[str], 
                      suptitle: str,
                      ncols: int = 3,
                      output_folder: str = 'results'):
    """
    複数の2次元点群を並べてプロットし、画像として保存します。

    Args:
        point_sets (list[np.ndarray]): プロットする点群のリスト。
        titles (list[str]): 各サブプロットのタイトル。
        suptitle (str): 図全体のメインタイトル。
        output_folder (str): 画像を保存するフォルダ名。
    """
    num_plots = len(point_sets)
    if num_plots == 0:
        return
    
    nrows = math.ceil(num_plots / ncols)
        
    # figsizeはプロット数に応じて調整
    fig, axes = plt.subplots(1, num_plots, figsize=(5 * ncols, 5 * nrows), dpi=120)
    
    # プロットが1つの場合でもaxesがリストになるように調整
    if num_plots == 1:
        axes = np.array([axes])
    axes_flat = axes.flatten()

    for i in range(len(axes_flat)):
        ax = axes_flat[i]
        
        # 描画するデータがある場合
        if i < num_plots:
            points = point_sets[i]
            title = titles[i]
            
            if points.shape[1] != 2:
                ax.text(0.5, 0.5, f'Cannot plot\n(dim: {points.shape[1]})', 
                        ha='center', va='center', color='red')
            else:
                ax.scatter(points[:, 0], points[:, 1], s=20, alpha=0.7)
            
            ax.set_title(title, fontsize=12)
            ax.set_xlabel("x-axis")
            ax.set_ylabel("y-axis")
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, linestyle='--', alpha=0.6)
        else:
            # 余ったサブプロット（枠）を非表示にする
            ax.axis('off')

    fig.suptitle(suptitle, fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # suptitleと重ならないように調整

    # 結果保存フォルダがなければ作成
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # ファイル名に使えない文字を置換
    safe_suptitle = suptitle.replace(' ', '_').replace('=', '').replace(',', '')
    output_path = os.path.join(output_folder, f'{safe_suptitle}.pdf')
    
    plt.savefig(output_path, bbox_inches='tight')
    print(f"\nプロットを '{output_path}' に保存しました。")
    plt.show()