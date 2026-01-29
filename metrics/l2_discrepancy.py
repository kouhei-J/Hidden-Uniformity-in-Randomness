import numpy as np
import sys
import os

# プロジェクトのルートディレクトリをPythonのパスに追加
# これにより、他のディレクトリから 'sequences' モジュールをインポートできる
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sequences.generators import generate_random_points


def calculate_l2_discrepancy_squared(points: np.ndarray) -> float:
    """
    点集合のL2-discrepancyの2乗を計算します。
    Warnockの公式に基づいた、ベクトル化された実装です。

    Args:
        points (np.ndarray): (N, s) の形状を持つ点集合。Nが点の数, sが次元。

    Returns:
        float: 計算されたL2-discrepancyの2乗。
    """
    if not isinstance(points, np.ndarray) or points.ndim != 2:
        raise ValueError("pointsは (N, s) の形状を持つNumPy配列でなければなりません。")
    
    N, s = points.shape

    if N == 0:
        # 点がない場合、discrepancyは定数項Aのみとなる
        return 1.0 / (3.0**s)

    # --- Term A: 1 / 3^s ---
    term_A = 1.0 / (3.0**s)

    # --- Term B: (2/N) * Σ[n=0 to N-1] Π[i=1 to s] (1-x_ni^2)/2 ---
    # (1 - points**2) / 2.0 で各要素を計算 -> shape(N, s)
    # np.prod(..., axis=1) で各点(行)ごとに次元方向(列)の積を計算 -> shape(N,)
    prod_B = np.prod((1.0 - points**2) / 2.0, axis=1)
    term_B = (2.0 / N) * np.sum(prod_B)

    # --- Term C: (1/N^2) * Σ[m,n=0 to N-1] Π[i=1 to s] min(1-x_mi, 1-x_ni) ---
    # この二重ループは計算量が大きいため、NumPyのブロードキャスト機能で高速化します。
    one_minus_points = 1.0 - points
    
    # m_pointsを(N, 1, s)、n_pointsを(1, N, s)に変形
    m_points = one_minus_points[:, np.newaxis, :]
    n_points = one_minus_points[np.newaxis, :, :]
    
    # ブロードキャストにより(N, N, s)形状の配列が生成され、要素ごとの最小値が計算される
    min_vals = np.minimum(m_points, n_points)
    
    # 各ペアについて次元方向(axis=2)の積を計算し、(N, N)のカーネル行列を得る
    prod_C_matrix = np.prod(min_vals, axis=2)
    
    # 行列の全要素の和を取り、N^2で割る
    term_C = (1.0 / N**2) * np.sum(prod_C_matrix)

    discrepancy_sq = term_A - term_B + term_C
    return discrepancy_sq

# --- ここから下のクラスを追加 ---

class L2DiscrepancyCalculator:
    """
    L2-discrepancyの差分計算を効率的に行うためのクラス。
    Greedyアルゴリズムでの使用を想定しています。
    """

    def __init__(self, s: int):
        self.s = s
        self.points = np.empty((0, s))
        self.N = 0
        
        # B項とC項の「和」の部分を保持する
        self._sum_B_parts = 0.0
        self._sum_C_parts = 0.0

    @classmethod
    def from_points(cls, initial_points: np.ndarray):
        """
        既存の点群から計算機インスタンスを初期化します。
        """
        if initial_points.ndim != 2 or initial_points.shape[0] == 0:
            raise ValueError("初期点は空でない2次元配列である必要があります。")
        
        N, s = initial_points.shape
        # 新しいインスタンスを作成
        calculator = cls(s)
        
        # 全ての点を一括で追加して初期状態を計算する
        # (この初回計算はO(N^2)だが、一度だけなので許容)
        calculator._sum_B_parts = np.sum([calculator._calculate_B_part(p) for p in initial_points])
        
        one_minus_points = 1.0 - initial_points
        m_points = one_minus_points[:, np.newaxis, :]
        n_points = one_minus_points[np.newaxis, :, :]
        min_vals = np.minimum(m_points, n_points)
        prod_C_matrix = np.prod(min_vals, axis=2)
        calculator._sum_C_parts = np.sum(prod_C_matrix)
        
        calculator.points = initial_points.copy()
        calculator.N = N
        return calculator

    def _calculate_B_part(self, point: np.ndarray) -> float:
        """ある1点に対するB項の要素(Π...)を計算"""
        return np.prod((1.0 - point**2) / 2.0)

    def _calculate_C_part(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """2点に対するC項の要素(Π min(...))を計算"""
        return np.prod(np.minimum(1.0 - p1, 1.0 - p2))

    def add_point(self, new_point: np.ndarray):
        """
        点集合に新しい点を1つ追加し、内部状態を更新します。
        """
        # --- C項の更新 ---
        # 既存の各点と新しい点の間の相互作用を計算して加算
        interaction_term = 0.0
        if self.N > 0:
            # ベクトル化して一括計算
            interaction_term = np.sum([self._calculate_C_part(p, new_point) for p in self.points])

        # 新しい点自身との相互作用 + 既存点との相互作用(2倍)
        self._sum_C_parts += self._calculate_C_part(new_point, new_point) + 2 * interaction_term
        
        # --- B項の更新 ---
        self._sum_B_parts += self._calculate_B_part(new_point)
        
        # --- 内部状態の更新 ---
        self.points = np.vstack([self.points, new_point])
        self.N += 1

    def remove_point(self, index_to_remove: int):
        """
        指定されたインデックスの点を1つ削除し、内部状態を更新します。
        """
        if not (0 <= index_to_remove < self.N):
            raise IndexError("削除する点のインデックスが範囲外です。")

        point_to_remove = self.points[index_to_remove]
        
        # --- B項の更新 (削除する点の寄与を引く) ---
        self._sum_B_parts -= self._calculate_B_part(point_to_remove)
        
        # --- C項の更新 (削除する点の寄与を引く) ---
        # 残りの各点と削除する点の間の相互作用
        remaining_points = np.delete(self.points, index_to_remove, axis=0)
        interaction_term = 0.0
        if self.N > 1:
            interaction_term = np.sum([self._calculate_C_part(p, point_to_remove) for p in remaining_points])
            
        # 自身との相互作用 + 残りの点との相互作用(2倍) を引く
        self._sum_C_parts -= (self._calculate_C_part(point_to_remove, point_to_remove) + 2 * interaction_term)
        
        # --- 内部状態の更新 ---
        self.points = remaining_points
        self.N -= 1

    def get_discrepancy_squared(self) -> float:
        """
        現在の点集合に基づいてL2-discrepancyの2乗を計算します。
        """
        if self.N == 0:
            return 1.0 / (3.0**self.s)
            
        term_A = 1.0 / (3.0**self.s)
        term_B = (2.0 / self.N) * self._sum_B_parts
        term_C = (1.0 / self.N**2) * self._sum_C_parts
        
        return term_A - term_B + term_C

    def copy(self):
        """
        現在の状態のディープコピーを作成します。
        Greedyサーチで状態を分岐させるために使用します。
        """
        new_calc = L2DiscrepancyCalculator(self.s)
        new_calc.points = self.points.copy()
        new_calc.N = self.N
        new_calc._sum_B_parts = self._sum_B_parts
        new_calc._sum_C_parts = self._sum_C_parts
        return new_calc

if __name__ == '__main__':
    # --- このファイルが直接実行された場合のテストコード ---
    # このテストを実行するには、プロジェクトのルートディレクトリから
    # python -m metrics.l2_discrepancy
    # と実行してください。
    
    print("L2 Discrepancy計算モジュールのテスト")

    # Test Case 1: シンプルな2次元のケース
    test_points_2d = generate_random_points(m=50, s=2, seed=123)
    l2d_sq_2d = calculate_l2_discrepancy_squared(test_points_2d)
    print(f"\n50点の2次元点列の L2-discrepancy^2: {l2d_sq_2d:.6f}")
    assert isinstance(l2d_sq_2d, float)
    # 条件が満たされない場合はエラーメッセージを発する

    # Test Case 2: より高次元のケース
    test_points_5d = generate_random_points(m=100, s=5, seed=456)
    l2d_sq_5d = calculate_l2_discrepancy_squared(test_points_5d)
    print(f"100点の5次元点列の L2-discrepancy^2: {l2d_sq_5d:.6f}")
    
    # Test Case 3: 理論値が分かっている簡単なケース (1次元、1点 {0.5})
    # (L_2,1)^2 = 1/3 - (2/1)*((1-0.5^2)/2) + (1/1^2)*min(1-0.5, 1-0.5)
    #          = 1/3 - 0.75 + 0.5 = 1/3 - 0.25 = 1/12
    point_1d = np.array([[0.5]])
    l2d_sq_1d = calculate_l2_discrepancy_squared(point_1d)
    print(f"1点 {{0.5}} (1D) の L2-discrepancy^2: {l2d_sq_1d:.6f} (理論値: 1/12 ≈ 0.083333)")
    assert np.isclose(l2d_sq_1d, 1.0/12.0)

    # --- クラスのテストコードを追加 ---
    print("\nL2DiscrepancyCalculator クラスのテスト")
    points = generate_random_points(m=10, s=2, seed=789)
    
    # 1点ずつ追加して計算
    calc = L2DiscrepancyCalculator(s=2)
    for i in range(len(points)):
        calc.add_point(points[i])
        d_incremental = calc.get_discrepancy_squared()
        # 全点を使って一括計算
        d_batch = calculate_l2_discrepancy_squared(points[:i+1])
        print(f"{i+1}点: 差分計算={d_incremental:.6f}, 一括計算={d_batch:.6f}")
        assert np.isclose(d_incremental, d_batch)

    print("\nテスト完了: 正常に計算されました。")