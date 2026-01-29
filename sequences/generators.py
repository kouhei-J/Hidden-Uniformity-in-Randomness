import numpy as np
from scipy.stats import qmc

def generate_random_points(m: int, s: int, seed: int | None = None) -> np.ndarray:
    """
    指定された次元の単位超立方体内に、一様ランダムな点列を生成します。

    Args:
        m (int): 生成する点の数。
        s (int): 点の次元。
        seed (int | None, optional): 乱数生成器のシード値. Defaults to None.

    Returns:
        np.ndarray: 生成された点列。(m, s) の形状を持つNumPy配列。
    """
    if m <= 0:
        raise ValueError("点の数 m は正の整数でなければなりません。")
    if s <= 0:
        raise ValueError("次元 s は正の整数でなければなりません。")
        
    rng = np.random.default_rng(seed)
    points = rng.random((m, s))
    return points

def generate_sobol_points(m: int, s: int, seed: int | None = None) -> np.ndarray:
    """
    指定された次元の単位超立方体内に、Sobol点列を生成します。

    Args:
        m (int): 生成する点の数。
        s (int): 点の次元。

    Returns:
        np.ndarray: 生成されたSobol点列。(m, s) の形状を持つNumPy配列。
    """

    if m <= 0:
        raise ValueError("点の数 m は正の整数でなければなりません。")
    if s <= 0:
        raise ValueError("次元 s は正の整数でなければなりません。")
        
    sampler = qmc.Sobol(d=s, scramble=True, seed=seed)
    points = sampler.random_base2(m= int(np.ceil(np.log2(m))))
    return points

if __name__ == '__main__':
    # --- このファイルが直接実行された場合のテストコード ---
    num_points = 10
    dimensions = 2
    
    candidate_points = generate_random_points(m=num_points, s=dimensions, seed=42)
    
    print(f"{num_points}点の{dimensions}次元ランダム点列を生成しました。")
    print("形状:", candidate_points.shape)
    print("最初の5点:\n", candidate_points[:5])

    assert candidate_points.shape == (num_points, dimensions)
    assert np.all(candidate_points >= 0) and np.all(candidate_points < 1)
    
    print("\nテスト完了: 正常に生成されました。")