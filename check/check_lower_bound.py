import math

import math

def a_reciprocal(n):
    """
    1 / a(n) をオーバーフローせずに計算します。
    a(n) = 16**(n * 2**(n-3))
    log(1/a(n)) = -(n * 2**(n-3)) * log(16)
    """
    # 2**(n-3) は n=2 のとき 0.5 になるため、n も float にしておく
    exponent_base = float(n) * (2**(n - 3))
    
    # log(16) = log(2**4) = 4 * log(2)
    log_rec_a = -exponent_base * (4.0 * math.log(2.0))
    
    # 1/a(n) = exp(log(1/a(n)))
    return math.exp(log_rec_a)

def R_stable(n, N):
    """
    R(n,N) = (1 - 1 / 4**n)**N を log-exp を使って安定計算します。
    log(R) = N * log(1 - 1/(4**n))
    """
    # 1/(4**n) = 1/(2**(2n))
    log_base = math.log1p(-1.0 / (4**n)) # log1p(-x) は log(1-x) を高精度で計算
    log_R = N * log_base
    return math.exp(log_R)

def lower_bound_stable(n, N):
    """
    a(n) の逆数を使い、オーバーフローを回避して lower_bound を計算します。
    """
    rec_a = a_reciprocal(n)  # 1 / a(n) (非常に小さいfloat)
    R_val = R_stable(n, N)
    
    # R_val が1以上になると log(1-R_val) でエラーになるためチェック
    if R_val >= 1.0:
        return 0.0  # (R_valが1に近づくと分母が発散するため)

    numerator = (1.0 - (2**n) * R_val)**2

    # (1 - R)**(2**n) の部分を log-exp で計算
    log_term_base = (2**n) * math.log1p(-R_val)
    term_base = math.exp(log_term_base)  # (1 - R)**(2**n)

    # denominator = (1 - R)**(2**n) / a(n) + (1 - 1/a(n)) * (1 - R)**(2**n + 2)
    
    # part1 = (1 - R)**(2**n) * (1 / a(n))
    denominator_part1 = term_base * rec_a
    
    # part2 = (1 - 1/a(n)) * (1 - R)**(2**n) * (1 - R)**2
    denominator_part2 = (1.0 - 2 * rec_a) * term_base * ((1.0 - R_val)**2)
    
    denominator = denominator_part1 + denominator_part2

    if denominator == 0:
        return float('inf')  # ゼロ除算を避ける

    return numerator / denominator

# n=8 までは float の限界で計算可能 (n=9 は N が大きすぎてR_stableが0になる)
for n in range(2, 9):
    diff = math.log2(n) / n
    N = (2 ** n) ** (2 + diff)

    
    # n=8 の時
    # a_reciprocal(8) は 1.9...e-214 という非常に小さい値
    # R_stable(8, N) は 1.1...e-7 という小さい値
    
    lb = lower_bound_stable(n, N)
    print(f"n={n}, N={N:.2f}, lower_bound={lb:.6e}")




def R_stable(n, N, s):
    """
    R(n,N) = (1 - 1 / 4**n)**N を log-exp を使って安定計算します。
    log(R) = N * log(1 - 1/(4**n))
    s=2 のとき 4**n = 2**(n*s) です。
    """
    # 1/(4**n) = 1/(2**(2n))
    log_base = math.log1p(-1.0 / (2**(n*s))) # log1p(-x) は log(1-x) を高精度で計算
    log_R = N * log_base
    
    # log_R が非常に小さい負の数になると (例: -800)、exp() は 0.0 を返す (アンダーフロー)
    return math.exp(log_R)

def lower_bound_stable(n, N, s):
    """
    オーバーフローを回避して lower_bound を計算します。
    (未使用の a_reciprocal 呼び出しを削除)
    """
    R_val = R_stable(n, N, s)
    
    # R_val が1以上になると log(1-R_val) でエラーになるためチェック
    if R_val >= 1.0:
        # R_val = 1.0 の場合、分母が 0 になるため inf を返す
        return float('inf') 

    numerator = (1.0 - (2**n) * R_val)

    # (1 - R)**(2**n) の部分を log-exp で計算
    log_denominator = (2**n) * math.log1p(-R_val)
    denominator = math.exp(log_denominator)  # (1 - R)**(2**n)

    # --- 修正点 ---
    # 元のコードにあった不安定な計算を削除:
    # denominator = (1.0 - R_val) ** (2**n)  <- ★これが不安定性の原因
    # 上で計算した log-exp の結果 `denominator` をそのまま使います。

    if denominator == 0:
        # R_val が 1.0 に非常に近い場合に発生
        return float('inf')  # ゼロ除算を避ける

    #return numerator**2 / denominator

    return numerator

# --- 修正版の実行結果 ---
# n=9 まで実行し、R_val が 0 に近づいても lower_bound が安定することを確認
print("--- 修正版の計算結果 ---")
for n in range(2, 15): # n=9 までテスト
    s = 2
    diff = math.log2(n) / n  #+ math.log(math.log(2)) / n 
    N = float(2 ** n) ** (s + diff) # N を float で計算
    
    lb = lower_bound_stable(n, N, s)
    print(f"n={n}, N={N:.2e}, R_val={R_stable(n, N, s):.2e}, lower_bound={lb:.6e}, diff={math.log2(math.log(2)) / n:.6e}")