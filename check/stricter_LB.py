import math
from decimal import Decimal, getcontext

def calculate_P_high_precision(m, s, N, precision=100):
    """
    要求された式を、decimalモジュールを使って高精度で計算します。
    (べき乗の計算を .power() から ** に修正)
    """
    # 1. 計算精度（有効桁数）を設定
    try:
        getcontext().prec = precision
    except ValueError as e:
        print(f"エラー: 精度 '{precision}' は無効です。{e}")
        return None

    # 2. 定数の計算 (すべてDecimal型で行う)
    total_sum = Decimal(0)
    M = 2**m
    try:
        C = Decimal(2**(m*s))
    except (OverflowError, ValueError) as e:
        print(f"エラー: 2**(m*s) の計算でオーバーフロー発生。m={m}, s={s} {e}")
        return None
        
    if C == 0:
        print("エラー: 除数 C = 2**(m*s) が0になりました。")
        return None

    # 3. メインループ
    for k in range(M + 1):
        
        # (1) 組み合わせ
        comb_k = Decimal(math.comb(M, k))
        
        # (2) 符号
        # Nが整数の場合、** k でも .power(k) でも同じ
        sign = Decimal(-1) ** k 
        
        # (3) べき乗の底
        k_dec = Decimal(k)
        base = Decimal(1) - k_dec / C
        
        # (4) N乗
        pow_term = Decimal(0)
        if base == 0:
            if N == 0:
                pow_term = Decimal(1)
            else:
                pow_term = Decimal(0)
        else:
            try:
                # ----------------------------------------------------
                # 修正点（三度目）: .power() ではなく ** を使用します
                pow_term = base ** N
                # または組み込み関数 pow(base, N) も使用可能です
                # ----------------------------------------------------
            except Exception as e:
                print(f"エラー: k={k} でべき乗計算に失敗。base={base}, N={N}, {e}")
                return None
        
        # (5) k項目の全体
        term = comb_k * sign * pow_term
        
        # (6) 合計に加算
        total_sum += term
        
    return total_sum

def calculate_P(m,s,N):
    sum = 0.0
    for k in range(0, 2**m + 1):
        comb = math.comb(2**m, k)
        term = comb * ((-1)**k) * ((1.0 - k / (2**(m*s))) ** N)
        sum += term
    return sum

def lower_bound(m, s, N):
    denominator = 1.0 + (2.0 ** (-m * (s - 2))) * (1.0/calculate_P(m, s, N) - 1.0)
    return 1.0 / denominator

import math

def calculate_P_stable(m, s, N):
    """
    ポアソン近似を使用して、P(K個のビンがすべて空でない)を
    数値的に安定して計算します。
    
    K = 2^m
    C = 2^(m*s)
    lambda = N / C
    P_approx = (1 - exp(-lambda))^K
    
    Args:
        m (int): K = 2**m
        s (int): C = 2**(m*s)
        N (float): 点の総数
    
    Returns:
        float: 確率 P
    """
    
    try:
        K = 1 << m # 2**m
        # C を float で計算
        C_float = math.pow(2.0, m * s)
    except OverflowError:
        print(f"Error: m={m}, s={s} が大きすぎて K または C を計算できません。")
        return 0.0

    if C_float == 0.0:
        print(f"Error: C_float が 0 です。m={m}, s={s} を確認してください。")
        return 0.0
        
    N_float = float(N)
    lambda_val = N_float / C_float
    
    # lambda が非常に大きい場合、exp(-lambda) は 0 にアンダーフロー
    #if lambda_val > 700: # exp(-700) はほぼ 0
        # P_approx = (1 - 0)^K = 1^K = 1.0
    #    return 1.0
        
    # lambda が 0 の場合
    if lambda_val == 0.0:
        # P_approx = (1 - exp(0))^K = (1-1)^K = 0^K = 0.0
        return 0.0

    try:
        prob_bin_empty = math.exp(-lambda_val)
    except OverflowError:
        prob_bin_empty = 0.0 # lambda_val が正で大きい場合
    
    # P = (1 - prob_bin_empty)^K を計算
    # log(P) = K * log(1 - prob_bin_empty)
    # log1p(-x) を使って log(1-x) を高精度に計算
    try:
        log_prob_not_empty = math.log1p(-prob_bin_empty)
    except ValueError:
        # prob_bin_empty = 1 (lambda=0) の場合 log1p(0) = 0
        if prob_bin_empty == 1.0:
            return 0.0 # log_P = -inf, P = 0
        else:
            return 0.0 # log1p domain error
    
    log_P = float(K) * log_prob_not_empty
    
    # 最終的な P = exp(log_P)
    try:
        P = math.exp(log_P)
    except OverflowError:
        # log_P が非常に小さい (負で絶対値大)
        return 0.0
    
    return P

def lower_bound(m, s, N):
    """
    LBを計算します。
    """
    # 安定化された P の計算
    p_val = calculate_P_stable(m, s, N)
    
    # p_val が 0 または 1 のエッジケースを処理
    #if p_val <= 0.0:
    #    return 0.0 # ゼロ除算を避ける
    #if p_val >= 1.0:
    #    # (1/p_val - 1.0) = 0 となる
    #    return 1.0 # denominator = 1.0
        
    try:
        # 2**(-m*(s-2)) の計算
        exponent_val = -m * (s - 2)
        multiplier = math.pow(2.0, exponent_val)
    except OverflowError:
        multiplier = 0.0 if exponent_val < 0 else math.inf

    if multiplier == math.inf:
        return 0.0 # 分母が inf になる
        
    inv_p_minus_1 = (1.0 / p_val) - 1.0

    modifier = 1.0 - (2**m - 1.0) * 2.0 ** (m * (s-3) - 2 ** m * (s * m - m - 1.0/math.log(2)))
    modifier_old = 1.0 - (2**m - 1.0) * 2.0 ** (m * (s-2) - 2 ** m * (s * m - m - 1.0))
    modifier_true = 1.0 - (2**m - 1.0) * 2.0 ** (m * (s-2) - 2 ** (m-1) * m * (s-1))
    modifier2 = 1.0 - (2**m - 1.0) * 2.0 ** (m * (s-2) - 2 ** (m-1) * m)
    
    denominator = 1.0 + multiplier * inv_p_minus_1 * modifier_true
    
    if denominator == 0.0:
        return 0.0 # ゼロ除算回避

    return 1.0 / denominator

# --- 実行 ---
s=10
for m in range(2, 100):
    # N を float で計算
    try:
        # N = 2**(m*s) * m
        N_val = math.pow(2.0, m * s) * m * math.log(2)
    except OverflowError:
        print(f"m={m}, s={s}, N=Overflow, lower_bound=Error")
        continue
        
    lb = lower_bound(m, s, N_val)
    print(f"m={m}, s={s}, N={N_val:.2e}, lower_bound={lb:.6e}")