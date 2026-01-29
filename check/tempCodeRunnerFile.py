
def lower_bound(m, s ,N, UB):
    UB = upper_bound_of_P(m, s, N)
    return 1.0 / ((1.0 - calculate_p_lower(m, s, N)) ) + 1.0

for j in range(2, 10):
    m_val = j
    s_val = 6
    N_val = float(2 ** ((m_val* s_val)+math.log2(math.log(2))/2)) * m_val 
    UB_val = upper_bound_of_P(m_val, s_val, N_val)
    LB_val = lower_bound(m_val, s_val, N_val, UB_val)
    print(f"m={m_val}, s={s_val}, N={N_val:.2e}, LB