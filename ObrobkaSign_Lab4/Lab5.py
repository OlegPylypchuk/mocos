import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
import warnings

warnings.filterwarnings("ignore")

N_STUDENT = 9
LIMIT = 100 * N_STUDENT

def f_t(t):
    return t ** (2 * N_STUDENT)

def integrand_real(t, wk):
    return f_t(t) * np.cos(-wk * t)

def integrand_imag(t, wk):
    return f_t(t) * np.sin(-wk * t)

def compute_kth_term(k, T):
    wk = (2 * np.pi * k) / T
    real_part, _ = quad(integrand_real, -LIMIT, LIMIT, args=(wk,), limit=200)
    imag_part, _ = quad(integrand_imag, -LIMIT, LIMIT, args=(wk,), limit=200)
    amplitude = np.sqrt(real_part ** 2 + imag_part ** 2)
    return real_part, imag_part, amplitude

def main():
    print(f"Функція: f(t) = t^{2 * N_STUDENT}")
    print(f"Межі інтегрування: [-{LIMIT}, {LIMIT}]\n")

    T_values = [4, 8, 16, 32, 64, 128]
    k_max = 10

    fig, axes = plt.subplots(len(T_values), 2, figsize=(12, 18))
    fig.suptitle(f'Спектральний аналіз ', fontsize=16)

    for i, T in enumerate(T_values):
        print(f"\n======== Розрахунок для періоду T = {T} ========")
        print(f"{'k':<5} | {'Re F(wk)':<25} | {'Im F(wk)':<25} | {'|F(wk)| (Амплітуда)':<25}")
        print("-" * 90)

        re_vals = []
        amp_vals = []
        k_list = range(k_max)

        for k in k_list:
            re, im, amp = compute_kth_term(k, T)
            re_vals.append(re)
            amp_vals.append(amp)
            print(f"{k:<5} | {re:<25.4e} | {im:<25.4e} | {amp:<25.4e}")

        ax_re = axes[i, 0]
        ax_re.plot(k_list, re_vals, 'b-o', markersize=4)
        ax_re.set_title(f'T={T}: Дійсна частина Re F(wk)')
        ax_re.set_xlabel('k')
        ax_re.set_yscale('symlog')
        ax_re.grid(True, which="both")

        ax_amp = axes[i, 1]
        ax_amp.plot(k_list, amp_vals, 'r-o', markersize=4)
        ax_amp.set_title(f'T={T}: Спектр амплітуд |F(wk)|')
        ax_amp.set_xlabel('k')
        ax_amp.set_yscale('log')
        ax_amp.grid(True, which="both")

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.show()

if __name__ == "__main__":
    main()