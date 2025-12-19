import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

n = 9
N = 80

def f(x):
    return n * np.sin(np.pi * n * x)

# Обчислення коефіцієнтів ряду Фур’є
def fourier_coeffs(func, n_terms, a, b, num_points=2000):
    x = np.linspace(a, b, num_points)
    y = func(x)
    L = (b - a) / 2

    a0 = (1 / L) * trapezoid(y, x)
    ak, bk = [], []

# Обчислюємо інтеграли за формулами для коефіцієнтів Фур’є:
    for k in range(1, n_terms + 1):
        ak_k = (1 / L) * trapezoid(y * np.cos(k * np.pi * (x - a) / L), x)
        bk_k = (1 / L) * trapezoid(y * np.sin(k * np.pi * (x - a) / L), x)
        ak.append(ak_k)
        bk.append(bk_k)

    return a0, np.array(ak), np.array(bk)

#Aпроксимація функції рядом Фур’є.
def fourier_series(x, a0, ak, bk, a, b):
    L = (b - a) / 2
    res = a0 / 2
    for k in range(1, len(ak) + 1):
        res += ak[k-1] * np.cos(k * np.pi * (x - a) / L) + bk[k-1] * np.sin(k * np.pi * (x - a) / L)
    return res

a, b = 0, np.pi

a0, ak, bk = fourier_coeffs(f, N, a, b)

x = np.linspace(a, b, 1000)
y_true = f(x)
y_fourier = fourier_series(x, a0, ak, bk, a, b)

# Відносна похибка
norm_true = np.sqrt(np.mean(y_true**2))
norm_diff = np.sqrt(np.mean((y_true - y_fourier)**2))
rel_error = (norm_diff / norm_true) * 100

print(f"Відносна похибка: {rel_error:.4f} %")


print("a0 =", a0)
for k in range(N):
    print(f"a[{k+1}] = {ak[k]:.6f}, b[{k+1}] = {bk[k]:.6f}")


plt.figure(figsize=(10, 6))
plt.plot(x, y_true, label="Оригінальна функція f(x)", color="blue")
plt.plot(x, y_fourier, label=f"Апроксимація рядом Фур’є (N={N})", color="red", linestyle="--")
plt.legend()
plt.xlabel("x")
plt.ylabel("f(x)")
plt.ylim(-13,13)
plt.xlim(0, 2/9)
plt.title("Наближення функції рядом Фур’є")
plt.grid(True)
plt.show()


k_vals = np.arange(1, N+1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.stem(k_vals, ak, basefmt="black")
ax1.set_title("Коефіцієнти a(k)")
ax1.set_xlabel("k")
ax1.set_ylabel("a(k)")
ax1.grid(True)

ax2.stem(k_vals, bk, basefmt="black")
ax2.set_title("Коефіцієнти b(k)")
ax2.set_xlabel("k")
ax2.set_ylabel("b(k)")
ax2.grid(True)

plt.tight_layout()
plt.show()

coeffs = np.column_stack([k_vals, ak, bk])
np.savetxt("fourier_results.txt", coeffs,
           header="k   a(k)       b(k)",
           fmt="%-3d %.6f %.6f")
print("Коефіцієнти збережено у файл fourier_coeffs.txt")



