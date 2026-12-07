"""П. 9: вплив розміру вибірки, швидкості навчання і кількості ітерацій на точність."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lab1 import (train_pos, train_neg, test_x, test_y, extract_features,
                  gradientDescent, test_logistic_regression)
from utils import build_freqs


def run(n_per_class, alpha, iters):
    tx = train_pos[:n_per_class] + train_neg[:n_per_class]
    ty = np.append(np.ones(n_per_class), np.zeros(n_per_class))
    freqs = build_freqs(tx, ty)
    X = np.vstack([extract_features(t, freqs) for t in tx])
    J, theta = gradientDescent(X, ty, np.zeros((3, 1)), alpha, iters, verbose=False)
    return J, test_logistic_regression(test_x, test_y, freqs, theta)


print('--- розмір вибірки (alpha=1e-9, iters=1500) ---')
sizes = [250, 500, 1000, 2000, 4000]
res_size = []
for n in sizes:
    J, acc = run(n, 1e-9, 1500)
    res_size.append((n * 2, J, acc))
    print(f'{n*2:5d}  J={J:.4f}  acc={acc:.4f}')

print('--- швидкість навчання (n=4000/клас, iters=1500) ---')
alphas = [1e-11, 1e-10, 1e-9, 1e-8, 1e-7]
res_alpha = []
for a in alphas:
    J, acc = run(4000, a, 1500)
    res_alpha.append((a, J, acc))
    print(f'{a:.0e}  J={J:.4f}  acc={acc:.4f}')

print('--- кількість ітерацій (n=4000/клас, alpha=1e-9) ---')
iters_l = [100, 500, 1500, 5000, 15000]
res_it = []
for it in iters_l:
    J, acc = run(4000, 1e-9, it)
    res_it.append((it, J, acc))
    print(f'{it:5d}  J={J:.4f}  acc={acc:.4f}')

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot([r[0] for r in res_size], [r[2] for r in res_size], 'o-')
ax[0].set(title='Розмір тренувальної вибірки', xlabel='кількість прикладів', ylabel='точність')
ax[1].semilogx([r[0] for r in res_alpha], [r[2] for r in res_alpha], 'o-')
ax[1].set(title='Швидкість навчання α', xlabel='α', ylabel='точність')
ax[2].semilogx([r[0] for r in res_it], [r[2] for r in res_it], 'o-')
ax[2].set(title='Кількість ітерацій', xlabel='ітерацій', ylabel='точність')
for a in ax:
    a.grid(alpha=.3)
plt.tight_layout()
plt.savefig('experiments.png', dpi=130)
