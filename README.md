"""Лабораторна робота №1, варіант 10.
Логістична регресія для класифікації текстів на корпусі Subjectivity Dataset v1.0
(nltk id: subjectivity). Клас 1 = subjective (суб'єктивне речення, quote.tok),
клас 0 = objective (об'єктивне речення, plot.tok).
"""
import random
import numpy as np
import nltk
from nltk.corpus import subjectivity
from utils import process_tweet, build_freqs

# nltk.download('subjectivity'); nltk.download('stopwords')   # перший запуск

# ---------- 1. Дані ----------
random.seed(42)
subj = [' '.join(s) for s in subjectivity.sents(categories='subj')]   # 5000
obj = [' '.join(s) for s in subjectivity.sents(categories='obj')]     # 5000
random.shuffle(subj)
random.shuffle(obj)

N_TRAIN = 4000                      # 4000 + 4000 train, 1000 + 1000 test
train_pos, test_pos = subj[:N_TRAIN], subj[N_TRAIN:]
train_neg, test_neg = obj[:N_TRAIN], obj[N_TRAIN:]
train_x, test_x = train_pos + train_neg, test_pos + test_neg
train_y = np.append(np.ones(len(train_pos)), np.zeros(len(train_neg)))
test_y = np.append(np.ones(len(test_pos)), np.zeros(len(test_neg)))
print(f'train: {len(train_x)}, test: {len(test_x)}')


# ---------- 4. Модель ----------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def gradientDescent(x, y, theta, alpha, num_iters, verbose=True):
    m = x.shape[0]
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    eps = 1e-15
    for i in range(num_iters):
        h = sigmoid(np.dot(x, theta))
        h_safe = np.clip(h, eps, 1 - eps)
        J = (-1 / m) * np.sum(y * np.log(h_safe) + (1 - y) * np.log(1 - h_safe))
        theta = theta - (alpha / m) * np.dot(x.T, (h - y))
        if verbose and i % 100 == 0:
            print(i, J)
    return J, theta


# ---------- 5. Ознаки та передбачення ----------
def extract_features(text, freqs):
    x = np.zeros((1, 3))
    x[0, 0] = 1
    for word in process_tweet(text):
        x[0, 1] += freqs.get((word, 1.0), 0)
        x[0, 2] += freqs.get((word, 0.0), 0)
    return x


def predict_tweet(text, freqs, theta):
    return sigmoid(np.dot(extract_features(text, freqs), theta))


def test_logistic_regression(test_x, test_y, freqs, theta):
    y_hat = [1 if predict_tweet(t, freqs, theta) > 0.5 else 0 for t in test_x]
    return np.sum(np.array(y_hat) == np.squeeze(test_y)) / len(test_x)


if __name__ == '__main__':
    # ---------- 3. Словник частотностей ----------
    freqs = build_freqs(train_x, train_y)
    print('Розмір словника (пар слово-клас):', len(freqs))
    print(process_tweet(train_pos[0]))

    # ---------- 6. Навчання ----------
    X = np.zeros((len(train_x), 3))
    for i in range(len(train_x)):
        X[i, :] = extract_features(train_x[i], freqs)
    Y = train_y
    J, theta = gradientDescent(X, Y, np.zeros((3, 1)), 1e-9, 1500)
    print(f'Помилка після навчання: {J:.8f}.')
    print(f'Вектор вагових коефіцієнтів: {[round(float(t), 8) for t in np.squeeze(theta)]}')

    # ---------- 7. Тест ----------
    acc = test_logistic_regression(test_x, test_y, freqs, theta)
    print(f'Точність логістичної регресії: {acc:.4f}')

    # ---------- 8. Власні приклади ----------
    for my_text in ['I think this film is wonderful and absolutely beautiful, I loved every minute of it!',
                    'The film follows a detective who investigates a murder in a small town in 1947.']:
        print(process_tweet(my_text))
        y_hat = predict_tweet(my_text, freqs, theta)
        print(y_hat)
        print('Суб\'єктивне (клас 1)' if y_hat > 0.5 else 'Об\'єктивне (клас 0)')
