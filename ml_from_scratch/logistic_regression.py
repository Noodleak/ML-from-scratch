import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def BCE(y_true, y_hat):
    n = len(y_true)
    return -(1 / n) * np.sum(y_true * np.log(y_hat) + (1 - y_true) * np.log(1 - y_hat))


def accuracy(y_true, y_hat):
    return np.mean(y_true == y_hat)

class LogisticRegression:
    def __init__(self, lr=0.1, n_iters= 1000):
        self.lr = lr
        self.n_iters = n_iters
        self.w = None
        self.b = 0
        self.losses = []

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.losses = []

        for i in range(self.n_iters):
            y_hat = sigmoid(np.dot(X, self.w) + self.b)
            self.losses.append(BCE(y, y_hat))

            dw = np.dot(X.T, (y_hat - y)) / m
            db = np.sum(y_hat - y) / m
            self.b -= self.lr * db
            self.w -= self.lr * dw

    def predict_proba(self, X):
        return sigmoid(np.dot(X, self.w) + self.b)

    def predict(self, X, threshold= 0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


if __name__ == '__main__':
    np.random.seed(42)
    X0 = np.random.randn(100, 2) - 1
    X1 = np.random.randn(100, 2) + 1  
    X = np.vstack([X0, X1])
    y = np.array([0] * 100 + [1] * 100)

    index = np.random.permutation(len(y))
    X, y = X[index], y[index]

    X_train, X_test = X[:160], X[160:]
    y_train, y_test = y[:160], y[160:]


    model = LogisticRegression()
    model.fit(X_train, y_train)
    print('w = ', model.w, 'b = ', model.b)
    print(f'train accuracy: {accuracy(y_train ,model.predict(X_train))}')
    print(f'test accuracy: {accuracy(y_test ,model.predict(X_test))}')

    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm", marker='o', label='train')
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="coolwarm", marker='*', label='test')
    x1_vals = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
    x2_vals = -(model.w[0] * x1_vals + model.b) / model.w[1]
    plt.plot(x1_vals, x2_vals, "k--", label="decision boundary")
    plt.title("logistic regression")
    plt.xlabel('feature 1')
    plt.ylabel('feature 2')
    plt.legend()
    plt.savefig("ml_from_scratch/images/logistic_regression.png")
    plt.show()
    
    plt.plot(model.losses)
    plt.title('loss history')
    plt.xlabel('iterations')
    plt.ylabel('BCE')
    plt.savefig('ml_from_scratch/images/logistic_regression_loss.png')
    plt.show()