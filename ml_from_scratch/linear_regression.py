import numpy as np
import matplotlib.pyplot as plt

def MSE(y_true, y_pred):
    return np.mean((y_true - y_pred)** 2)

class LinearRegression:
    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.w = None
        self.b = 0.0
        self.losses = []

    def predict(self, X):
        return np.dot(X, self.w) + self.b

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.losses = []
        
        for i in range(self.n_iters):
            y_pred = np.dot(X, self.w) + self.b
            self.losses.append(MSE(y, y_pred))

            dw = (2 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)
            self.w -= self.lr * dw
            self.b -= self.lr * db

if __name__ == '__main__':
    np.random.seed(60)
    X = 2 * np.random.rand(100, 1)
    y = 4 * X[:, 0] + 6 + np.random.randn(100) * 0.5

    model = LinearRegression(lr=0.1)
    model.fit(X, y)
    print('w = ', model.w, ' b = ', model.b)
    print('MSE = ', MSE(y, model.predict(X)))

    plt.scatter(X[:, 0], y,s =10, label='data')
    x_line = np.array([[X.min()], [X.max()]])
    plt.plot(x_line[:, 0], model.predict(x_line), color='red', label='fitted line')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('linear regression (gradient descent)')
    plt.legend()
    plt.savefig('ml_from_scratch/images/linear_regression.png')
    plt.show()

    plt.plot(model.losses)
    plt.xlabel('iteration')
    plt.ylabel('MSE')
    plt.title('loss histoy')
    plt.savefig('ml_from_scratch/images/linear_regression_loss.png')
    plt.show()
    