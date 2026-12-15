"""
to classify a new point, find the k nearest training points
and let them vote, the most common class among them wins.

scikit-learn is only used for splitting and scaling the data.

dataset: palmer penguins (3 species: Adelie, Chinstrap, Gentoo)
"""

import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def load_data():
    df = sns.load_dataset('penguins')
    features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
    # drop rows with missing values
    df = df.dropna(subset=features + ['species'])
    X = df[features].to_numpy()

    class_names = ['Adelie', 'Chinstrap', 'Gentoo']
    labels = {'Adelie': 0, 'Chinstrap': 1, 'Gentoo': 2}
    y = df['species'].map(labels).to_numpy()
    return X, y, class_names

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b)** 2 ))

def accuracy(y_true, y_hat):
    return np.mean(y_true == y_hat)

class KNearestNeighbors:
    def __init__(self, K=5):
        self.K = K

    def fit(self, X, y):
        self.m, self.n = X.shape
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        pred = []
        for i in X:
            pred.append(self.vote(i))
        return np.array(pred)

    def vote(self, X):
        distances = []
        for i in range(self.m):
            dis = euclidean_distance(X, self.X_train[i])
            distances.append(dis)

        nearest = np.argsort(distances)[:self.K]
        labels = self.y_train[nearest]
        return np.bincount(labels).argmax()


def plot_decision_boundray():
    pass

def plot_k_accuracy():
    pass

if __name__ == '__main__':
    X, y, class_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = KNearestNeighbors(K=3)
    model.fit(X_train, y_train)
    print(f'train accuracy: {accuracy(y_train, model.predict(X_train))}')
    print(f'test accuracy: {accuracy(y_test, model.predict(X_test))}')

    