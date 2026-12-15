"""
1. pick k random centroids.
2. assign points to their nearest centroids.
3. move each centroid to the mean of assigned points.
4. repeat 2-3 until the centroids stop moving.

scikit-learn is only used for loading and scaling the data.

dataset: wine (3 grape varieties)
"""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

def squared_distance(a, b):
    return np.sum((a - b) ** 2)


class KMeans:
    def __init__(self, K=3, n_iters=100, tol=1e-4, seed= 0):
        self.K = K
        self.n_iters = n_iters
        self.tol = tol
        self.seed = seed

    def inertia(self, X, labels):
        return np.sum((X - self.centroids[labels]) ** 2)

    def assign(self, X):
        labels = []
        for point in X:
            dis = []
            for centroid in self.centroids:
                dis.append(squared_distance(point, centroid))
            
            nearest = np.argmin(dis)
            labels.append(nearest)
        return np.array(labels)

    def fit(self, X):
        # random centroids
        np.random.seed(self.seed)
        index = np.random.choice(len(X), self.K, replace=False)
        self.centroids = X[index]
        self.inertia_history = []

        labels = self.assign(X)
        for i in range(self.n_iters):
            new_centroids = self.centroids.copy()

            for j in range(self.K):
                points = []
                for k in range(len(X)):
                    if labels[k] == j:
                        points.append(X[k])
                if len(points) > 0:
                    new_centroids[j] =np.mean(points, axis=0)

            movement = np.sum((new_centroids - self.centroids) ** 2)
            self.centroids = new_centroids
            # re-assigning points
            labels = self.assign(X)
            self.inertia_history.append(self.inertia(X, labels))
            # break if centroids barely moved
            if movement < self.tol:
                break

        self.labels = self.assign(X)
        self.inertia_value = self.inertia(X, self.labels)

    def predict(self, X):
        return self.assign(X)

if __name__ == '__main__':
    data = load_wine()
    X = StandardScaler().fit_transform(data.data)
    y = data.target

    model = KMeans()
    model.fit(X)
    print('iterations: ', len(model.inertia_history))
    print('inertia: ', model.inertia_value)
