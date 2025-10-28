import numpy as np
from sklearn.linear_model import Lasso

class VARLasso:
    def __init__(self, lags, alpha):
        self.lags = lags
        self.alpha = alpha
        self.model = None

    def _create_lagged_matrix(self, data):
        n_samples, n_features = data.shape
        X, Y = [], []
        for i in range(self.lags, n_samples):
            X.append(data[i - self.lags:i].flatten())  
            Y.append(data[i]) 
        return np.array(X), np.array(Y)

    def fit(self, data):
        X, Y = self._create_lagged_matrix(data)
        self.model = Lasso(alpha=self.alpha, max_iter=10000)
        self.model.fit(X, Y)

    def predict(self, data, steps=1):
        if self.model is None:
            raise ValueError("Model has not been fitted yet.")

        predictions = []
        current_data = data[-self.lags:] 

        for _ in range(steps):
            X_pred = current_data.flatten().reshape(1, -1)  
            Y_pred = self.model.predict(X_pred)
            predictions.append(Y_pred)


            current_data = np.vstack([current_data[1:], Y_pred])

        return np.array(predictions)