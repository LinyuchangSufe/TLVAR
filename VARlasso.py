import numpy as np
from sklearn.linear_model import Lasso

class VARLasso:
    def __init__(self, lags, alpha):
        """
        VAR-Lasso 模型构造函数
        :param lags: 滞后阶数
        :param alpha: Lasso 正则化强度 (λ)
        """
        self.lags = lags
        self.alpha = alpha
        self.model = None

    def _create_lagged_matrix(self, data):
        """
        构建滞后特征矩阵
        :param data: 时间序列数据，形状为 (n_samples, n_features)
        :return: 滞后特征矩阵 X 和目标矩阵 Y
        """
        n_samples, n_features = data.shape
        X, Y = [], []
        for i in range(self.lags, n_samples):
            X.append(data[i - self.lags:i].flatten())  # 滞后特征展开为一维
            Y.append(data[i])  # 当前时间点的观测值
        return np.array(X), np.array(Y)

    def fit(self, data):
        """
        训练 VAR-Lasso 模型
        :param data: 时间序列数据，形状为 (n_samples, n_features)
        """
        X, Y = self._create_lagged_matrix(data)
        self.model = Lasso(alpha=self.alpha, max_iter=10000)
        self.model.fit(X, Y)

    def predict(self, data, steps=1):
        """
        使用训练好的模型进行预测
        :param data: 时间序列数据，形状为 (n_samples, n_features)
        :param steps: 预测的步数
        :return: 预测结果
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用 fit() 方法。")

        predictions = []
        current_data = data[-self.lags:]  # 提取最后的滞后窗口

        for _ in range(steps):
            X_pred = current_data.flatten().reshape(1, -1)  # 滞后特征
            Y_pred = self.model.predict(X_pred)
            predictions.append(Y_pred)

            # 更新当前数据窗口
            current_data = np.vstack([current_data[1:], Y_pred])

        return np.array(predictions)



# model = VARLasso( 1, 0.1)
# model.fit(Ys_train[k])  # 手动指定滞后阶数为 3
# model.model.coef_