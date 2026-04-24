import numpy as np

class Activation:
    """封装激活函数及其导数"""
    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x):
        return (x > 0).astype(np.float32)

    @staticmethod
    def sigmoid(x):
        x_clipped = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x_clipped))

    @staticmethod
    def sigmoid_derivative(x):
        s = Activation.sigmoid(x)
        return s * (1.0 - s)

    @staticmethod
    def softmax(x):
        shifted_x = x - np.max(x, axis=1, keepdims=True)
        exps = np.exp(shifted_x)
        return exps / np.sum(exps, axis=1, keepdims=True)


class ThreeLayerMLP:
    def __init__(self, input_dim=12288, hidden_dim=256, output_dim=10, act_fn='relu', l2_reg=0.0):
        """
        args:
        input_dim (int): 输入特征维度 (默认 64*64*3 = 12288)
        hidden_dim (int): 隐藏层大小
        output_dim (int): 类别数 
        act_fn (str): 激活函数类型 
        l2_reg (float): L2 正则化强度 
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.l2_reg = l2_reg
        
        if act_fn.lower() == 'relu':
            self.act = Activation.relu
            self.act_deriv = Activation.relu_derivative
        elif act_fn.lower() == 'sigmoid':
            self.act = Activation.sigmoid
            self.act_deriv = Activation.sigmoid_derivative
        else:
            raise ValueError("不支持的激活函数，请选择 'relu' 或 'sigmoid'")
            
        self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dim))
        
        self.W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros((1, output_dim))
        
        self.cache = {}

    def forward(self, X):
        """
        前向传播
        """
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = self.act(Z1)
        
        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = Activation.softmax(Z2)
        
        self.cache = {'X': X, 'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
        
        return A2

    def compute_loss(self, Y_pred, Y_true):
        """
        计算带有 L2 正则化的交叉熵损失
        """
        m = Y_true.shape[0]
        
        epsilon = 1e-15
        Y_pred_clipped = np.clip(Y_pred, epsilon, 1 - epsilon)
        
        correct_confidences = Y_pred_clipped[np.arange(m), Y_true]
        
        data_loss = -np.sum(np.log(correct_confidences)) / m
        
        reg_loss = 0.5 * self.l2_reg * (np.sum(self.W1**2) + np.sum(self.W2**2))
        
        return data_loss + reg_loss

    def backward(self, Y_true):
        """
        反向传播，计算梯度
        
        返回包含 'dW1', 'db1', 'dW2', 'db2' 的字典
        """
        m = Y_true.shape[0]
        
        X = self.cache['X']
        A1 = self.cache['A1']
        Z1 = self.cache['Z1']
        A2 = self.cache['A2']
        
        dZ2 = A2.copy()
        dZ2[np.arange(m), Y_true] -= 1
        
        dW2 = np.dot(A1.T, dZ2) / m + self.l2_reg * self.W2
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.act_deriv(Z1)
        
        dW1 = np.dot(X.T, dZ1) / m + self.l2_reg * self.W1
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        grads = {
            'dW1': dW1,
            'db1': db1,
            'dW2': dW2,
            'db2': db2
        }
        
        return grads

    def predict(self, X):
        """
        推理预测
        """
        A2 = self.forward(X)
        return np.argmax(A2, axis=1)