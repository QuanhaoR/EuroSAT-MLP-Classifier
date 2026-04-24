import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from dataloader import EuroSATDataLoader
from model import ThreeLayerMLP

def load_weights(model, weights_path='weights/best_model.pkl'):
    """加载保存的最优模型权重"""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"找不到权重文件 {weights_path}，请先运行 train.py 进行训练！")
    
    with open(weights_path, 'rb') as f:
        weights = pickle.load(f)
        
    model.W1 = weights['W1']
    model.b1 = weights['b1']
    model.W2 = weights['W2']
    model.b2 = weights['b2']
    print(f"成功加载模型权重: {weights_path}")

def evaluate_and_plot_confusion_matrix(model, X_test, y_test, class_names):
    """在测试集上评估并绘制混淆矩阵"""
    print("正在测试集上进行评估...")
    y_pred = model.predict(X_test)
    
    test_acc = np.mean(y_pred == y_test)
    print(f"测试集最终准确率 (Accuracy): {test_acc:.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix (Test Acc: {test_acc:.2%})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('pics/confusion_matrix.png', dpi=300)
    print("混淆矩阵图已保存至: pics/confusion_matrix.png")
    
    return y_pred

def visualize_weights(model, num_neurons=64, save_path='pics/weight_visualization.png'):
    """
    权重可视化与空间模式观察
    将 W1 的列向量恢复成 64x64x3 的图像并可视化
    """
    W1 = model.W1  # 形状: (12288, hidden_dim)
    
    plt.figure(figsize=(10, 10))
    for i in range(min(num_neurons, W1.shape[1])):
        weight_vec = W1[:, i]
        
        weight_img = weight_vec.reshape(64, 64, 3)
        
        w_min, w_max = np.min(weight_img), np.max(weight_img)
        weight_img_normalized = (weight_img - w_min) / (w_max - w_min + 1e-8)
        
        plt.subplot(int(np.ceil(np.sqrt(num_neurons))), int(np.ceil(np.sqrt(num_neurons))), i+1)
        plt.imshow(weight_img_normalized)
        plt.axis('off')
        plt.title(f'Neur {i+1}')
        
    plt.suptitle("Visualization of First Hidden Layer Weights", fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"权重可视化图已保存至: {save_path}")

def error_analysis(X_test, y_test, y_pred, class_names, num_examples=5, save_path='pics/error_analysis.png'):
    """
    错例分析：找出分类错误的图像并展示
    """
    errors = np.where(y_test != y_pred)[0]
    
    if len(errors) == 0:
        print("太棒了，没有任何分类错误！")
        return
        
    print(f"发现 {len(errors)} 个错误分类样本，正在提取其中 {min(num_examples, len(errors))} 个用于报告分析...")
    
    np.random.seed(42) 
    selected_errors = np.random.choice(errors, size=min(num_examples, len(errors)), replace=False)
    
    plt.figure(figsize=(15, 3 * num_examples // 5 + 3))
    for i, idx in enumerate(selected_errors):
        img_flatten = X_test[idx]
        img = img_flatten.reshape(64, 64, 3)
        
        true_label = class_names[y_test[idx]]
        pred_label = class_names[y_pred[idx]]
        
        plt.subplot(1, len(selected_errors), i+1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f'True: {true_label}\nPred: {pred_label}', color='red', fontsize=10)
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"错例分析图已保存至: {save_path}")

if __name__ == "__main__":
    DATA_DIR = 'data/EuroSAT_RGB'
    loader = EuroSATDataLoader(data_dir=DATA_DIR)
    loader.load_and_preprocess()
    _, _, test_data = loader.split_data()
    X_test, y_test = test_data
    
    class_names = loader.classes
    
    mlp = ThreeLayerMLP(input_dim=12288, hidden_dim=256, output_dim=10, act_fn='relu')
    
    load_weights(mlp, weights_path='weights/best_model.pkl')
    
    y_pred = evaluate_and_plot_confusion_matrix(mlp, X_test, y_test, class_names)
    
    visualize_weights(mlp)
    
    error_analysis(X_test, y_test, y_pred, class_names, num_examples=5)