import os
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt

from dataloader import EuroSATDataLoader
from model import ThreeLayerMLP

def train_model(model, dataloader, epochs=50, batch_size=64, initial_lr=0.01, lr_decay=0.95, save_dir='weights'):

    train_data, val_data, _ = dataloader.split_data()
    X_train, y_train = train_data
    X_val, y_val = val_data
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, 'best_model.pkl')
    
    current_lr = initial_lr
    
    print(f"================ 训练开始 ================")
    print(f"总 Epochs: {epochs} | Batch Size: {batch_size} | 初始学习率: {initial_lr}")
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # ------------------ 训练阶段 ------------------
        epoch_train_loss = 0.0
        num_batches = 0
        
        for X_batch, y_batch in dataloader.get_batches(X_train, y_train, batch_size, shuffle=True):
            y_pred = model.forward(X_batch)
            
            loss = model.compute_loss(y_pred, y_batch)
            epoch_train_loss += loss

            grads = model.backward(y_batch)
            
            model.W1 -= current_lr * grads['dW1']
            model.b1 -= current_lr * grads['db1']
            model.W2 -= current_lr * grads['dW2']
            model.b2 -= current_lr * grads['db2']
            
            num_batches += 1
            
        avg_train_loss = epoch_train_loss / num_batches
        
        # ------------------ 验证阶段 ------------------
        val_preds = model.forward(X_val)
        val_loss = model.compute_loss(val_preds, y_val)
        
        val_preds_classes = np.argmax(val_preds, axis=1)
        val_acc = np.mean(val_preds_classes == y_val)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # ------------------ 保存最优模型 ------------------
        save_flag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            weights = {
                'W1': model.W1.copy(), 'b1': model.b1.copy(),
                'W2': model.W2.copy(), 'b2': model.b2.copy()
            }
            with open(best_model_path, 'wb') as f:
                pickle.dump(weights, f)
            save_flag = "(Saved Best)"
            
        # ------------------ 学习率衰减 ------------------
        current_lr *= lr_decay
        
        end_time = time.time()
        time_cost = end_time - start_time
        
        print(f"Epoch {epoch+1:03d}/{epochs} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.6f} | "
              f"Time: {time_cost:.2f}s{save_flag}")

    print(f"================ 训练完成 ================")
    print(f"最高验证集准确率: {best_val_acc:.4f}")
    print(f"最优模型已保存至: {best_model_path}")
    
    return history

def plot_history(history, save_path='pics/learning_curves.png'):
    
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(12, 5))
    
    # Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Accuracy 曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_acc'], 'g-', label='Validation Accuracy')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"训练曲线图已保存至: {save_path}")

if __name__ == "__main__":
    DATA_DIR = 'data/EuroSAT_RGB'  
    
    loader = EuroSATDataLoader(data_dir=DATA_DIR)
    loader.load_and_preprocess()
    
    mlp = ThreeLayerMLP(input_dim=12288, hidden_dim=512, output_dim=10, act_fn='relu', l2_reg=0.001)
    
    history = train_model(mlp, loader, epochs=60, batch_size=128, initial_lr=0.05, lr_decay=0.98)

    plot_history(history)