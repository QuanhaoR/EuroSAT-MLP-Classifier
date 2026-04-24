import os
import json
import itertools
from dataloader import EuroSATDataLoader
from model import ThreeLayerMLP
from train import train_model

def grid_search(dataloader, param_grid, epochs=15, batch_size=128):
    """
    执行网格搜索寻找最优超参数组合
    """
    hidden_dims = param_grid.get('hidden_dim', [128, 256])
    learning_rates = param_grid.get('initial_lr', [0.01, 0.05])
    l2_regs = param_grid.get('l2_reg', [0.0, 0.001])
    
    combinations = list(itertools.product(hidden_dims, learning_rates, l2_regs))
    total_trials = len(combinations)
    
    print(f"开始超参数网格搜索，共 {total_trials} 组组合...")
    
    results = []
    global_best_acc = 0.0
    global_best_params = None
    
    for i, (hidden, lr, l2) in enumerate(combinations):
        print(f"\n[{i+1}/{total_trials}] 正在测试组合: 隐藏层={hidden}, 学习率={lr}, L2正则化={l2}")

        model = ThreeLayerMLP(
            input_dim=12288, 
            hidden_dim=hidden, 
            output_dim=10, 
            act_fn='relu', # 默认使用 relu 进行搜索
            l2_reg=l2
        )
        
        temp_save_dir = 'weights/temp_search'
        
        history = train_model(
            model=model, 
            dataloader=dataloader, 
            epochs=epochs, 
            batch_size=batch_size, 
            initial_lr=lr, 
            lr_decay=0.98,
            save_dir=temp_save_dir
        )
        
        best_acc = max(history['val_acc'])
        
        trial_result = {
            'hidden_dim': hidden,
            'initial_lr': lr,
            'l2_reg': l2,
            'best_val_acc': float(best_acc)
        }
        results.append(trial_result)
        
        if best_acc > global_best_acc:
            global_best_acc = best_acc
            global_best_params = trial_result
            print(f"发现当前最优组合！准确率: {global_best_acc:.4f}")

    return results, global_best_params

if __name__ == "__main__":
    DATA_DIR = 'data/EuroSAT_RGB'
    loader = EuroSATDataLoader(data_dir=DATA_DIR)
    loader.load_and_preprocess()
    
    param_grid = {
        'hidden_dim': [128, 256, 512],
        'initial_lr': [0.001, 0.005, 0.01, 0.05, 0.1],
        'l2_reg': [0.0, 0.001, 0.005 , 0.01]
    }
    
    results, best_params = grid_search(loader, param_grid, epochs=15, batch_size=128)
    
    print("\n================ 搜索完成 ================")
    print("全局最优超参数组合:")
    print(json.dumps(best_params, indent=4))
    
    results_sorted = sorted(results, key=lambda x: x['best_val_acc'], reverse=True)
    
    with open('search_results.json', 'w') as f:
        json.dump(results_sorted, f, indent=4)
    print("所有组合的测试结果已保存至: search_results.json")