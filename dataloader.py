import os
import cv2
import numpy as np

class EuroSATDataLoader:
    def __init__(self, data_dir='data/EuroSAT_RGB', target_size=(64, 64)):
        """
        初始化数据加载器。
        
        args:
        data_dir (str): EuroSAT_RGB 数据集文件夹的路径。
        target_size (tuple): 图像缩放尺寸，EuroSAT 默认为 64x64。
        """
        self.data_dir = data_dir
        self.target_size = target_size
        self.classes = sorted(os.listdir(data_dir))
        self.num_classes = len(self.classes)
        
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.X = None
        self.y = None

    def load_and_preprocess(self):
        """
        读取所有图像，展平为一维向量，并进行归一化。
        """
        print(f"正在从 {self.data_dir} 加载数据...")
        images = []
        labels = []
        
        for cls_name in self.classes:
            cls_dir = os.path.join(self.data_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
                
            for img_name in os.listdir(cls_dir):
                img_path = os.path.join(cls_dir, img_name)

                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                #(64, 64, 3) -> (12288,)
                img_flatten = img.flatten()
                
                images.append(img_flatten)
                labels.append(self.class_to_idx[cls_name])
                
        #归一化
        self.X = np.array(images, dtype=np.float32) / 255.0
        self.y = np.array(labels, dtype=np.int32)
        print(f"数据加载完成！共加载 {len(self.X)} 张图像，特征维度为 {self.X.shape[1]}。包含 10 个类别。")

    def split_data(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
        """
        将数据集按类别分层划分（Stratified Split）为训练集、验证集和测试集。
        确保每个类别在各个划分中的比例保持一致。
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "划分比例之和必须为1"
        
        np.random.seed(seed)
        
        train_idx = []
        val_idx = []
        test_idx = []
        
        # 遍历每一个类别，针对每个类别单独进行按比例划分
        for c in range(self.num_classes):
            c_indices = np.where(self.y == c)[0]
            np.random.shuffle(c_indices)
            
            num_c_samples = len(c_indices)
            train_end = int(train_ratio * num_c_samples)
            val_end = int((train_ratio + val_ratio) * num_c_samples)
            
            train_idx.extend(c_indices[:train_end])
            val_idx.extend(c_indices[train_end:val_end])
            test_idx.extend(c_indices[val_end:])
            
        train_idx = np.array(train_idx)
        val_idx = np.array(val_idx)
        test_idx = np.array(test_idx)
        
        np.random.shuffle(train_idx)
        np.random.shuffle(val_idx)
        np.random.shuffle(test_idx)
        
        self.train_data = (self.X[train_idx], self.y[train_idx])
        self.val_data = (self.X[val_idx], self.y[val_idx])
        self.test_data = (self.X[test_idx], self.y[test_idx])
        
        print(f"分层划分完成: 训练集 {len(train_idx)} 样本, 验证集 {len(val_idx)} 样本, 测试集 {len(test_idx)} 样本。")
        return self.train_data, self.val_data, self.test_data

    def get_batches(self, X, y, batch_size, shuffle=True):
        """
        生成器：为 SGD 优化器提供批次数据 。
        """
        num_samples = X.shape[0]
        indices = np.arange(num_samples)
        
        if shuffle:
            np.random.shuffle(indices)
            
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_idx = indices[start_idx:end_idx]
            yield X[batch_idx], y[batch_idx]
