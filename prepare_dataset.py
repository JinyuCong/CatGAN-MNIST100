import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, DatasetDict
import numpy as np

from config import DataConfig

cfg = DataConfig()

class Mnist100Dataset(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor|None = None):
        super().__init__()
        self.images = images
        self.labels = labels
        
    def __len__(self):
        return self.images.size(0)
    
    def __getitem__(self, index):
        if self.labels is None:
            return {"image": self.images[index]}
        else:
            return {"image": self.images[index], "label": self.labels[index]}
    
    
def sample_by_label(images: np.ndarray, labels: np.ndarray, 
                    num_classes: int = cfg.num_classes, n_per_class: int = cfg.n_per_class, 
                    seed: int = cfg.sampling_seed) -> tuple[np.ndarray, ...]:
    """对数据的每一类随机采样，采样到的数据为有标签的，这个类其余的数据为无标签

    Args:
        images (np.ndarray): 已经转为 numpy array 的图片矩阵
        labels (np.ndarray): 转为 numpy array 的图片类别标签
        num_classes (int, optional): 类别数 Defaults to 10.
        n_per_class (int, optional): 每类采样数 Defaults to 10.
        seed (int, optional): 随机种子 Defaults to 0.

    Returns:
        tuple[np.ndarray, ...]: 有标签的图片，有标签图片的标签, 没有标签的图片
    """
    _, w, h = images.shape
    
    img_with_l, img_no_l  = np.empty((0, w, h)), np.empty((0, w, h))
    sampled_l = []
    rng = np.random.default_rng(seed=seed)
    for k in range(num_classes):
        cls_mask = (labels == k)  # 每一个类的掩码
        cls_img = images[cls_mask, ...]  # 这个类的图片
        chosen_idx = rng.choice(cls_img.shape[0], size=n_per_class, replace=False)  # 这类选中的图片下标
        chosen_mask = np.isin(np.arange(cls_img.shape[0]), chosen_idx)  # 将选中的下标转为掩码
        
        img_with_l = np.concatenate([img_with_l, cls_img[chosen_mask, ...]], axis=0)  # 有标签添加选中图片
        img_no_l = np.concatenate([img_no_l, cls_img[~chosen_mask, ...]], axis=0)  # 无标签添加未选中图片
        sampled_l += [k] * n_per_class  # 添加标签
    sampled_l = np.array(sampled_l)
    
    return img_with_l, sampled_l, img_no_l


def build_dataset() -> tuple[Mnist100Dataset, ...]:
    """构建数据集：有标签的100个训练集，无标签训练集，有标签测试集

    Returns:
        tuple[Mnist100Dataset, ...]: 有标签的100个训练集，无标签训练集，有标签测试集
    """
    raw_ds = load_dataset(cfg.dataset_name)
    train_set, test_set = raw_ds["train"], raw_ds["test"]
    
    train_images = np.array([np.array(row["image"]) for row in train_set])  # (60000, 28, 28)
    train_labels = np.array([row["label"] for row in train_set])  # (60000,)
    
    test_images = np.array([np.array(row["image"]) for row in test_set])  # (10000, 28, 28)
    test_labels = np.array([row["label"] for row in test_set])  # (10000,)
    
    # 给训练集采样100个有标签数据，剩下的为无标签
    labeled_img, labels, unlabeled_img = sample_by_label(train_images, train_labels)
    
    labeled_img = torch.tensor(labeled_img, dtype=torch.float32).unsqueeze(1)
    labels = torch.tensor(labels, dtype=torch.int64)
    unlabeled_img = torch.tensor(unlabeled_img, dtype=torch.float32).unsqueeze(1)
    test_images = torch.tensor(test_images, dtype=torch.float32).unsqueeze(1)
    test_labels = torch.tensor(test_labels, dtype=torch.int64)
    
    assert labeled_img.size() == torch.Size([100, 1, 28, 28])
    assert labels.size() == torch.Size([100,])
    assert unlabeled_img.size() == torch.Size([59900, 1, 28, 28])
    assert test_images.size() == torch.Size([10000, 1, 28, 28])
    assert test_labels.size() == torch.Size([10000,])
    
    labeled_train_ds = Mnist100Dataset(labeled_img, labels)
    unlabeled_train_ds = Mnist100Dataset(unlabeled_img)
    test_ds = Mnist100Dataset(test_images, test_labels)
    
    return labeled_train_ds, unlabeled_train_ds, test_ds
    