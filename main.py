from datasets import load_dataset, DatasetDict
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from config import DataConfig
from model import Discriminator, Generator


def main():
    ds = load_dataset(DataConfig.dataset_name)
    train_set, test_set = ds["train"], ds["test"]
    
    images, labels = [], []
    for row in train_set:
        images.append(np.array(row["image"]))
        labels.append(row["label"])
    images, labels = np.array(images), np.array(labels)
    
    # img_with_l, img_no_l, sampled_l = sample_by_label(images, labels)
        
    z = torch.rand((2, 128), dtype=torch.float32)
    gen = Generator(128)
    out = gen(z)
    print(out.shape)
        
        
    


if __name__ == "__main__":
    main()