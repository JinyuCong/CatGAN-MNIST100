from prepare_dataset import build_dataset
from torch.utils.data import DataLoader

def train_baseline():
    labeled_train_ds, _, test_ds = build_dataset()
    labeled_loader = DataLoader(labeled_train_ds)
    