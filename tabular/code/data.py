import torch
from torch.utils.data import Dataset


class TabularDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe.values

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {"data": torch.tensor(self.data[idx], dtype=torch.float32)}
