"""Neural-network classes shared by all thesis experiments."""

import torch
import torch.nn as nn
from torch.utils.data import Dataset


class MosquitoDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float)
        self.y = torch.tensor(y, dtype=torch.float)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

    def __len__(self):
        return len(self.X)


class NeuralNet(nn.Module):

    def __init__(self, num_features, num_classes=1):
        super(NeuralNet, self).__init__()

        self.layer_1 = nn.Linear(num_features, 512)
        self.layer_2 = nn.Linear(512, 512)
        self.layer_3 = nn.Linear(512, 256)
        self.layer_out = nn.Linear(256, num_classes)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)
        self.batchnorm_1 = nn.BatchNorm1d(512)
        self.batchnorm_2 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = self.layer_1(x)
        x = self.batchnorm_1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer_2(x)
        x = self.batchnorm_1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer_3(x)
        x = self.batchnorm_2(x)
        x = self.relu(x)
        x = self.dropout(x)

        return self.layer_out(x)
