import torch
import torch.nn as nn

class BiLSTMModel(nn.Module):
    def __init__(self, input_size=384):   # 🔥 FIX HERE
        super(BiLSTMModel, self).__init__()

        self.lstm = nn.LSTM(input_size, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return self.sigmoid(x)