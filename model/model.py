import torch
import torch.nn as nn

class WhisperDxModel(nn.Module):
    def __init__(self, num_classes=5, seq_length=500):
        super(WhisperDxModel, self).__init__()
        
        # 1D-CNN Block
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Calculate CNN output length
        cnn_out_len = seq_length // 2 // 2 // 2 // 2
        
        # LSTM Block
        self.lstm = nn.LSTM(input_size=64, hidden_size=128, num_layers=1, batch_first=True, bidirectional=False)
        
        # Classifier
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # x shape: (batch, 1, seq_length)
        x = self.cnn(x)
        
        # Prepare for LSTM: (batch, seq_len, features)
        x = x.permute(0, 2, 1)
        
        # LSTM output: (batch, seq_len, hidden_size)
        lstm_out, (hn, cn) = self.lstm(x)
        
        # Take the last hidden state
        x = lstm_out[:, -1, :]
        
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
