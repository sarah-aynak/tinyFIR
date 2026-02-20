import torch
import torch.nn as nn

class TinyFIRNet(nn.Module):
    def __init__(self, n_features=24, hidden=64, n_taps=64, n_mask_bins=81):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(hidden, n_taps)
        self.fc_mask = nn.Linear(hidden, n_mask_bins)
        self.n_taps = n_taps
        self.n_mask_bins = n_mask_bins

    def forward(self, feat_seq, h_prev=None):
        out, h_next = self.gru(feat_seq, h_prev)
        taps = torch.tanh(self.fc(out))
        mask = torch.sigmoid(self.fc_mask(out))
        return taps, mask, h_next

