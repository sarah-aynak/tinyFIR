
# import torch
# import torch.nn as nn


# # -----------------------------
# # Custom GRU cell
# # -----------------------------
# class CustomGRUCell(nn.Module):
#     def __init__(self, input_size, hidden_size):
#         super().__init__()
#         self.W_ih = nn.Linear(input_size, 3 * hidden_size, bias=True)
#         self.W_hh = nn.Linear(hidden_size, 3 * hidden_size, bias=True)

#     def forward(self, x, h_prev):
#         gates = self.W_ih(x) + self.W_hh(h_prev)
#         z, r, n = gates.chunk(3, dim=-1)
#         z = torch.sigmoid(z)
#         r = torch.sigmoid(r)
#         n = torch.tanh(n)
#         h = (1 - z) * h_prev + z * n
#         return h


# # -----------------------------
# # Custom GRU wrapper
# # -----------------------------
# class CustomGRU(nn.Module):
#     def __init__(self, input_size, hidden_size):
#         super().__init__()
#         self.hidden_size = hidden_size
#         self.cell = CustomGRUCell(input_size, hidden_size)

#     def forward(self, x, h0=None):
#         batch, time, _ = x.shape

#         if h0 is None:
#             h = x.new_zeros(batch, self.hidden_size)
#         else:
#             h = h0[0]

#         outputs = []
#         for t in range(time):
#             h = self.cell(x[:, t, :], h)
#             outputs.append(h.unsqueeze(1))

#         y = torch.cat(outputs, dim=1)
#         h_n = h.unsqueeze(0)
#         return y, h_n


# # -----------------------------
# # Your TinyFIRNet with CustomGRU
# # -----------------------------
# class TinyFIRNet_CustomGRU(nn.Module):
#     def __init__(self, n_features=24, hidden=64, n_taps=64, n_mask_bins=81):
#         super().__init__()
#         self.gru = CustomGRU(n_features, hidden)

#         self.fc = nn.Linear(hidden, n_taps)
#         self.fc_mask = nn.Linear(hidden, n_mask_bins)

#     def forward(self, feat_seq, h_prev=None):
#         out, h_next = self.gru(feat_seq, h_prev)
#         taps = torch.tanh(self.fc(out))
#         mask = torch.sigmoid(self.fc_mask(out))
#         return taps, mask, h_next


# def copy_gru_weights_to_custom(gru, custom):
#     with torch.no_grad():
#         custom.cell.W_ih.weight.copy_(gru.weight_ih_l0)
#         custom.cell.W_hh.weight.copy_(gru.weight_hh_l0)
#         custom.cell.W_ih.bias.copy_(gru.bias_ih_l0)
#         custom.cell.W_hh.bias.copy_(gru.bias_hh_l0)
