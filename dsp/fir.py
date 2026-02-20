# import torch

# def apply_fir_per_frame(x, taps, state):
#     n_taps = taps.shape[0]
#     buf = torch.cat([state, x])
#     y = []

#     for i in range(x.shape[0]):
#         segment = buf[i:i + n_taps]
#         y.append(torch.dot(segment, taps))

#     y = torch.stack(y)
#     new_state = buf[-(n_taps - 1):]
#     return y, new_state


import torch

def apply_fir_per_frame(x, taps, state):
    n_taps = taps.shape[0]

    # Concatenate state + new samples
    buf = torch.cat([state, x])  # shape: [n_taps-1 + hop]

    # Prepare convolution kernel: conv1d expects [out_channels, in_channels, kernel_size]
    kernel = taps.flip(0).view(1, 1, -1)  # flip for causal FIR

    # Run convolution on GPU (or CPU if that's where tensors are)
    y = torch.nn.functional.conv1d(
        buf.view(1, 1, -1),  # [batch=1, channels=1, time]
        kernel,
        padding=0
    )

    # y shape: [1, 1, output_len]
    y = y.squeeze()  # [output_len]

    # Keep last n_taps-1 samples as new state
    new_state = buf[-(n_taps - 1):]

    return y, new_state
