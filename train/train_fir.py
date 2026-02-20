import torch
from dsp.fir import apply_fir_per_frame
from train.losses import total_loss
from torch.cuda.amp import autocast, GradScaler 

scaler = GradScaler()


def train_one_step(model, feats, noisy, clean, optimizer, device,
                   hop=80, win=160):

    model.train()

    # Remove batch dimension from DataLoader
    feats = feats.squeeze(0).to(device)    # (T, 24)
    noisy = noisy.squeeze(0).to(device)    # (N,)
    clean = clean.squeeze(0).to(device)    # (N,)

    T = feats.shape[0]
    N = noisy.shape[0]

    # Predict FIR taps for all frames at once
    taps, mask, _ = model(feats.unsqueeze(0))    # (1, T, n_taps)
    taps = taps.squeeze(0)
    mask = mask.squeeze(0)                 # (T, n_taps)

    # Apply FIR frame-by-frame
    fir_state = torch.zeros(model.n_taps - 1, device=device)
    y_pred_frames = []

    for i in range(T):
        start = i * hop
        if start + hop > N:
            break

        x_frame = noisy[start:start+hop]

        y_frame, fir_state = apply_fir_per_frame(
            x_frame,
            taps[i],
            fir_state
        )

        y_pred_frames.append(y_frame)

    if len(y_pred_frames) == 0:
        return 0.0

    y_pred = torch.cat(y_pred_frames)     # (T*hop,)
    clean_aligned = clean[:y_pred.shape[0]]


    # STFT → apply mask → iSTFT
    Y = torch.stft(y_pred, n_fft=win, hop_length=hop, win_length=win, return_complex=True)
    M = mask.transpose(0, 1)

    min_T = min(Y.shape[1], M.shape[1])
    Y = Y[:, :min_T]
    M = M[:, :min_T]

    Y_hat = Y * M

    y_pred_masked = torch.istft(
        Y_hat,
        n_fft=win,
        hop_length=hop,
        win_length=win,
        length=y_pred.shape[0]
    )

    # Ensure 1D → 2D (batch, samples) for loss 
    y_pred_masked = y_pred_masked.flatten() # (L,) 
    clean_aligned = clean_aligned[:y_pred_masked.shape[0]] # (L,)

    # Loss on masked output
    with autocast():
        loss = total_loss(
            y_pred_masked.unsqueeze(0),
            clean_aligned.unsqueeze(0)
        )


    # # Loss (AMP) 
    # with autocast(): 
    #     loss_time = torch.mean(torch.abs(y_pred - clean_aligned)) 
    #     loss_spec = spectral_loss(y_pred, clean_aligned) 
    #     loss = loss_time + 0.5 * loss_spec 
        

    # with autocast():
    #     loss = total_loss( y_pred.unsqueeze(0), clean_aligned.unsqueeze(0) )

    # Backward (AMP) 
    optimizer.zero_grad() 
    scaler.scale(loss).backward() 
    scaler.step(optimizer) 
    scaler.update()

    return loss.item()
