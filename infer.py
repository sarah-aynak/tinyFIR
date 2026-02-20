import torch
import soundfile as sf
import numpy as np

from models.tiny_fir import TinyFIRNet
from features.bark import BarkFeatureExtractor
from train.train_fir import apply_fir_per_frame


def run_inference(model_path, noisy_path, out_path,
                  hop=80, win=160, device="cpu"):

    # Load model
    model = TinyFIRNet(n_features=24, hidden=64, n_taps=64, n_mask_bins=81)
    checkpoint = torch.load(model_path, map_location=device) 
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    # Load noisy audio
    noisy, sr = sf.read(noisy_path)
    assert sr == 16000, "Model expects 16 kHz audio"

    # Convert to tensor
    noisy = torch.from_numpy(noisy).float().to(device)

    # Feature extractor (same as training)
    extractor = BarkFeatureExtractor()

    # Compute Bark features frame-by-frame
    feats = []
    N = len(noisy)
    num_frames = (N - win) // hop

    for i in range(num_frames):
        start = i * hop
        frame = noisy[start:start+win]      # torch.Tensor

        feat = extractor(frame)             # pass tensor directly
        feats.append(feat.cpu().float())

    feats = torch.stack(feats).to(device)   # (T, 24)

    # Predict FIR taps
    with torch.no_grad():
        taps,mask, _ = model(feats.unsqueeze(0))  # (1, T, n_taps)
        taps = taps.squeeze(0) 
        mask = mask.squeeze(0)             # (T, n_taps)

    # Apply FIR frame-by-frame
    fir_state = torch.zeros(model.n_taps - 1, device=device)
    out_frames = []

    for i in range(num_frames):
        start = i * hop
        x_frame = noisy[start:start+hop]     # hop-sized frame

        y_frame, fir_state = apply_fir_per_frame(
            x_frame,
            taps[i],
            fir_state
        )

        out_frames.append(y_frame.cpu())

    

    # # Concatenate output
    # enhanced = torch.cat(out_frames).numpy()

    # # Save enhanced audio
    # sf.write(out_path, enhanced, sr)
    # print(f"Saved enhanced audio to {out_path}")
    # Concatenate FIR output 
    y_fir = torch.cat(out_frames) # (L,) 
    # Apply mask in STFT domain
    Y = torch.stft( y_fir, n_fft=win, hop_length=hop, win_length=win, return_complex=True ) # (freq, time) 
    M = mask.transpose(0, 1) # (freq, time) 
    # Align time frames 
    min_T = min(Y.shape[1], M.shape[1]) 
    Y = Y[:, :min_T] 
    M = M[:, :min_T] 
    # Apply mask 
    Y_hat = Y * M 
    # Inverse STFT 
    enhanced = torch.istft( Y_hat, n_fft=win, hop_length=hop, win_length=win, length=y_fir.shape[0] ).cpu().numpy()

    # Save enhanced audio 
    sf.write(out_path, enhanced, sr) 
    print(f"Saved enhanced audio to {out_path}")

# Example call
run_inference(
    model_path="checkpoints/epoch_f_60.pth",
    noisy_path="data/mix_3db.wav",
    out_path="data/DRmix_f60.wav",
    device="cpu"
)
