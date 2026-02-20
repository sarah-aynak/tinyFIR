import torch
import torch.nn.functional as F
def spectral_loss(y_pred, y_clean, n_fft=256, hop_length=128):
    S_pred = torch.stft(y_pred, n_fft=n_fft, hop_length=hop_length,
                        return_complex=True)
    S_clean = torch.stft(y_clean, n_fft=n_fft, hop_length=hop_length,
                         return_complex=True)
    return torch.mean(torch.abs(torch.abs(S_pred) - torch.abs(S_clean)))




def si_sdr_loss(pred, target, eps=1e-8):
    # pred, target: (batch, time)
    target_energy = torch.sum(target * target, dim=-1, keepdim=True)
    scale = torch.sum(pred * target, dim=-1, keepdim=True) / (target_energy + eps)
    proj = scale * target
    noise = pred - proj
    ratio = torch.sum(proj**2, dim=-1) / (torch.sum(noise**2, dim=-1) + eps)
    return -10 * torch.log10(ratio + eps).mean()


def stft_mag(x, n_fft, hop, win):
    window = torch.hann_window(win).to(x.device)
    X = torch.stft(
        x, n_fft=n_fft, hop_length=hop, win_length=win,
        window=window, return_complex=True
    )
    return torch.abs(X)

def mrstft_loss(pred, target):
    configs = [
        (256, 64, 256),
        (512, 128, 512),
        (1024, 256, 1024),
    ]

    loss = 0.0
    for n_fft, hop, win in configs:
        P = stft_mag(pred, n_fft, hop, win)
        T = stft_mag(target, n_fft, hop, win)

        loss += F.l1_loss(P, T)

    return loss / len(configs)


def total_loss(pred, target):
    loss_sisdr = si_sdr_loss(pred, target)
    loss_mrstft = mrstft_loss(pred, target)
    return 0.5 * loss_sisdr + 0.5 * loss_mrstft
