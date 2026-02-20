import torch
#import torchaudio

class BarkFeatureExtractor:
    def __init__(self,
                 sample_rate=16000,
                 n_fft=256,
                 win=160,
                 n_bands=24,
                 power=0.3):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win = win
        self.power = power
        self.window = torch.hamming_window(win)

        # Use Mel filterbank 
        self.fb = torch.load("features/mel_fb.pt")

    def __call__(self, frame):
        x = frame * self.window.to(frame.device)
        spec = torch.fft.rfft(x, n=self.n_fft)
        mag = torch.abs(spec) ** self.power
        bark_like = torch.matmul(self.fb.to(frame.device).T, mag)
        return bark_like
