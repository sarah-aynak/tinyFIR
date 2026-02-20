# import os
# import numpy as np
# import soundfile as sf
# from bark import BarkFeatureExtractor
# import torch


# extractor = BarkFeatureExtractor()

# in_dir = "data/new_noisy_full_16k"
# out_dir = "bark_features"
# os.makedirs(out_dir, exist_ok=True)

# for fname in os.listdir(in_dir):
#     if not fname.endswith(".wav"):
#         continue

#     wav, _ = sf.read(os.path.join(in_dir, fname), dtype="float32")

#     # Frame parameters
#     hop = 80
#     win = 160

#     feats = []
#     for i in range((len(wav) - win) // hop):
#         frame = wav[i*hop : i*hop + win]
#         frame = torch.from_numpy(frame).float()
#         feat = extractor(frame)  # (24,)
#         feats.append(feat)

#     feats = np.stack(feats, axis=1)  # (24, T)
#     feats = feats[np.newaxis, :, :]  # (1, 24, T)

#     np.save(os.path.join(out_dir, fname.replace(".wav", ".npy")), feats)
#     print("Saved:", fname)
