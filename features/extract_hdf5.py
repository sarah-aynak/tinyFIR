import os
import h5py
import torch
import soundfile as sf
from bark import BarkFeatureExtractor

def extract_features(clean_path, noisy_path, out_path, extractor, hop=80, win=160):
    clean, _ = sf.read(clean_path, dtype="float32")
    noisy, _ = sf.read(noisy_path, dtype="float32")

    clean = torch.from_numpy(clean)
    noisy = torch.from_numpy(noisy)

    N = len(noisy)
    n_frames = (N - win) // hop

    feats = []

    for i in range(n_frames):
        start = i * hop
        frame = noisy[start:start+win]
        feat = extractor(frame)
        feats.append(feat)

    feats = torch.stack(feats)  # (T, 24)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("features", data=feats.numpy(), compression="gzip")
        f.create_dataset("clean", data=clean.numpy(), compression="gzip")
        f.create_dataset("noisy", data=noisy.numpy(), compression="gzip")

    print("Saved:", out_path)


if __name__ == "__main__":
    extractor = BarkFeatureExtractor()

    clean_dir = "data/new_clean_full_16k"
    noisy_dir = "data/new_noisy_full_16k"
    out_dir = "data/hdf5_full_train_16k"

    os.makedirs(out_dir, exist_ok=True)


    # Build a map: clean_base → clean_path
    clean_map = {}
    for f in os.listdir(clean_dir):
        if f.endswith(".wav"):
            base = os.path.splitext(f)[0]
            clean_map[base] = os.path.join(clean_dir, f)

    # Process every noisy file
    for noisy_file in os.listdir(noisy_dir):
        if not noisy_file.endswith(".wav"):
            continue

        noisy_path = os.path.join(noisy_dir, noisy_file)

        # Extract clean base name
        clean_base = noisy_file.split("__")[0]

        if clean_base not in clean_map:
            print("Skipping (no clean match):", noisy_file)
            continue

        clean_path = clean_map[clean_base]

        out_path = os.path.join(out_dir, noisy_file.replace(".wav", ".h5"))

        extract_features(clean_path, noisy_path, out_path, extractor)


    # clean_files = sorted(os.listdir(clean_dir))
    # noisy_files = sorted(os.listdir(noisy_dir))

    # for c, n in zip(clean_files, noisy_files):
    #     clean_path = os.path.join(clean_dir, c)
    #     noisy_path = os.path.join(noisy_dir, n)
    #     out_path = os.path.join(out_dir, c.replace(".wav", ".h5"))

    #     extract_features(clean_path, noisy_path, out_path, extractor)
