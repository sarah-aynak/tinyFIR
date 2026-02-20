import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from features.bark import BarkFeatureExtractor
from models.tiny_fir import TinyFIRNet
from data.voicebank_dataset import VoiceBankDataset
from train.train_fir import train_one_step
from data.hdf5_dataset import HDF5FeatureDataset
import time
from data.collate import pad_collate

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    extractor = BarkFeatureExtractor()
    model = TinyFIRNet(n_features=24, hidden=64, n_taps=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    scaler = torch.cuda.amp.GradScaler()
    dataset = HDF5FeatureDataset("data/hdf5_train_16k_chatter")

    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    #dataset.files = dataset.files[:300]
    checkpoint_path = "checkpoints/epoch_f_40.pth"
    start_epoch = 0
    if os.path.exists(checkpoint_path): 
        print(f"Loading checkpoint: {checkpoint_path}") 
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"]) 
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1

    num_epochs = 60
    for epoch in range(start_epoch, num_epochs): 
        start = time.time()
        print(f"\nEpoch {epoch+1}") 
        epoch_loss = 0.0 
        count = 0 
        for feats, noisy, clean in tqdm(dataloader, desc=f"Epoch {epoch+1}"): 
            loss = train_one_step(model, feats, noisy, clean, optimizer, device,hop=80, win=160) 
            epoch_loss += loss 
            count += 1 
        print("Epoch avg:", epoch_loss / count)
        print("Epoch time:", time.time() - start, "seconds")
        torch.save({ "epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), }, f"checkpoints/epoch_f_{epoch+1}.pth")


