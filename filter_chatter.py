import os

src = "data/hdf5_full_train_16k"
dst = "data/hdf5_train_16k_chatter"

os.makedirs(dst, exist_ok=True)

for f in os.listdir(src):
    if "CoffeeShopCafeteria" in f:
        os.rename(os.path.join(src, f), os.path.join(dst, f))
