# %%
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datacleaner import EBWFDataset
from modelo import EBWFNet

# %%
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

data_root = "Data_DISTRIBUTE"

# all_ids = [
#     1,
#     2,
#     3,
#     4,
#     5,
#     6,
#     7,
#     8,
#     10,
#     11,
#     13,
#     14,
#     15,
#     16,
#     17,
#     19,
#     22,
#     24,
#     25,
#     26,
#     27,
#     28,
#     29,
#     30,
#     31,
#     32,
#     33,
#     34,
#     35,
# ]

all_ids = [1]
# valid_ids = [4, 17, 35]
valid_ids = [4]
train_ids = [x for x in all_ids if x not in valid_ids]

train_ds = EBWFDataset(data_root, train_ids)
valid_ds = EBWFDataset(data_root, valid_ids)

train_loader = DataLoader(
    train_ds,
    batch_size=64,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
)

valid_loader = DataLoader(
    valid_ds,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
)

model = EBWFNet().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=5e-3,
    weight_decay=1e-4,
)

loss_fn = torch.nn.MSELoss()

epochs = 3

# %%
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} train")
    for x, y in pbar:
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)

        optimizer.zero_grad()

        pred = model(x)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * x.size(0)
        pbar.set_postfix(loss=loss.item())

    train_loss /= len(train_ds)

    model.eval()
    valid_loss = 0.0

    # %%
    with torch.no_grad():
        for x, y in tqdm(valid_loader, desc=f"Epoch {epoch} valid"):
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)

            pred = model(x)
            loss = loss_fn(pred, y)

            valid_loss += loss.item() * x.size(0)

    valid_loss /= len(valid_ds)

    print(f"Epoch {epoch}: train={train_loss:.6f}, valid={valid_loss:.6f}")

    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_loss": train_loss,
            "valid_loss": valid_loss,
        },
        f"ebwfnet_epoch_{epoch}.pt",
    )
