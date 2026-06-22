# %%
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from modelo import EBWFNet
from sharded_tore_dataset import ShardedTOREDataset
%matplotlib qt

# %%
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

train_ds = ShardedTOREDataset(
    "TORE_Shards/manifest.json",
    split="train",
    shuffle=True,
)

valid_ds = ShardedTOREDataset(
    "TORE_Shards/manifest.json",
    split="valid",
    shuffle=False,
)

train_loader = DataLoader(
    train_ds,
    batch_size=256,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
)

valid_loader = DataLoader(
    valid_ds,
    batch_size=256,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
)

model = EBWFNet().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    # lr=5e-3,
    # weight_decay=1e-4,
)
# optimizer = torch.optim.SGD(
    # model.parameters(),
    # lr=1e-2,
    # momentum=0.9,
    # weight_decay=1e-4,
# )

# scheduler = torch.optim.lr_scheduler.StepLR(
    # optimizer,
    # step_size=15,
    # gamma=0.25,
# )
loss_fn = torch.nn.MSELoss()

epochs = 20
history = {
    "epoch": [],
    "train_loss": [],
    "valid_loss": [],
        }
for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    seen = 0

    for x, y in tqdm(train_loader, desc=f"Epoch {epoch} train"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True) + 25

        optimizer.zero_grad(set_to_none=True)

        pred = model(x)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()

        bs = x.shape[0]
        train_loss += loss.item() * bs
        seen += bs

    train_loss /= seen
    model.eval()
    valid_loss = 0.0
    seen = 0

    with torch.no_grad():
        for x, y in tqdm(valid_loader, desc=f"Epoch {epoch} valid"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True) + 25

            pred = model(x)
            loss = loss_fn(pred, y)

            bs = x.shape[0]
            valid_loss += loss.item() * bs
            seen += bs

    valid_loss /= seen
    history["epoch"].append(epoch)
    history["train_loss"].append(train_loss)
    history["valid_loss"].append(valid_loss)
    print(f"Epoch {epoch}: train={train_loss:.6f}, valid={valid_loss:.6f}")
    # scheduler.step()
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            # "scheduler": scheduler.state_dict(),
        },
        f"ebwfnet_epoch_{epoch}.pt",
    )
# %%
%matplotlib qt
plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["train_loss"], marker="o", label="Train Loss")
plt.plot(history["epoch"], history["valid_loss"], marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Adam Training / Validation Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
# plt.savefig("loss_curve.png", dpi=200)
