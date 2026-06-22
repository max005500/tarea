# %%
import matplotlib.pyplot as plt
import torch
%matplotlib qt
shard_path = "TORE_Shards/train/shard_000000.pt"

sample_idx = 0  # muestra dentro del shard
sample_idx = 0  # muestra dentro del shard
channel = 0  # canal TORE a visualizar: 0-7

d = torch.load(shard_path, map_location="cpu")

X = d["x"]  # [N, 10, 50, 50]
Y = d["y"]  # [N, 2]
meta = d.get("meta", None)

x = X[sample_idx].float()  # [10, 50, 50]
y = Y[sample_idx].float()  # [2]
img = x[channel].numpy()

center_x = 25
center_y = 25

target_x = y[0].item()
target_y = y[1].item()

plt.figure(figsize=(6, 6))
plt.imshow(img, cmap="gray", origin="lower")
plt.colorbar(label="TORE value")

# Centro geométrico de la subapertura
plt.scatter(
    center_x,
    center_y,
    c="red",
    marker="+",
    s=150,
    linewidths=2,
    label="Centro subapertura",
)

# Target del spot
# plt.scatter(
#     target_x,
#     target_y,
#     c="red",
#     marker="x",
#     s=100,
#     linewidths=2,
#     label="Target Y original",
# )

# plt.scatter(
#     target_x+25,
#     target_y+25,
#     c="yellow",
#     marker="*",
#     s=100,
#     linewidths=2,
#     label="Target Y corregido",
# )

plt.title(f"TORE subapertura")
plt.xlabel("x pixel")
plt.ylabel("y pixel")
plt.legend()
plt.grid(alpha=0.3)

if meta is not None:
    dataset_id = int(meta["dataset_id"][sample_idx])
    subaperture = int(meta["subaperture"][sample_idx])
    frame = int(meta["frame"][sample_idx])

    print("dataset:", dataset_id)
    print("subaperture:", subaperture)
    print("frame:", frame)

print("X sample shape:", x.shape)
print("Y centered:", y.tolist())
print("center pixel:", (center_x, center_y))
print("target pixel:", (target_x, target_y))

plt.tight_layout()
plt.show()
