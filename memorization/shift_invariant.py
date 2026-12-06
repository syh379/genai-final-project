import torch

def to_float(x):
    # we need to change the image to a float tensor
    x = torch.as_tensor(x).float() / 255.0
    return x.permute(0, 3, 1, 2)


def flips(x):
    # original, left - right, top - bottom, both
    return [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]

def center_crop(x, s = 2):
    H, W = x.shape[-2:]
    return x[..., s:H - s, s:W - s]

def shifted_crops(x, s = 2):
    H, W = x.shape[-2:]
    crops = []
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            crops.append(x[..., s + dy:H - s + dy, s + dx:W - s + dx])
    return torch.stack(crops, dim=1)


def all_versions(x, s=2):
    return torch.cat([shifted_crops(f, s) for f in flips(x)], dim=1)


def min_distances(gen, train, s=2, batch=50, device="cuda"):
    t = center_crop(train, s).flatten(1).to(device)      
    t_sq = (t ** 2).sum(1)                               

    dists, bests = [], []
    for i in range(0, len(gen), batch):
        g = gen[i:i + batch].to(device)
        v = all_versions(g, s).flatten(2)               
        B, V, D = v.shape
        v = v.reshape(B * V, D)                         

        v_sq = (v ** 2).sum(1, keepdim=True)            
        d2 = v_sq + t_sq - 2 * (v @ t.T)               
        d2 = d2.clamp(min=0).reshape(B, V, -1)          

        d2_min, idx = d2.min(dim=1)                      
        dists.append(d2_min.sqrt().cpu())
        bests.append(idx.cpu())

    return torch.cat(dists), torch.cat(bests)


def memorization_ratio(dist, thresh=1/3, eps=1e-8):

    top2, idx = torch.topk(dist, k=2, dim=1, largest=False)   
    d1, d2 = top2[:, 0], top2[:, 1]
    r = d1 / (d2 + eps)
    flags = r < thresh
    return {
        "ratio": flags.float().mean().item(),   
        "flags": flags,                         
        "r": r,                                 
        "nn": idx[:, 0],                        
    }

FLIP_NAMES = ["none", "left-right", "up-down", "both"]

def decode_version(v, s=2):
    # version number -> (flip name, dy, dx)
    K = (2 * s + 1) ** 2            # 25 shifts per flip
    k = v % K                       # which shift inside the flip block
    return FLIP_NAMES[v // K], k // (2 * s + 1) - s, k % (2 * s + 1) - s


def apply_version(img, v, s=2):
    # img: (H, W, C) uint8 -> the lined-up (H-2s, W-2s, C) window
    flip, dy, dx = decode_version(v, s)
    if flip in ("left-right", "both"):
        img = img[:, ::-1]
    if flip in ("up-down", "both"):
        img = img[::-1, :]
    H, W = img.shape[:2]
    return img[s + dy:H - s + dy, s + dx:W - s + dx]



import matplotlib.pyplot as plt

def save_new_catches(gen_u8, train_u8, plain, inv, best, path, s=2, max_n=40):
    # gen_u8, train_u8: original uint8 images (N, H, W, C)
    # plain, inv: outputs of memorization_ratio (plain L2 and shift/flip-invariant)
    # best: (G, T) winning version from min_distances
    new = torch.where(inv["flags"] & ~plain["flags"])[0][:max_n]
    if len(new) == 0:
        print("no new catches")
        return []

    fig, axes = plt.subplots(len(new), 3, figsize=(6, 2 * len(new)), squeeze=False)
    for row, i in enumerate(new.tolist()):
        j = inv["nn"][i].item()
        v = best[i, j].item()
        flip, dy, dx = decode_version(v, s)
        panels = [gen_u8[i], apply_version(gen_u8[i], v, s), train_u8[j]]
        titles = [f"gen {i}", f"{flip}, dy={dy}, dx={dx}", f"train {j}"]
        for ax, im, title in zip(axes[row], panels, titles):
            ax.imshow(im)
            ax.set_title(title, fontsize=7)
            ax.axis("off")
        axes[row, 0].set_ylabel(
            f"r: {plain['r'][i]:.2f} -> {inv['r'][i]:.2f}", fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {len(new)} new catches to {path}")
    return new.tolist()
