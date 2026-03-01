import argparse
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score
from torchvision import datasets, transforms

from .model import build_model
from .utils import set_seed, get_device


def make_loaders(data_dir: str, batch_size: int, img_size: int):
    # Chest X-ray are grayscale, but we will convert to 3 channels for ResNet
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(root=f"{data_dir}/train", transform=train_tf)
    val_ds   = datasets.ImageFolder(root=f"{data_dir}/val",   transform=eval_tf)
    test_ds  = datasets.ImageFolder(root=f"{data_dir}/test",  transform=eval_tf)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader   = torch.utils.data.DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)

    # ImageFolder maps classes alphabetically. Usually: ['NORMAL','PNEUMONIA']
    class_to_idx = train_ds.class_to_idx
    return train_loader, val_loader, test_loader, class_to_idx


@torch.no_grad()
def eval_auc_acc(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).float()
        logits = model(x).squeeze(1)          # [N]
        probs = torch.sigmoid(logits)         # [N]
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)

    # AUC requires both classes present; if not, handle safely
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) == 2 else float("nan")
    preds = (probs >= 0.5).astype(np.int32)
    acc = accuracy_score(labels.astype(np.int32), preds)
    return auc, acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True, help="Path to chest_xray folder")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    set_seed(args.seed)
    force_cpu = (args.device == "cpu")
    device = get_device(force_cpu=force_cpu)
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, class_to_idx = make_loaders(
        args.data_dir, args.batch_size, args.img_size
    )
    print("class_to_idx:", class_to_idx)

    model = build_model(pretrained=True).to(device)

    # Binary classification
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_auc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        running = 0.0

        for x, y in pbar:
            x = x.to(device)
            y = y.to(device).float()  # [N]
            logits = model(x).squeeze(1)  # [N]

            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running += loss.item()
            pbar.set_postfix(loss=running / max(1, len(pbar)))

        val_auc, val_acc = eval_auc_acc(model, val_loader, device)
        print(f"Epoch {epoch}: val AUC={val_auc:.4f} val ACC={val_acc:.4f}")

        if np.isfinite(val_auc) and val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), "best_model.pt")
            print("Saved best_model.pt")

    test_auc, test_acc = eval_auc_acc(model, test_loader, device)
    print(f"Test: AUC={test_auc:.4f} ACC={test_acc:.4f}")
    print("Done.")


if __name__ == "__main__":
    main()