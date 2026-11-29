import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import TrafficSignCNN
from utils import set_seed, save_checkpoint, load_checkpoint, plot_history

def get_loaders(data_dir, batch_size, seed, num_workers):
    # GTSRB este descărcat automat de torchvision în data_dir.
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171),
                             (0.2672, 0.2564, 0.2629))
    ])
    full_train = datasets.GTSRB(root=data_dir, split="train",
                                download=True, transform=transform)
    test_set = datasets.GTSRB(root=data_dir, split="test",
                              download=True, transform=transform)

    val_size = int(0.15 * len(full_train))
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(
        full_train, [train_size, val_size], generator=generator
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, test_loader

def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total

def main():
    parser = argparse.ArgumentParser(description="Antrenare CNN pentru GTSRB")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--checkpoint", default="outputs/checkpoint.pth")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispozitiv: {device}")

    train_loader, val_loader, _ = get_loaders(
        args.data_dir, args.batch_size, args.seed, args.num_workers
    )
    model = TrafficSignCNN(num_classes=43).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    start_epoch = 0

    if args.resume:
        if not os.path.isfile(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint inexistent: {args.checkpoint}")
        ckpt = load_checkpoint(args.checkpoint, model, optimizer, scheduler, device)
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", best_val_loss)
        history = ckpt.get("history", history)
        print(f"Reluare de la epoca {start_epoch + 1}")

    os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoca [{epoch+1}/{args.epochs}] "
            f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.2f}% | "
            f"Val loss: {val_loss:.4f}, Val acc: {val_acc:.2f}%"
        )

        save_checkpoint(args.checkpoint, model, optimizer, scheduler, epoch,
                        best_val_loss, history, args.seed)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(os.path.join(args.output_dir, "best_model.pth"),
                            model, optimizer, scheduler, epoch,
                            best_val_loss, history, args.seed)
        plot_history(history, args.output_dir)

    print("Antrenarea s-a încheiat. Graficele sunt în:", args.output_dir)

if __name__ == "__main__":
    main()
