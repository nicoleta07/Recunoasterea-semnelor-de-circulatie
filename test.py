import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from model import TrafficSignCNN
from utils import load_checkpoint

def main():
    parser = argparse.ArgumentParser(description="Testare CNN pe GTSRB")
    parser.add_argument("--checkpoint", default="outputs/best_model.pth")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171),
                             (0.2672, 0.2564, 0.2629))
    ])
    test_set = datasets.GTSRB(root=args.data_dir, split="test",
                              download=True, transform=transform)
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    model = TrafficSignCNN(num_classes=43).to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(1)
            total_loss += loss.item() * images.size(0)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = 100.0 * correct / total
    print(f"Test loss: {total_loss/total:.4f}")
    print(f"Test accuracy: {accuracy:.2f}%")
    print("\nRaport de clasificare:")
    print(classification_report(all_labels, all_preds, zero_division=0))

    os.makedirs(args.output_dir, exist_ok=True)
    cm = confusion_matrix(all_labels, all_preds)
    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot(cmap="Blues", xticks_rotation="vertical", colorbar=False)
    plt.title("Matricea de confuzie - GTSRB")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

if __name__ == "__main__":
    main()
