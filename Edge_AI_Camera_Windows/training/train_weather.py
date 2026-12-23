
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

DATA = Path("datasets/weather/Multi-class Weather Dataset")
OUT = Path("models/weather_cnn.pth")

def main():
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    ds = datasets.ImageFolder(str(DATA), transform=tf)

    print("Weather categories:", ds.classes)
    print("Total images:", len(ds))

    if len(ds.classes) != 4:
        raise ValueError(
            f"Expected 4 categories. Found {ds.classes}"
        )

    if len(ds) < 10:
        raise ValueError("Not enough images for training.")

    nv = max(1, int(0.2 * len(ds)))
    tr, va = random_split(
        ds, [len(ds) - nv, nv],
        generator=torch.Generator().manual_seed(42)
    )

    tl = DataLoader(tr, batch_size=16, shuffle=True)
    vl = DataLoader(va, batch_size=16)

    dev = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Training device:", dev)

    m = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    )
    m.classifier[1] = nn.Linear(
        m.last_channel, len(ds.classes)
    )
    m.to(dev)

    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    lossfn = nn.CrossEntropyLoss()

    for ep in range(10):
        m.train()
        total = 0

        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = lossfn(m(x), y)
            loss.backward()
            opt.step()
            total += loss.item()

        m.eval()
        good = count = 0

        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                good += (m(x).argmax(1) == y).sum().item()
                count += len(y)

        accuracy = 100 * good / count
        print(
            f"Epoch {ep+1}/10 | "
            f"Loss: {total:.3f} | "
            f"Validation accuracy: {accuracy:.2f}%"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state": m.cpu().state_dict(),
        "classes": ds.classes
    }, OUT)

    print("Weather model saved successfully:", OUT)


if __name__ == "__main__":
    main()
