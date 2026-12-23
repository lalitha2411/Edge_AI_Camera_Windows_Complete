
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class WeatherCNN(nn.Module):

    def __init__(self, n=4):
        super().__init__()

        self.net = models.mobilenet_v2(weights=None)

        self.net.classifier[1] = nn.Linear(
            self.net.last_channel, n
        )

    def forward(self, x):
        return self.net(x)


class WeatherClassifier:

    def __init__(self, path="models/weather_cnn.pth"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = None

        self.classes = [
            "Cloudy",
            "Rain",
            "Shine",
            "Sunrise"
        ]

        model_path = Path(path)

        if model_path.exists():

            ckpt = torch.load(
                model_path,
                map_location=self.device,
                weights_only=True
            )

            self.classes = ckpt["classes"]

            self.model = WeatherCNN(
                n=len(self.classes)
            )

            # Load saved MobileNetV2 weights
            self.model.net.load_state_dict(
                ckpt["model_state"]
            )

            self.model.to(self.device)
            self.model.eval()

            print("Weather model loaded successfully!")

        else:
            print("Weather model file not found:", model_path)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    @property
    def is_ready(self):
        return self.model is not None

    def predict(self, image):

        if self.model is None:
            return None, None

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        image = image.convert("RGB")

        x = self.transform(image)
        x = x.unsqueeze(0).to(self.device)

        with torch.no_grad():

            predictions = torch.softmax(
                self.model(x), dim=1
            )[0]

            score, index = torch.max(
                predictions, dim=0
            )

        label = self.classes[index.item()]
        confidence = float(score.item() * 100)

        return label, confidence

