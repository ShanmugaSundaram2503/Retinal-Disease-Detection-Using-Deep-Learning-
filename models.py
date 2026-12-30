"""Custom CNN and transfer-learning models."""
from torch import nn
from torchvision import models


class CustomCNN(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        layers, channels = [], 3
        for out in (32, 64, 128, 256):
            layers += [nn.Conv2d(channels, out, 3, padding=1),
                       nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 128),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 4))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, mode="finetune", pretrained=True, dropout=0.4):
    """mode: 'feature' trains the new head; 'finetune' also trains top layers."""
    if name == "custom":
        return CustomCNN(dropout)
    model = getattr(models, name)(weights="DEFAULT" if pretrained else None)
    if pretrained:
        model.requires_grad_(False)
        if mode == "finetune":
            top = model.layer4 if name == "resnet18" else model.features[
                {"vgg16": 24, "mobilenet_v2": 14, "densenet121": 8}[name]:]
            top.requires_grad_(True)
    if name == "resnet18":
        model.fc = nn.Sequential(nn.Dropout(dropout),
                                 nn.Linear(model.fc.in_features, 4))
    elif name == "densenet121":
        model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.classifier.in_features, 4))
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 4)
    return model


def target_layer(model, name):
    """Last convolutional block, used by Grad-CAM."""
    return model.layer4 if name == "resnet18" else model.features
