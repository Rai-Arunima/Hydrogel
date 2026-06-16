from PIL import Image

import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.models import (
    resnet18,
    ResNet18_Weights
)
IMAGE_PATH = "./fullimages/test1.png"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# LOAD MODEL
model = resnet18(
    weights=ResNet18_Weights.DEFAULT
)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    1
)

model.load_state_dict(
    torch.load(
        "resnet18_best.pth",
        map_location=DEVICE
    )
)

model = model.to(DEVICE)
model.eval()

image = Image.open(
    IMAGE_PATH
).convert("RGB")

image = transform(
    image
)

image = image.unsqueeze(0)
image = image.to(DEVICE)
with torch.no_grad():

    prediction = model(
        image
    )

predicted_ph = prediction.item()

print(
    "\nPredicted pH:",
    round(predicted_ph, 2)
)