from PIL import Image

import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)


IMAGE_PATH = "./fullimages/test4.png"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# LOAD MODEL
model = densenet121(
    weights=DenseNet121_Weights.DEFAULT
)

num_features = model.classifier.in_features

model.classifier = nn.Linear(
    num_features,
    1
)

model.load_state_dict(
    torch.load(
        "densenet121_best.pth",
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