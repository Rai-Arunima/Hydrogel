from PIL import Image

import torch
import torch.nn as nn

from torchvision import transforms
IMAGE_PATH = "./fullimages/test4.png"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# IMAGE TRANSFORM
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# CUSTOM CNN
class CustomCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3,
                16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        self.regressor = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                64 * 28 * 28,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                128,
                1
            )
        )

    def forward(
        self,
        x
    ):

        x = self.features(x)

        x = self.regressor(x)

        return x

# LOAD MODEL
model = CustomCNN()

model.load_state_dict(
    torch.load(
        "custom_cnn_best.pth",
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