import os
import re
import copy
import numpy as np

from PIL import Image

import torch
import torch.nn as nn

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from torchvision import transforms
from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

IMAGE_FOLDER = "hydrogel"

BATCH_SIZE = 8

EPOCHS = 50

LEARNING_RATE = 1e-4

PATIENCE = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", DEVICE)


image_paths = []
labels = []

for file in os.listdir(IMAGE_FOLDER):

    if not file.lower().endswith(
        (".png", ".jpg", ".jpeg")
    ):
        continue

    match = re.search(
        r"ph_(\d+\.?\d*)",
        file
    )

    if match:

        ph_value = float(
            match.group(1)
        )

        image_paths.append(
            os.path.join(
                IMAGE_FOLDER,
                file
            )
        )

        labels.append(
            ph_value
        )

print(
    "\nTotal Images:",
    len(image_paths)
)

# TRAIN / VALIDATION SPLIT

(
    train_paths,
    val_paths,
    train_labels,
    val_labels
) = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=42
)

print(
    "Train Images:",
    len(train_paths)
)

print(
    "Validation Images:",
    len(val_paths)
)

train_transform = transforms.Compose([
    transforms.Resize((224,224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),

    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

class HydrogelDataset(Dataset):

    def __init__(
        self,
        paths,
        labels,
        transform=None
    ):

        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):

        return len(
            self.paths
        )

    def __getitem__(self, idx):

        image = Image.open(
            self.paths[idx]
        ).convert("RGB")

        if self.transform:

            image = self.transform(
                image
            )

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.float32
        )

        return image, label


train_dataset = HydrogelDataset(
    train_paths,
    train_labels,
    train_transform
)

val_dataset = HydrogelDataset(
    val_paths,
    val_labels,
    val_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

model = densenet121(
    weights=DenseNet121_Weights.DEFAULT
)

num_features = model.classifier.in_features

model.classifier = nn.Linear(
    num_features,
    1
)

model = model.to(DEVICE)
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


best_mae = float("inf")

best_weights = None

patience_counter = 0

for epoch in range(EPOCHS):

    # --------------------------
    # TRAIN
    # --------------------------

    model.train()

    train_loss = 0

    for images, labels in train_loader:

        images = images.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        ).view(-1,1)

        optimizer.zero_grad()

        outputs = model(
            images
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    # --------------------------
    # VALIDATION
    # --------------------------

    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(
                DEVICE
            )

            outputs = model(
                images
            )

            preds = outputs.cpu().numpy()

            predicted.extend(
                preds.flatten()
            )

            actual.extend(
                labels.numpy()
            )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    print(
        f"Epoch {epoch+1:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val MAE: {mae:.4f}"
    )

    if mae < best_mae:

        best_mae = mae

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        patience_counter = 0

        print(
            "  --> Best Model Saved"
        )

    else:

        patience_counter += 1

    # EARLY STOPPING

    if patience_counter >= PATIENCE:

        print(
            "\nEarly Stopping Triggered!"
        )

        break

model.load_state_dict(
    best_weights
)

torch.save(
    model.state_dict(),
    "densenet121_best.pth"
)
print(
    "\n================================="
)

print(
    "Best Validation MAE:",
    round(best_mae,4)
)
print(
    "Model Saved: densenet121_best.pth"
)
    