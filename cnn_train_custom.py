import os
import re
import copy

from PIL import Image

import torch
import torch.nn as nn

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from torchvision import transforms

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
    
# DATALOADERS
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

model = CustomCNN()

model = model.to(
    DEVICE
)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# TRAINING
best_mae = float("inf")

best_weights = None

patience_counter = 0

for epoch in range(EPOCHS):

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

    # VALIDATION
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

            predicted.extend(
                outputs.cpu()
                .numpy()
                .flatten()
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
    "custom_cnn_best.pth"
)

print(
    "\n================================="
)

print(
    "Best Validation MAE:",
    round(best_mae,4)
)

print(
    "Model Saved: custom_cnn_best.pth"
)