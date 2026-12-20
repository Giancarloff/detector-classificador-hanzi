
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from CNN import Net


# ---------------- CONFIGURATION ----------------

DATA_DIR = "data/cnn/100"

IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 10

LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# ---------------- TRANSFORMS ----------------

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ---------------- DATASETS ----------------

train_dataset = ImageFolder(
    root=f"{DATA_DIR}/train",
    transform=transform
)

val_dataset = ImageFolder(
    root=f"{DATA_DIR}/val",
    transform=transform
)

test_dataset = ImageFolder(
    root=f"{DATA_DIR}/test",
    transform=transform
)


# Ensure consistent class mappings
assert train_dataset.class_to_idx == val_dataset.class_to_idx
assert train_dataset.class_to_idx == test_dataset.class_to_idx

NUM_CLASSES = len(train_dataset.classes)  # automatic num_classes!

print("Classes:", train_dataset.classes)
print("Number of classes:", NUM_CLASSES)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))


# ---------------- DATA LOADERS ----------------

trainloader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=(DEVICE.type == "cuda")
)

valloader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=(DEVICE.type == "cuda")
)

testloader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=(DEVICE.type == "cuda")
)


# ---------------- MODEL ----------------

net = Net(num_classes=NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    net.parameters(),
    lr=LEARNING_RATE
)


# ---------------- EVALUATION ----------------

def evaluate(model, loader):
    model.eval()

    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    accuracy = 100 * correct / total
    avg_loss = running_loss / total

    return avg_loss, accuracy

def custom_eval(model, Batch):

    Testloader = DataLoader(
        test_dataset,
        batch_size=Batch,
        shuffle=True,
        num_workers=2,
        pin_memory=(DEVICE.type == "cuda")
    )

    model.eval()

    with torch.no_grad():

        for images, labels in Testloader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predictions = probabilities.max(dim=1)

            return (
                images.cpu(),
                labels.cpu(),
                predictions.cpu(),
                confidence.cpu()
            )


# ---------------- TRAINING ----------------
if __name__ == "__main__":
    best_val_accuracy = 0.0

    for epoch in range(EPOCHS):

        net.train()

        running_loss = 0.0

        for images, labels in trainloader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = net(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_dataset)

        val_loss, val_accuracy = evaluate(net, valloader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

        # Save best model
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save({
                "model_state_dict": net.state_dict(),
                "classes": train_dataset.classes,
                "class_to_idx": train_dataset.class_to_idx,
                "image_size": IMAGE_SIZE
            }, "best_cnn.pth")


    # ---------------- FINAL TEST ----------------

    checkpoint = torch.load(
        "best_cnn.pth",
        map_location=DEVICE,
        weights_only=True
    )

    net.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_accuracy = evaluate(net, testloader)

    print("\nFinished Training")
    print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
