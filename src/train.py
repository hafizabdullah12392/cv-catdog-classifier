import torch
import torch.nn as nn
from torch.optim import Adam
from torchvision import models, transforms
from tqdm import tqdm
from data_loader import create_dataloaders

# 1️⃣ Create dataloaders
train_loader, val_loader = create_dataloaders()

# 2️⃣ Load pretrained ResNet18
model = models.resnet18(pretrained=True)

# Freeze early layers (optional)
for param in model.parameters():
    param.requires_grad = False

# Replace last FC layer (2 classes: cat, dog)
model.fc = nn.Linear(model.fc.in_features, 2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 3️⃣ Define loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.fc.parameters(), lr=0.001)

# 4️⃣ Training Loop
EPOCHS = 5  # You can increase later for better accuracy

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Training Loss: {running_loss/len(train_loader):.4f}")

    # 🧪 Validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Validation Accuracy: {accuracy:.2f}%")

# 5️⃣ Save trained model
torch.save(model.state_dict(), "models/best_model.pth")
print("✅ Training complete — Model saved to models/best_model.pth")
