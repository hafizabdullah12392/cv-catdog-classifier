import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import torch
from sklearn.model_selection import train_test_split


class CatDogDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert("RGB")

        label = self.labels[idx]  # 0 = cat, 1 = dog
        if self.transform:
            image = self.transform(image)

        return image, label


def create_dataloaders(data_dir="data/raw/", batch_size=32, test_size=0.2):
    cat_dir = os.path.join(data_dir, "cats")
    dog_dir = os.path.join(data_dir, "dogs")

    cat_images = [os.path.join(cat_dir, img) for img in os.listdir(cat_dir)]
    dog_images = [os.path.join(dog_dir, img) for img in os.listdir(dog_dir)]

    file_paths = cat_images + dog_images
    labels = [0] * len(cat_images) + [1] * len(dog_images)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        file_paths, labels, test_size=test_size, stratify=labels, random_state=42
    )

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = CatDogDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = CatDogDataset(val_paths, val_labels, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader



if __name__ == "__main__":
    train_loader, val_loader = create_dataloaders()
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    # Display one sample
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}, Labels: {labels[:5]}")
