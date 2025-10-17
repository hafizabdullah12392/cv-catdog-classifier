# src/evaluate.py
import os
import argparse
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# ----------- Helpers -----------
VALID_EXT = (".jpg", ".jpeg", ".png")

def find_first_image_in_folder(folder):
    if not os.path.isdir(folder):
        return None
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith(VALID_EXT):
            return os.path.join(folder, fname)
    return None

# ----------- Setup paths -----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
CAT_DIR = os.path.join(DATA_RAW, "cats")
DOG_DIR = os.path.join(DATA_RAW, "dogs")

# ----------- Model & transforms (match training) -----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# build model architecture and load weights
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

LABELS = {0: "Cat 🐱", 1: "Dog 🐶"}

# ----------- Prediction function -----------
def predict_image(image_path):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise RuntimeError(f"Unable to open image {image_path}: {e}")

    img_t = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_t)
        _, pred = torch.max(outputs, 1)
    return LABELS[int(pred.item())]

# ----------- CLI -----------
def main():
    parser = argparse.ArgumentParser(description="Evaluate cat/dog model")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image to predict. If omitted, a sample from data/raw will be picked.")
    args = parser.parse_args()

    if args.image:
        img_path = args.image
    else:
        # try common locations (support both layouts)
        img_path = find_first_image_in_folder(CAT_DIR)
        if img_path is None:
            img_path = find_first_image_in_folder(DOG_DIR)
        if img_path is None:
            # last resort: try a nested test_set folder (in case dataset structure differs)
            nested_cat = os.path.join(DATA_RAW, "test_set", "cats")
            nested_dog = os.path.join(DATA_RAW, "test_set", "dogs")
            img_path = find_first_image_in_folder(nested_cat) or find_first_image_in_folder(nested_dog)

    if img_path is None:
        print("No test image found. Place an image in data/raw/cats or data/raw/dogs, or pass --image <path>.")
        return

    print(f"Using image: {img_path}")
    label = predict_image(img_path)
    print(f"Prediction: {label}")

if __name__ == "__main__":
    main()
