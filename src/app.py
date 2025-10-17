# src/app.py
import io
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

app = FastAPI(title="Cat vs Dog Classifier API")

# ---- Load model ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
model.to(device)
model.eval()

# ---- Image preprocessing (same as training) ----
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

LABELS = {0: "Cat 🐱", 1: "Dog 🐶"}

@app.get("/")
def home():
    return {"message": "Welcome to the Cat vs Dog Classifier API 🐾"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_t = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_t)
            _, pred = torch.max(outputs, 1)
            label = LABELS[int(pred.item())]

        return JSONResponse({"filename": file.filename, "prediction": label})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
