# src/app.py
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# -------------------------------
# Load model
# -------------------------------
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

# -------------------------------
# Define transforms
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

LABELS = {0: "Cat 🐱", 1: "Dog 🐶"}

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Cat vs Dog Classifier 🐾", page_icon="🐶")

st.title("🐾 Cat vs Dog Image Classifier")
st.write("Upload an image to find out if it’s a cat or a dog!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_t = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_t)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        conf, pred = torch.max(probabilities, 0)

    st.markdown(f"### Prediction: **{LABELS[int(pred)]}**")
    st.markdown(f"**Confidence:** {conf.item()*100:.2f}%")
