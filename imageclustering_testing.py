
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import joblib

from pathlib import Path
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# FOLDER PATHS
# =====================================

base_folder = Path(__file__).resolve().parent

image_folder = base_folder / "photos_no_class"

model_folder = base_folder / "model"

# =====================================
# CHECK REQUIRED FILES
# =====================================

required_files = [
    "random_forest_model.pkl",
    "label_encoder.pkl",
    "category_names.pkl"
]

for file in required_files:

    if not (model_folder / file).exists():

        raise FileNotFoundError(
            f"Missing {file}. Run imageclustering.py first."
        )

# =====================================
# FIND IMAGES
# =====================================

image_extensions = [
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
]

image_paths = sorted([
    path for path in image_folder.iterdir()
    if path.is_file() and path.suffix.lower() in image_extensions
])

if len(image_paths) == 0:

    raise ValueError("No images found in photos_no_class.")

print("\nTotal Images Found:", len(image_paths))

# =====================================
# DEVICE
# =====================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\nUsing Device:", device)

# =====================================
# LOAD SAVED MODELS
# =====================================

print("\nLoading saved models...")

random_forest = joblib.load(
    model_folder / "random_forest_model.pkl"
)

label_encoder = joblib.load(
    model_folder / "label_encoder.pkl"
)

category_names = joblib.load(
    model_folder / "category_names.pkl"
)

# =====================================
# LOAD CLIP
# =====================================

print("\nLoading CLIP model...")

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)

clip_model = CLIPModel.from_pretrained(model_name)

clip_model.to(device)

clip_model.eval()

print("Models loaded successfully.")

# =====================================
# IMAGE FEATURE EXTRACTION
# =====================================

def extract_image_features(image_path):

    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        vision_outputs = clip_model.vision_model(
            pixel_values=inputs["pixel_values"]
        )

        pooled_features = vision_outputs.pooler_output

        image_features = clip_model.visual_projection(
            pooled_features
        )

        image_features = image_features / image_features.norm(
            p=2,
            dim=-1,
            keepdim=True
        )

    return image_features.cpu().numpy()[0]


# =====================================
# LOAD CATEGORY TEXT FEATURES
# =====================================

category_text_features = joblib.load(
    model_folder / "category_text_features.pkl"
)

# =====================================
# PREDICTION
# =====================================

results = []

print("\nPredicting image categories...")

for i, image_path in enumerate(image_paths):

    try:

        features = extract_image_features(image_path)

        features_2d = features.reshape(1, -1)

        # Random Forest prediction
        prediction = random_forest.predict(
            features_2d
        )[0]

        predicted_category = label_encoder.inverse_transform(
            [prediction]
        )[0]

        probabilities = random_forest.predict_proba(
            features_2d
        )[0]

        rf_confidence = np.max(probabilities) * 100

        # CLIP category prediction
        similarities = np.dot(
            features,
            category_text_features.T
        )

        clip_index = np.argmax(similarities)

        clip_category = category_names[clip_index]

        clip_confidence = np.max(similarities) * 100

        result = (
            "Agreement"
            if predicted_category == clip_category
            else "Disagreement"
        )

        results.append({

            "Image": image_path.name,

            "CLIP Category": clip_category,

            "Random Forest Category": predicted_category,

            "CLIP Confidence (%)": round(clip_confidence, 2),

            "Random Forest Confidence (%)": round(rf_confidence, 2),

            "Result": result

        })

        print("\nImage:", image_path.name)

        print("CLIP Category:", clip_category)

        print("Random Forest Category:", predicted_category)

        print("Result:", result)

    except Exception as e:

        print("\nError processing:", image_path.name)

        print("Reason:", e)


# =====================================
# SAVE PREDICTIONS
# =====================================

if len(results) == 0:

    raise ValueError("No images were successfully processed.")

df = pd.DataFrame(results)

df.to_csv(
    base_folder / "testing_prediction.csv",
    index=False
)

print("\nPrediction CSV saved successfully.")

# =====================================
# AGREEMENT RESULTS
# =====================================

accuracy = (
    df["Result"].eq("Agreement").mean() * 100
)

print("\n========== TESTING RESULTS ==========")

print("Total Images:", len(df))

print("Agreement:", round(accuracy, 2), "%")

print("Disagreement:", len(df) - df["Result"].eq("Agreement").sum())

# =====================================
# CATEGORY DISTRIBUTION
# =====================================

category_counts = df["Random Forest Category"].value_counts()

plt.figure(figsize=(10, 6))

plt.bar(
    category_counts.index,
    category_counts.values
)

plt.title("Random Forest Predicted Category Distribution")

plt.xlabel("Category")

plt.ylabel("Number of Images")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    base_folder / "testing_category_distribution.png"
)

plt.close()

# =====================================
# AGREEMENT GRAPH
# =====================================

agreement_counts = df["Result"].value_counts()

plt.figure(figsize=(8, 6))

plt.bar(
    agreement_counts.index,
    agreement_counts.values
)

plt.title("CLIP and Random Forest Prediction Agreement")

plt.xlabel("Result")

plt.ylabel("Number of Images")

plt.tight_layout()

plt.savefig(
    base_folder / "testing_agreement.png"
)

plt.close()

# =====================================
# CONFUSION MATRIX
# =====================================

all_categories = label_encoder.classes_

cm = confusion_matrix(
    df["CLIP Category"],
    df["Random Forest Category"],
    labels=all_categories
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=all_categories
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("CLIP vs Random Forest Confusion Matrix")

plt.tight_layout()

plt.savefig(
    base_folder / "testing_confusion_matrix.png"
)

plt.close()

# =====================================
# FINAL OUTPUT
# =====================================

print("\n========== TESTING COMPLETED ==========")

print("\nCategory Distribution:")

print(category_counts)

print("\nGenerated Files:")

print("testing_prediction.csv")

print("testing_category_distribution.png")

print("testing_agreement.png")

print("testing_confusion_matrix.png")
