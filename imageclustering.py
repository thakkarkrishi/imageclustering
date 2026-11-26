
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import joblib

from pathlib import Path
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    silhouette_score
)

# =====================================
# FOLDER PATHS
# =====================================

base_folder = Path(__file__).resolve().parent

image_folder = base_folder / "photos_no_class"
model_folder = base_folder / "model"

model_folder.mkdir(parents=True, exist_ok=True)

# =====================================
# CHECK IMAGES
# =====================================

image_extensions = [
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
]

image_paths = sorted([
    path for path in image_folder.iterdir()
    if path.is_file() and path.suffix.lower() in image_extensions
])

if len(image_paths) < 2:
    raise ValueError("At least 2 images are required in photos_no_class.")

print("\nTotal Images Found:", len(image_paths))

# =====================================
# DEVICE
# =====================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\nUsing Device:", device)

# =====================================
# LOAD CLIP MODEL
# =====================================

print("\nLoading CLIP model...")
print("Please wait...")

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)

clip_model = CLIPModel.from_pretrained(model_name)

clip_model.to(device)
clip_model.eval()

print("CLIP model loaded successfully.")

# =====================================
# CATEGORIES
# =====================================

categories = {
    "Animals": [
        "a photograph of an animal",
        "a photograph of a dog or cat",
        "a photograph of a bird or wild animal"
    ],
    "People": [
        "a photograph of a person",
        "a photograph of a group of people",
        "a photograph of a human face"
    ],
    "Food": [
        "a photograph of food",
        "a photograph of a cooked meal",
        "a photograph of fruits or vegetables"
    ],
    "Objects": [
        "a photograph of an everyday object",
        "a photograph of furniture or electronics",
        "a photograph of tools or household items"
    ],
    "Nature": [
        "a photograph of nature",
        "a photograph of mountains, forests or rivers",
        "a photograph of flowers, trees or landscapes"
    ],
    "Clothing": [
        "a photograph of clothing",
        "a photograph of shoes or accessories",
        "a photograph of a dress, shirt or jacket"
    ]
}

category_names = list(categories.keys())

# =====================================
# PREPARE CATEGORY TEXT FEATURES
# =====================================

print("\nPreparing category descriptions...")

category_text_features = []

for category in category_names:

    inputs = processor(
        text=categories[category],
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():

        text_outputs = clip_model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        text_features = clip_model.text_projection(
            text_outputs.pooler_output
        )

        text_features = text_features / text_features.norm(
            p=2,
            dim=-1,
            keepdim=True
        )

        category_feature = text_features.mean(
            dim=0,
            keepdim=True
        )

        category_feature = category_feature / category_feature.norm(
            p=2,
            dim=-1,
            keepdim=True
        )

    category_text_features.append(
        category_feature.cpu().numpy()[0]
    )

category_text_features = np.array(category_text_features)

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
# EXTRACT ALL IMAGE FEATURES
# =====================================

features = []
valid_image_names = []

print("\nExtracting image features...")

for i, image_path in enumerate(image_paths):

    try:

        feature = extract_image_features(image_path)

        features.append(feature)

        valid_image_names.append(image_path.name)

        print(
            f"Processed {i + 1}/{len(image_paths)}: "
            f"{image_path.name}"
        )

    except Exception as e:

        print("\nError:", image_path.name, e)

X = np.array(features)

if len(X) < 2:
    raise ValueError("Not enough valid images.")

print("\nFeature extraction completed.")

# =====================================
# AUTOMATIC CATEGORY ASSIGNMENT
# =====================================

print("\nAutomatically assigning categories...")

similarities = np.dot(
    X,
    category_text_features.T
)

predicted_indices = np.argmax(
    similarities,
    axis=1
)

predicted_categories = [
    category_names[index]
    for index in predicted_indices
]

clip_confidence = np.max(similarities, axis=1) * 100

# =====================================
# K-MEANS CLUSTERING
# =====================================

print("\nPerforming K-Means clustering...")

number_of_clusters = min(6, len(X))

kmeans = KMeans(
    n_clusters=number_of_clusters,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X)

if 1 < len(set(clusters)) < len(X):

    silhouette = silhouette_score(X, clusters)

    print("Silhouette Score:", round(silhouette, 4))

# =====================================
# SAVE AUTOMATIC LABELS
# =====================================

df = pd.DataFrame({

    "Image": valid_image_names,

    "Cluster": clusters,

    "Category": predicted_categories,

    "CLIP Confidence (%)": np.round(clip_confidence, 2)

})

df.to_csv(
    base_folder / "image_labels.csv",
    index=False
)

print("\nAutomatic image labels saved.")

# =====================================
# CATEGORY DISTRIBUTION
# =====================================

category_counts = df["Category"].value_counts()

plt.figure(figsize=(10, 6))

plt.bar(
    category_counts.index,
    category_counts.values
)

plt.title("Automatic Image Category Distribution")

plt.xlabel("Category")

plt.ylabel("Number of Images")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    base_folder / "category_distribution.png"
)

plt.close()

# =====================================
# CLUSTER DISTRIBUTION
# =====================================

plt.figure(figsize=(10, 6))

plt.bar(
    [str(x) for x in sorted(set(clusters))],
    [np.sum(clusters == x) for x in sorted(set(clusters))]
)

plt.title("K-Means Cluster Distribution")

plt.xlabel("Cluster")

plt.ylabel("Number of Images")

plt.tight_layout()

plt.savefig(
    base_folder / "cluster_distribution.png"
)

plt.close()

# =====================================
# PCA VISUALIZATION
# =====================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=60
)

plt.title("Image Clustering using K-Means and PCA")

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.colorbar(scatter, label="Cluster")

plt.tight_layout()

plt.savefig(
    base_folder / "image_clustering.png"
)

plt.close()

# =====================================
# LABEL ENCODING
# =====================================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(predicted_categories)

# =====================================
# TRAIN TEST SPLIT
# =====================================

print("\nSplitting training and testing data...")

class_counts = np.bincount(y)

if len(class_counts) > 1 and np.min(class_counts) >= 2:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

else:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

print("Training Images:", len(X_train))
print("Testing Images:", len(X_test))

# =====================================
# RANDOM FOREST TRAINING
# =====================================

print("\nTraining Random Forest...")

random_forest = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

random_forest.fit(X_train, y_train)

# =====================================
# TESTING
# =====================================

print("\nTesting Random Forest...")

y_pred = random_forest.predict(X_test)

accuracy = accuracy_score(y_test, y_pred) * 100

print("\n========== TESTING RESULTS ==========")

print("Accuracy:", round(accuracy, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

# =====================================
# SAVE TESTING PREDICTIONS
# =====================================

testing_indices = np.arange(len(X))[len(X) - len(y_test):]

# Use the original split indices instead of relying on array order
_, test_indices = train_test_split(
    np.arange(len(X)),
    test_size=0.20,
    random_state=42,
    stratify=y if len(class_counts) > 1 and np.min(class_counts) >= 2 else None
)

testing_df = pd.DataFrame({

    "Image": [valid_image_names[i] for i in test_indices],

    "Actual CLIP Category": label_encoder.inverse_transform(y_test),

    "Predicted Category": label_encoder.inverse_transform(y_pred),

    "Result": [
        "Agreement" if actual == predicted else "Disagreement"
        for actual, predicted in zip(y_test, y_pred)
    ]

})

testing_df.to_csv(
    base_folder / "testing_prediction.csv",
    index=False
)

print("\nTesting predictions saved.")

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(label_encoder.classes_))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Random Forest Confusion Matrix")

plt.tight_layout()

plt.savefig(
    base_folder / "confusion_matrix.png"
)

plt.close()

# =====================================
# SAVE MODEL FILES
# =====================================

print("\nSaving models...")

joblib.dump(
    random_forest,
    model_folder / "random_forest_model.pkl"
)

joblib.dump(
    kmeans,
    model_folder / "kmeans_model.pkl"
)

joblib.dump(
    label_encoder,
    model_folder / "label_encoder.pkl"
)

joblib.dump(
    category_text_features,
    model_folder / "category_text_features.pkl"
)

joblib.dump(
    category_names,
    model_folder / "category_names.pkl"
)

joblib.dump(
    processor,
    model_folder / "clip_processor.pkl"
)

joblib.dump(
    pca,
    model_folder / "pca_model.pkl"
)

np.save(
    model_folder / "image_features.npy",
    X
)

# =====================================
# FINAL SUMMARY
# =====================================

print("\n========== PROJECT COMPLETED ==========")

print("Total Images:", len(X))

print("Training Images:", len(X_train))

print("Testing Images:", len(X_test))

print("Random Forest Agreement:", round(accuracy, 2), "%")

print("\nCategory Distribution:")

print(category_counts)

print("\nAll models saved inside model folder.")

print("\nGenerated Files:")

print("image_labels.csv")
print("testing_prediction.csv")
print("category_distribution.png")
print("cluster_distribution.png")
print("image_clustering.png")
print("confusion_matrix.png")

print("\n========== FINISHED ==========")
