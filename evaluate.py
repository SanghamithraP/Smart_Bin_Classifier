import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torchvision import models
import torch.nn as nn
from standardize import get_mobilenet_loaders

# 1. Setup paths
TRAIN_PATH = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\train'
VAL_PATH = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\val'
TEST_PATH = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\test'

# Use a small batch size (4) to prevent memory allocation errors
_, _, test_loader, classes = get_mobilenet_loaders(TRAIN_PATH, VAL_PATH, TEST_PATH, batch_size=4)

# 2. Load the Model Architecture
device = torch.device("cpu") # Testing on CPU is safer for RAM
model = models.mobilenet_v2(weights=None)

# We use Sequential because your error "Unexpected key: classifier.1" 
# means the model expects a list of layers, where the Linear layer is at index 1.
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),                          # Index 0
    nn.Linear(model.last_channel, len(classes)) # Index 1 (Your saved weights live here)
)

# 3. Load your SAVED weights
try:
    state_dict = torch.load('mobilenet_trash_classifier.pth', map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("✅ Success: Model weights loaded perfectly!")
except Exception as e:
    print(f"❌ Loading Error: {e}")
    print("\nHint: If you still see 'Missing Keys', ensure train.py was run to completion with the state_dict() fix.")

# 4. Predict on Test Set
y_true = []
y_pred = []

if 'state_dict' in locals(): # Only run if weights loaded
    print("Evaluating on test set... this may take a minute.")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            y_true.extend(labels.numpy())
            y_pred.extend(predicted.numpy())
            
            # Clean up memory immediately
            del outputs
            del images

    # 5. Metrics & Visualization
    print("\n--- Final Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=classes))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Greens')
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.title('Confusion Matrix: Smart Bin Performance')
    plt.show()
