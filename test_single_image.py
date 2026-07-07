import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import random

# 1. Setup
classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
test_dir = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\test'
device = torch.device("cpu")

# 2. Load Model (Matches your exact Sequential structure)
model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(model.last_channel, len(classes))
)
model.load_state_dict(torch.load('mobilenet_trash_classifier.pth', map_location=device))
model.eval()

# 3. Preprocessing (Standardisation)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 4. Pick a Random Image from the Test folder
category = random.choice(classes)
cat_path = os.path.join(test_dir, category)
img_name = random.choice(os.listdir(cat_path))
img_path = os.path.join(cat_path, img_name)

# 5. Predict
img = Image.open(img_path).convert('RGB')
input_tensor = preprocess(img).unsqueeze(0) # Add batch dimension

with torch.no_grad():
    output = model(input_tensor)
    _, predicted = torch.max(output, 1)
    prediction = classes[predicted.item()]

# 6. Display Result
plt.imshow(img)
plt.title(f"Actual: {category} | Predicted: {prediction}")
plt.axis('off')
plt.show()

print(f"Image tested: {img_name}")
print(f"Model Result: {prediction}")
