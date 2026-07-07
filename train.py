import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
# Import the function you just created in standardize.py
from standardize import get_mobilenet_loaders

# 1. Define folder paths pointing to your split_data directory
TRAIN_PATH = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\train'
VAL_PATH = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\val'
TEST_PATH = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\test'

# 2. Get the DataLoaders using your function
train_loader, val_loader, test_loader, classes = get_mobilenet_loaders(
    train_dir=TRAIN_PATH, 
    val_dir=VAL_PATH, 
    test_dir=TEST_PATH, 
    batch_size=32
)

num_classes = len(classes)
print(f"Loaded {num_classes} classes: {classes}")

# 3. Load pre-trained MobileNetV2
# Weights are pulled from ImageNet to give the model immediate edge/shape detection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {device}")

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

# Freeze the feature layers so we don't destroy pre-trained knowledge
for param in model.parameters():
    param.requires_grad = False

# Replace the classifier head to output our 6 classes instead of 1000
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model = model.to(device)

# 4. Define Loss function and Optimizer
criterion = nn.CrossEntropyLoss()
# Only train the parameters of the new classifier head we just attached
optimizer = optim.Adam(model.classifier[1].parameters(), lr=0.001)

# 5. Training Loop
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    train_acc = 100 * correct / total
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
            
    val_acc = 100 * val_correct / val_total
    
    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Train Loss: {running_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.2f}%")

# 6. Save the trained model weights
torch.save(model.state_dict(), 'mobilenet_trash_classifier.pth')
print("Model trained and saved as mobilenet_trash_classifier.pth!")
