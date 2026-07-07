from torchvision import transforms, datasets
from torch.utils.data import DataLoader

def get_mobilenet_loaders(train_dir, val_dir, test_dir, batch_size=32):
    """
    Creates PyTorch DataLoaders for Train, Val, and Test sets.
    Applies MobileNetV2 standardisation dynamically.
    """
    # 1. Define the MobileNetV2 transformation pipeline
    mobilenet_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(), # Scales pixel values from 0-255 to 0.0-1.0
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 2. Load the folders (this expects subfolders named cardboard, glass, etc.)
    train_dataset = datasets.ImageFolder(root=train_dir, transform=mobilenet_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=mobilenet_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=mobilenet_transform)
    
    # 3. Create DataLoaders to feed images in batches to the model
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, train_dataset.classes
