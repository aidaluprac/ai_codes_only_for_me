import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models

# Load CIFAR-10 with small batches for speed
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Use smaller dataset for speed
train_data = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
test_data = torchvision.datasets.CIFAR10('./data', train=False, transform=transform)

# Small batch sizes for speed
train_loader = torch.utils.data.DataLoader(train_data, batch_size=16, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=16)

# Load pretrained ResNet18
model = models.resnet18(weights='IMAGENET1K_V1')
model.fc = nn.Linear(512, 10)  # CIFAR-10 has 10 classes

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

print("Starting fast training...")

# Train for only 1 epoch with limited batches
for i, (images, labels) in enumerate(train_loader):
    if i > 50:  # Train only 50 batches for speed
        break
    
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    
    if i % 20 == 0:
        print(f'Batch {i}, Loss: {loss.item():.4f}')

print("Training completed")

# Quick evaluation on small test set
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for i, (images, labels) in enumerate(test_loader):
        if i > 20:  # Test only 20 batches
            break
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Fast Test Accuracy: {100 * correct / total:.2f}%')
print('Transfer learning completed!')
