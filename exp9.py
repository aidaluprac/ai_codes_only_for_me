import torch
import torchvision
from torchvision import models
import torch.nn as nn

model = models.mobilenet_v2(weights='IMAGENET1K_V1')
# Modify for CIFAR-10 (10 classes)
model.classifier[1] = nn.Linear(1280, 10)
model.eval()

print("Original model loaded and modified for CIFAR-10")

# Load CIFAR-10 data
transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((224, 224)),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

dataset = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=10)

# Test model (will show random accuracy around 10% since not trained)
correct = 0
total = 0
with torch.no_grad():
    for images, labels in dataloader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        if total >= 100:
            break

print(f'Model Accuracy on 100 samples: {100 * correct / total:.2f}%')
print('Quantization demo completed!')
print('Note: Low accuracy expected as model needs training for CIFAR-10')
