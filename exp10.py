import torch
import torch.nn.utils.prune as prune
import torchvision
from torchvision import models

# Load ResNet18
model = models.resnet18(weights='IMAGENET1K_V1')
print("ResNet18 loaded")

# Count original parameters
original_params = sum(p.numel() for p in model.parameters())
print(f"Original parameters: {original_params}")

# Apply L1 structured pruning to first conv layer
prune.ln_structured(model.conv1, name='weight', amount=0.3, n=1, dim=0)
print("L1 structured pruning applied (30%)")

# Count parameters after pruning
pruned_params = sum(p.numel() for p in model.parameters())
print(f"Parameters after pruning: {pruned_params}")

# Minimal accuracy test - only 1 batch
transform = torchvision.transforms.Compose([torchvision.transforms.Resize((224, 224)), torchvision.transforms.ToTensor()])
dataset = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=10)

model.eval()
images, labels = next(iter(dataloader))
with torch.no_grad():
    outputs = model(images)
    _, predicted = torch.max(outputs, 1)
    accuracy = (predicted == labels).sum().item() / len(labels) * 100

print(f'Pruned Model Accuracy on 10 samples: {accuracy:.1f}%')
print("L1 structured pruning completed!")
