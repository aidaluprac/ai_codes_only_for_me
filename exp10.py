import torch
import torch.nn.utils.prune as prune
from torchvision import models

# Load ResNet18
model = models.resnet18(weights='IMAGENET1K_V1')
print("ResNet18 loaded")

# Count original parameters
original_params = sum(p.numel() for p in model.parameters())
print(f"Original parameters: {original_params}")

# Apply L1 structured pruning to first conv layer
prune.ln_structured(model.conv1, name='weight', amount=0.3, n=1, dim=0)

print("L1 structured pruning applied")

# Count parameters after pruning
pruned_params = sum(p.numel() for p in model.parameters())
print(f"Parameters after pruning: {pruned_params}")

# Simple evaluation - just run forward pass
dummy_input = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")

print("L1 structured pruning completed!")
