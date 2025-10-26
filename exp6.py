import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        return self.layers(x)

# Load data
train_data = torchvision.datasets.FashionMNIST('./data', train=True, download=True, transform=transforms.ToTensor())
test_data = torchvision.datasets.FashionMNIST('./data', train=False, transform=transforms.ToTensor())

# Show sample images
fig, axes = plt.subplots(2, 10, figsize=(15, 4))
for i in range(20):
    row, col = i // 10, i % 10
    image, label = train_data[i]
    axes[row, col].imshow(image.squeeze(), cmap='gray')
    axes[row, col].axis('off')
plt.show()

# Train model
train_loader = torch.utils.data.DataLoader(train_data, batch_size=64)
model = MLP()
optimizer = torch.optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()

for epoch in range(2):
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f'Epoch {epoch+1} completed')

# Convert to ONNX
model.eval()
dummy_input = torch.randn(1, 1, 28, 28)
torch.onnx.export(model, dummy_input, "model.onnx")
print("Model saved as model.onnx")
