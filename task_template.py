import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
from torchvision.models import resnet18, resnet34, resnet50

from adversarial_training import train_adversarial_model
from baseline_model import train_model, validate_model
from adversarial_attacks import evaluate_fgsm
from submission_check import check_submission_requirements, print_submission_check_results

# the dataset is provided as a .npz file (compressed numpy archive)
# it contains two arrays:
# images: uint8 array of shape (N, 3, 32, 32), values in [0, 255]
# labels: integer class labels in range [0, 8]
# we divide images by 255.0 to get float values in [0, 1]

data = np.load("train.npz")
images = torch.from_numpy(data["images"]).float() / 255.0
labels = torch.from_numpy(data["labels"]).long()

#dataset = TensorDataset(images, labels)
#loader = DataLoader(dataset, batch_size=256, shuffle=True)

#print("Dataset size:", len(dataset))
#print("Image shape:", images.shape)
#print("Label range:", labels.min().item(), "to", labels.max().item())

NUM_CLASSES = 9

# pick one of: resnet18, resnet34, resnet50
#model = resnet18(weights=None)
#model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

# resnet34 example
model = resnet34(weights=None)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

# resnet50 example
# model = resnet50(weights=None)
# model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

## Code starts here

class TensorImageDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if self.transform is not None:
            image = self.transform(image)

        return image, label

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
])

val_transform = None


num_samples = len(images)

indices = torch.randperm(
    num_samples,
    generator=torch.Generator().manual_seed(42)
)

val_ratio = 0.10
val_size = int(num_samples * val_ratio)

val_indices = indices[:val_size]
train_indices = indices[val_size:]

train_base_dataset = TensorImageDataset(
    images,
    labels,
    transform=train_transform
)

val_base_dataset = TensorImageDataset(
    images,
    labels,
    transform=val_transform
)

train_dataset = Subset(train_base_dataset, train_indices)
val_dataset = Subset(val_base_dataset, val_indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=128,
    shuffle=False
)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.05,
    momentum=0.9,
    weight_decay=5e-4

)

baseline_model = train_model(
    model = model,
    train_loader = train_loader,
    optimizer = optimizer,
    criterion=criterion,
    device = device,
    num_epochs = 50
)

torch.save(baseline_model.state_dict(), "baseline_model.pt")


model.load_state_dict(torch.load("baseline_model.pt", map_location=device))


val_loss, val_acc = validate_model(
    model = model,
    val_loader=val_loader,
    criterion=criterion,
    device = device
)

print("###########base model#####################")

print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

epsilon = 8 / 255
fgsm_loss, fgsm_acc = evaluate_fgsm(
    model=model,
    dataloader=val_loader,
    criterion=criterion,
    device=device,
    epsilon=epsilon
)

print(f"FGSM Loss: {fgsm_loss:.4f}")
print(f"FGSM Accuracy: {fgsm_acc:.4f}")


alpha = 2/255
pgd_steps = 5

adv_optimizer = torch.optim.SGD(
    model.parameters(),
    lr=1e-4,
    momentum=0.9,
    weight_decay=5e-4
)

adv_model, adv_history = train_adversarial_model(
    model=model,
    train_loader=train_loader,
    optimizer=adv_optimizer,
    criterion=criterion,
    device=device,
    num_epochs=50,
    epsilon=epsilon,
    alpha=alpha,
    pgd_steps=pgd_steps,
    clean_weight=0.5,
    adv_weight=0.5
)


torch.save(adv_model.state_dict(), "robust_model.pt")


model.load_state_dict(torch.load("robust_model.pt", map_location=device))

val_loss, val_acc = validate_model(
    model = model,
    val_loader=val_loader,
    criterion=criterion,
    device = device
)

print("###########Robust model#####################")

print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

fgsm_loss, fgsm_acc = evaluate_fgsm(
    model=model,
    dataloader=val_loader,
    criterion=criterion,
    device=device,
    epsilon=epsilon
)



print(f"FGSM Loss: {fgsm_loss:.4f}")
print(f"FGSM Accuracy: {fgsm_acc:.4f}")

model_path = "robust_model.pt"
model_name = "resnet34"

checked_model, results = check_submission_requirements(
    model_path=model_path,
    model_name=model_name,
    val_loader=val_loader,
    device=device,
    clean_acc_threshold=0.50
)

print_submission_check_results(results)







# sanity check -- output shape must be (1, 9)
'''
model.eval()
with torch.no_grad():
    out = model(torch.randn(1, 3, 32, 32))
print("Output shape:", out.shape)

# save only the state dict, not the full model instance
torch.save(model.state_dict(), "model.pt")

'''