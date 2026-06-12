import torch
import torch.nn as nn
from humanfriendly.terminal import output
from torch.utils.data import DataLoader



def train_model(model, train_loader, optimizer, criterion, device, num_epochs):
    model.train()

    history = {
        "train_loss" : [],
        "train_acc" : []
    }

    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss+= loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total

        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {epoch_loss:.4f} "
            f"Train Acc: {epoch_acc:.4f}"
        )

    return  model


def validate_model(
        model,
        val_loader,
        criterion,
        device
):

    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss+= loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        validation_loss = running_loss / total
        validation_acc = correct / total

        return validation_loss, validation_acc









