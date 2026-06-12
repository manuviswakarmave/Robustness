import torch
import torch.nn as nn
from humanfriendly.terminal import output
from torch.utils.data import DataLoader



def train_model(model, train_loader, optimizer, criterion, device, num_epochs, val_loader = None, scheduler = None, checkpoint_path = None):
    model.to(device)


    history = {
        "train_loss" : [],
        "train_acc" : [],
        "val_loss" : [],
        "val_acc" : []
    }

    best_val_acc = 0.0

    for epoch in range(num_epochs):
        model.train()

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

        if scheduler is not None:
            scheduler.step()

        epoch_loss = running_loss / total
        epoch_acc = correct / total

        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)

        if val_loader is not None:
            val_loss, val_acc = validate_model(model, val_loader, criterion, device)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(
                f"Epoch [{epoch + 1}/{num_epochs}] "
                f"Train Loss: {epoch_loss:.4f} "
                f"Train Acc: {epoch_acc:.4f}"
                f"Val Loss: {val_loss:.4f} "
                f"Val Acc: {val_acc:.4f}"
            )

            if checkpoint_path is not None and val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), checkpoint_path)
        else:
            print(
                f"Epoch [{epoch + 1}/{num_epochs}] "
                f"Train Loss: {epoch_loss:.4f} "
                f"Train Acc: {epoch_acc:.4f}"
            )
    if checkpoint_path is not None and val_loader is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded best clean model from {checkpoint_path}")
        print(f"Best clean validation accuracy: {best_val_acc:.4f}")

    return model, history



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









