import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from adversarial_attacks import pgd_attack


def train_adversarial_model(
        model,
        train_loader,
        optimizer,
        criterion,
        device,
        num_epochs,
        epsilon,
        alpha,
        pgd_steps,
        clean_weight = 0.5,
        adv_weight = 0.5
):
    model.to(device)

    history = {
        "train_loss": [],
        "train_clean_acc": [],
        "train_adv_acc": [],
    }

    for epoch in range(num_epochs):
        model.train()

        running_loss = 0.0
        clean_correct = 0
        adv_correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            adv_images = pgd_attack(
                model=model,
                images=images,
                labels=labels,
                epsilon=epsilon,
                criterion=criterion,
                alpha=alpha,
                num_steps=pgd_steps,
                random_start=True
            )

            model.train()
            optimizer.zero_grad()

            clean_outputs = model(images)
            adv_outputs = model(adv_images)

            clean_loss = criterion(clean_outputs, labels)
            adv_loss = criterion(adv_outputs, labels)

            loss = clean_weight * clean_loss + adv_weight * adv_loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            clean_pred = clean_outputs.argmax(dim=1)
            adv_pred = adv_outputs.argmax(dim=1)

            clean_correct += (clean_pred == labels).sum().item()
            adv_correct += (adv_pred == labels).sum().item()
            total += images.size(0)

        epoch_loss = running_loss / total
        epoch_clean_acc = clean_correct / total
        epoch_adv_acc = adv_correct / total

        history["train_loss"].append(epoch_loss)
        history["train_clean_acc"].append(epoch_clean_acc)
        history["train_adv_acc"].append(epoch_adv_acc)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Loss: {epoch_loss:.4f} "
            f"Clean Train Acc: {epoch_clean_acc:.4f} "
            f"PGD Train Acc: {epoch_adv_acc:.4f}"
        )

    return model, history
