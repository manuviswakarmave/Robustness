import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from adversarial_attacks import pgd_attack, evaluate_pgd
from baseline_model import validate_model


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
        clean_weight=0.5,
        adv_weight=0.5,
        val_loader=None,
        scheduler=None,
        checkpoint_path=None,
        val_pgd_steps=5,
        min_clean_acc=0.50
):
    model.to(device)

    history = {
        "train_loss": [],
        "train_clean_acc": [],
        "train_adv_acc": [],
        "val_clean_acc": [],
        "val_pgd_acc": [],
        "val_score": [],
    }

    best_score = 0.0
    best_clean_acc = 0.0
    best_pgd_acc = 0.0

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

        if scheduler is not None:
            scheduler.step()

        epoch_loss = running_loss / total
        epoch_clean_acc = clean_correct / total
        epoch_adv_acc = adv_correct / total

        history["train_loss"].append(epoch_loss)
        history["train_clean_acc"].append(epoch_clean_acc)
        history["train_adv_acc"].append(epoch_adv_acc)

        if val_loader is not None:
            val_loss, val_clean_acc = validate_model(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
            )

            pgd_loss, val_pgd_acc = evaluate_pgd(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                epsilon=epsilon,
                alpha=alpha,
                num_steps=pgd_steps,
            )

            combined_score = 0.5 * val_clean_acc + 0.5 * val_pgd_acc
            history["val_pgd_acc"].append(val_pgd_acc)
            history["val_clean_acc"].append(val_clean_acc)
            history["val_score"].append(combined_score)

            print(
                f"Epoch [{epoch + 1}/{num_epochs}] "
                f"Loss: {epoch_loss:.4f} "
                f"Train Clean Acc: {epoch_clean_acc:.4f} "
                f"Train PGD Acc: {epoch_adv_acc:.4f} "
                f"Val Clean Acc: {val_clean_acc:.4f} "
                f"Val PGD Acc: {val_pgd_acc:.4f} "
                f"Score: {combined_score:.4f}"
            )

            if (
                checkpoint_path is not None
                and val_clean_acc > min_clean_acc
                and combined_score > best_score
            ):
                best_score = combined_score
                best_clean_acc = val_clean_acc
                best_pgd_acc = val_pgd_acc
                torch.save(model.state_dict(), checkpoint_path)

        else:
            print(
                f"Epoch [{epoch + 1}/{num_epochs}] "
                f"Loss: {epoch_loss:.4f} "
                f"Clean Train Acc: {epoch_clean_acc:.4f} "
                f"PGD Train Acc: {epoch_adv_acc:.4f}"
            )

            if checkpoint_path is not None and val_loader is not None:
                model.load_state_dict(torch.load(checkpoint_path, map_location=device))
                print(f"Loaded best robust model from {checkpoint_path}")
                print(f"Best validation clean accuracy: {best_clean_acc:.4f}")
                print(f"Best validation PGD accuracy: {best_pgd_acc:.4f}")
                print(f"Best validation combined score: {best_score:.4f}")

    return model, history



