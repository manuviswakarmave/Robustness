import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def evaluate_fgsm(model, dataloader, criterion, device, epsilon):
    model.eval()

    correct = 0
    total = 0
    running_loss = 0.0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        adv_images = fgsm_attack(
            model,
            images,
            labels,
            criterion=criterion,
            epsilon=epsilon,
        )

        with  torch.no_grad():
            output = model(adv_images)
            loss = criterion(output, labels)
            pred = torch.argmax(output, dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
            running_loss += loss.item() * images.size(0)

    fgsm_loss = running_loss / total
    fgsm_accuracy = correct / total

    return fgsm_loss, fgsm_accuracy


def fgsm_attack(
        model,
        images,
        labels,
        criterion,
        epsilon
):
    images = images.clone().detach()
    images.requires_grad = True

    output = model(images)
    loss = criterion(output, labels)

    model.zero_grad()
    loss.backward()

    perturbation = epsilon * torch.sign(images.grad)
    adv_images = images + perturbation
    adv_images = torch.clamp(adv_images, 0.0, 1.0)
    return adv_images


def pgd_attack(
        model,
        images,
        labels,
        criterion,
        epsilon,
        alpha,
        num_steps,
        random_start
):
    model.eval()

    images = images.clone().detach()
    labels = labels.clone().detach()

    if random_start:
        delta = torch.empty_like(images).uniform_(-epsilon, epsilon)
        adv_images = images + delta
        adv_images = torch.clamp(adv_images, 0.0, 1.0)
    else:
        adv_images = images.clone().detach()

    for _ in range(num_steps):
        adv_images.requires_grad = True

        outputs = model(adv_images)
        loss = criterion(outputs, labels)

        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            grad_sign = torch.sign(adv_images.grad)

            adv_images = adv_images + alpha * grad_sign
            delta = torch.clamp(adv_images - images, min=-epsilon, max=epsilon)
            adv_images = torch.clamp(images + delta, min=-0.0, max=1.0)

        adv_images = adv_images.detach()

    return  adv_images

def evaluate_pgd(model, dataloader, criterion, device, epsilon, alpha, num_steps):
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        adv_images = pgd_attack(
            model = model,
            images = images,
            labels = labels,
            criterion = criterion,
            epsilon = epsilon,
            alpha = alpha,
            num_steps = num_steps,
            random_start = True
        )

        with torch.no_grad():
            output = model(adv_images)
            loss = criterion(output, labels)
            pred = torch.argmax(output, dim=1)
            correct += (pred == labels).sum().item()

            total += labels.size(0)
            running_loss += loss.item() * images.size(0)

    return running_loss / total, correct / total
