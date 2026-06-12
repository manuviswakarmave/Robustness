import os
import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50


NUM_CLASSES = 9
ALLOWED_MODELS = ["resnet18", "resnet34", "resnet50"]


def build_model(model_name: str, num_classes: int = NUM_CLASSES):
    if model_name == "resnet18":
        model = resnet18(weights=None)
    elif model_name == "resnet34":
        model = resnet34(weights=None)
    elif model_name == "resnet50":
        model = resnet50(weights=None)
    else:
        raise ValueError(
            f"Invalid model_name: {model_name}. "
            f"Choose one of {ALLOWED_MODELS}"
        )

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def compute_clean_accuracy(model, data_loader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def check_submission_requirements(
    model_path: str,
    model_name: str,
    val_loader=None,
    device=None,
    clean_acc_threshold: float = 0.50
):
    """
    Checks whether a saved model satisfies the main submission requirements.

    Parameters
    ----------
    model_path:
        Path to the .pt file containing the saved state_dict.

    model_name:
        One of: "resnet18", "resnet34", "resnet50".

    val_loader:
        Optional validation DataLoader. If provided, clean accuracy is checked.

    device:
        CPU or CUDA device.

    clean_acc_threshold:
        Minimum clean accuracy required for submission.

    Returns
    -------
    model:
        Loaded PyTorch model.

    results:
        Dictionary containing pass/fail checks.
    """

    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    results = {}

    # -------------------------------------------------
    # 1. Check file exists
    # -------------------------------------------------
    results["file_exists"] = os.path.exists(model_path)

    if not results["file_exists"]:
        results["error"] = f"File not found: {model_path}"
        return None, results

    # -------------------------------------------------
    # 2. Check file extension
    # -------------------------------------------------
    results["is_pt_file"] = model_path.endswith(".pt")

    # -------------------------------------------------
    # 3. Check model name
    # -------------------------------------------------
    results["valid_model_name"] = model_name in ALLOWED_MODELS

    if not results["valid_model_name"]:
        results["error"] = (
            f"Invalid model_name: {model_name}. "
            f"Allowed: {ALLOWED_MODELS}"
        )
        return None, results

    # -------------------------------------------------
    # 4. Try loading the saved file
    # -------------------------------------------------
    try:
        state_dict = torch.load(model_path, map_location=device)
        results["loads_successfully"] = True
    except Exception as e:
        results["loads_successfully"] = False
        results["error"] = f"Could not load model file: {e}"
        return None, results

    # -------------------------------------------------
    # 5. Check it is a state_dict, not a full model
    # -------------------------------------------------
    is_state_dict = isinstance(state_dict, dict)
    contains_tensors = all(
        torch.is_tensor(value) for value in state_dict.values()
    )

    results["is_state_dict"] = is_state_dict and contains_tensors

    if not results["is_state_dict"]:
        results["error"] = (
            "The file does not look like a valid state_dict. "
            "Make sure you saved using torch.save(model.state_dict(), path)."
        )
        return None, results

    # -------------------------------------------------
    # 6. Build selected architecture and load state_dict
    # -------------------------------------------------
    model = build_model(model_name)
    model = model.to(device)

    try:
        model.load_state_dict(state_dict, strict=True)
        results["state_dict_matches_model_name"] = True
    except Exception as e:
        results["state_dict_matches_model_name"] = False
        results["error"] = (
            f"State dict does not match model_name={model_name}. "
            f"Loading error: {e}"
        )
        return None, results

    # -------------------------------------------------
    # 7. Check input and output shape
    # -------------------------------------------------
    model.eval()

    try:
        dummy_input = torch.randn(1, 3, 32, 32).to(device)

        with torch.no_grad():
            output = model(dummy_input)

        results["input_shape_ok"] = True
        results["output_shape"] = tuple(output.shape)
        results["output_shape_ok"] = tuple(output.shape) == (1, 9)

    except Exception as e:
        results["input_shape_ok"] = False
        results["output_shape_ok"] = False
        results["error"] = f"Input/output shape check failed: {e}"
        return None, results

    # -------------------------------------------------
    # 8. Optional clean accuracy check
    # -------------------------------------------------
    if val_loader is not None:
        clean_acc = compute_clean_accuracy(
            model=model,
            data_loader=val_loader,
            device=device
        )

        results["clean_accuracy"] = clean_acc
        results["clean_accuracy_ok"] = clean_acc > clean_acc_threshold
    else:
        results["clean_accuracy"] = None
        results["clean_accuracy_ok"] = None

    # -------------------------------------------------
    # 9. Final pass/fail
    # -------------------------------------------------
    required_checks = [
        results["file_exists"],
        results["is_pt_file"],
        results["valid_model_name"],
        results["loads_successfully"],
        results["is_state_dict"],
        results["state_dict_matches_model_name"],
        results["input_shape_ok"],
        results["output_shape_ok"],
    ]

    if val_loader is not None:
        required_checks.append(results["clean_accuracy_ok"])

    results["ready_for_submission"] = all(required_checks)

    return model, results


def print_submission_check_results(results):
    print("\n========== Submission Check Results ==========")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("=============================================")

    if results.get("ready_for_submission", False):
        print("Submission checks passed.")
    else:
        print("Submission checks failed. Fix the issue above before submitting.")