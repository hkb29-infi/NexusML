import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import json
import math
import os
import signal
import sys
from pathlib import Path
import requests
from datetime import datetime

# Job configuration
JOB_ID = "{job_id}"
API_URL = os.getenv("API_URL", "http://backend:8000")
WORKER_TOKEN = os.environ["WORKER_TOKEN"]

# Training configuration
MODEL_NAME = "{model}"
DATASET = "{dataset}"
EPOCHS = {epochs}
BATCH_SIZE = {batch_size}
LEARNING_RATE = {learning_rate}
OPTIMIZER = "{optimizer}"

CHECKPOINT_DIR = Path("./checkpoints")
# Saved when the job is stopped partway through an epoch.
STOPPED_CHECKPOINT = CHECKPOINT_DIR / "checkpoint_stopped.pt"
# Not 0, so that a stopped job is never mistaken for a finished one.
STOPPED_EXIT_CODE = 128 + signal.SIGTERM

stop_requested = False

def request_stop(signum, frame):
    """Let the current batch finish; the training loop then saves and exits."""
    global stop_requested
    stop_requested = True

def exit_stopped(signum=None, frame=None):
    print("Stopped before training was complete")
    sys.exit(STOPPED_EXIT_CODE)

def reset_stop_signal(worker_id):
    """Data loader processes inherit the handler, but only training should use it."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

def log_metric(step, metric_name, metric_value):
    """Log metric to API."""
    try:
        response = requests.post(
            f"{{API_URL}}/api/internal/jobs/{{JOB_ID}}/metrics",
            json={{
                "step": step,
                "metric_name": metric_name,
                "metric_value": metric_value,
                "timestamp": datetime.utcnow().isoformat()
            }},
            headers={{"X-Worker-Token": WORKER_TOKEN}},
            timeout=30,
        )
        response.raise_for_status()
    except Exception as e:
        print(f"Failed to log metric: {{e}}")

def get_model():
    """Load model based on config."""
    if MODEL_NAME == "resnet50":
        return models.resnet50(pretrained=False)
    elif MODEL_NAME == "resnet18":
        return models.resnet18(pretrained=False)
    else:
        raise ValueError(f"Unknown model: {{MODEL_NAME}}")

def get_dataset():
    """Load dataset based on config."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    if DATASET == "cifar10":
        train_dataset = datasets.CIFAR10(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )
        return train_dataset
    else:
        raise ValueError(f"Unknown dataset: {{DATASET}}")

def save_safely(data, path):
    """Write to a temporary file first, so a crash cannot leave a broken file."""
    path.parent.mkdir(exist_ok=True)
    # Outside the folders offered for download, but on the same volume.
    temporary_path = Path("./saving.tmp")
    with temporary_path.open("wb") as file:
        torch.save(data, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)

def load_newest_checkpoint(model, optimizer, device):
    """Restore the newest usable checkpoint and return it, or None to start fresh."""
    paths = sorted(
        CHECKPOINT_DIR.glob("*.pt"), key=lambda path: path.stat().st_mtime_ns, reverse=True
    )
    for path in paths:
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            # Checkpoints from before jobs could resume do not have this.
            checkpoint["next_epoch"]
        except Exception as e:
            print(f"Cannot resume from {{path.name}}: {{e!r}}")
            continue
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Resuming from {{path.name}}")
        return checkpoint
    return None

def train():
    """Main training loop."""
    signal.signal(signal.SIGTERM, exit_stopped)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {{device}}")
    
    # Load model and dataset
    model = get_model().to(device)
    dataset = get_dataset()
    
    # Setup optimizer and loss
    criterion = nn.CrossEntropyLoss()
    if OPTIMIZER == "adam":
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    elif OPTIMIZER == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {{OPTIMIZER}}")
    
    # Everything besides the model and optimizer that a resumed run needs
    progress = {{
        "next_epoch": 0,
        "next_batch": 0,
        "global_step": 0,
        "epoch_loss": 0.0,
        "correct": 0,
        "total": 0,
        "shuffle_seed": torch.initial_seed(),
    }}
    checkpoint = load_newest_checkpoint(model, optimizer, device)
    if checkpoint is not None:
        progress = {{key: checkpoint[key] for key in progress}}
    
    def save_checkpoint(path, **details):
        save_safely({{
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            **progress,
            **details,
        }}, path)
        print(f"Saved {{path.name}} to {{path.parent}}/")
    
    # Training loop
    signal.signal(signal.SIGTERM, request_stop)
    batches_per_epoch = math.ceil(len(dataset) / BATCH_SIZE)
    global_step = progress["global_step"]
    for epoch in range(progress["next_epoch"], EPOCHS):
        model.train()
        first_batch = progress["next_batch"]
        epoch_loss = progress["epoch_loss"]
        correct = progress["correct"]
        total = progress["total"]
        
        # The same seed gives the same order, so a resumed epoch can skip what it has seen.
        shuffle = torch.Generator().manual_seed((progress["shuffle_seed"] + epoch) % 2**63)
        order = torch.randperm(len(dataset), generator=shuffle).tolist()
        dataloader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=order[first_batch * BATCH_SIZE:],
            num_workers=4,
            worker_init_fn=reset_stop_signal,
        )
        
        for batch_idx, (data, target) in enumerate(dataloader, start=first_batch):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            # Calculate accuracy
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            epoch_loss += loss.item()
            global_step += 1
            
            # Log metrics every 10 batches
            if batch_idx % 10 == 0:
                log_metric(global_step, "train_loss", loss.item())
                log_metric(global_step, "train_accuracy", 100. * correct / total)
                
                print(f"Epoch: {{epoch+1}}/{{EPOCHS}} | Batch: {{batch_idx}}/{{batches_per_epoch}} | "
                      f"Loss: {{loss.item():.4f}} | Acc: {{100.*correct/total:.2f}}%")
            
            if stop_requested and batch_idx + 1 < batches_per_epoch:
                progress.update(
                    next_epoch=epoch,
                    next_batch=batch_idx + 1,
                    global_step=global_step,
                    epoch_loss=epoch_loss,
                    correct=correct,
                    total=total,
                )
                save_checkpoint(STOPPED_CHECKPOINT, epoch=epoch, loss=epoch_loss / (batch_idx + 1))
                exit_stopped()
        
        # Log epoch metrics
        avg_loss = epoch_loss / batches_per_epoch
        accuracy = 100. * correct / total
        log_metric(global_step, "epoch_loss", avg_loss)
        log_metric(global_step, "epoch_accuracy", accuracy)
        
        print(f"Epoch {{epoch+1}} completed: Avg Loss: {{avg_loss:.4f}}, Accuracy: {{accuracy:.2f}}%")
        
        # Save checkpoint
        progress.update(
            next_epoch=epoch + 1,
            next_batch=0,
            global_step=global_step,
            epoch_loss=0.0,
            correct=0,
            total=0,
        )
        save_checkpoint(CHECKPOINT_DIR / f"checkpoint_epoch_{{epoch+1}}.pt", epoch=epoch, loss=avg_loss)
        STOPPED_CHECKPOINT.unlink(missing_ok=True)
        if stop_requested and epoch + 1 < EPOCHS:
            exit_stopped()
    
    # Save final model
    save_safely(model.state_dict(), Path("./output/final_model.pt"))
    print("Training completed!")

if __name__ == "__main__":
    train()
