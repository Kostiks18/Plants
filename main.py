from dataset import get_loaders
from model import get_model, get_gpu_augment
from train import train_model

if __name__ == "__main__":
    train_loader, val_loader, class_names = get_loaders()
    model       = get_model()
    gpu_augment = get_gpu_augment()

    train_model(model, train_loader, val_loader, class_names, gpu_augment)