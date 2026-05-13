import torch.nn as nn
import kornia.augmentation as K
import timm
from config import CFG


def get_model():
    model = timm.create_model(
        CFG["model_name"],
        pretrained=True,
        num_classes=CFG["num_classes"],
    ).to(CFG["device"])
    return model


def get_gpu_augment():
    return nn.Sequential(
        K.RandomHorizontalFlip(p=0.5),
        K.RandomVerticalFlip(p=0.5),
        K.RandomRotation(degrees=30, p=0.5),
        K.ColorJitter(brightness=0.3, contrast=0.3,
                      saturation=0.3, hue=0.05, p=0.8),
        K.RandomResizedCrop(
            (CFG["img_size"], CFG["img_size"]),
            scale=(0.75, 1.0),
            ratio=(0.9, 1.1),
        ),
        K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.0), p=0.2),
        K.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ).to(CFG["device"])