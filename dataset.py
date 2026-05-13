from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path
from config import CFG

train_transform = transforms.Compose([
    transforms.Resize((CFG["img_size"], CFG["img_size"])),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((CFG["img_size"], CFG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def get_loaders():
    data_dir = Path(CFG["data_dir"])

    train_path = data_dir / "train"
    val_path   = data_dir / "valid"
    assert train_path.exists(), f"Не найдена папка: {train_path.resolve()}"
    assert val_path.exists(),   f"Не найдена папка: {val_path.resolve()}"

    train_ds = datasets.ImageFolder(train_path, train_transform)
    val_ds   = datasets.ImageFolder(val_path,   val_transform)

    print(f"Классов: {len(train_ds.classes)}")
    print(f"Train:   {len(train_ds)} изображений")
    print(f"Val:     {len(val_ds)} изображений")

    train_loader = DataLoader(
        train_ds,
        batch_size=CFG["batch_size"],
        shuffle=True,
        num_workers=CFG["num_workers"],
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CFG["batch_size"],
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    return train_loader, val_loader, train_ds.classes