import torch
import torch.nn as nn
from config import CFG


def run_epoch(model, loader, optimizer, criterion, scaler, gpu_augment, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0, 0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs   = imgs.to(CFG["device"], non_blocking=True)
            labels = labels.to(CFG["device"], non_blocking=True)

            if train:
                imgs = gpu_augment(imgs)
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda"):
                out  = model(imgs)
                loss = criterion(out, labels)

            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * len(labels)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += len(labels)

    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader, class_names, gpu_augment):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler    = torch.amp.GradScaler("cuda")

    # обучаем только голову
    for param in model.parameters():
        param.requires_grad = False
    for param in model.get_classifier().parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CFG["lr_phase1"],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CFG["epochs_phase1"]
    )

    print("\n=== Фаза 1: обучение классификатора ===")
    for epoch in range(CFG["epochs_phase1"]):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer,
                                    criterion, scaler, gpu_augment, train=True)
        _,       vl_acc = run_epoch(model, val_loader,   optimizer,
                                    criterion, scaler, gpu_augment, train=False)
        scheduler.step()
        print(f"[{epoch+1}/{CFG['epochs_phase1']}] "
              f"loss={tr_loss:.4f}  train={tr_acc:.3f}  val={vl_acc:.3f}")

    # fine-tune всей сети
    for param in model.parameters():
        param.requires_grad = True

    # разные lr для backbone и головы
    classifier_params = list(model.get_classifier().parameters())
    classifier_ids    = {id(p) for p in classifier_params}
    backbone_params   = [p for p in model.parameters()
                         if id(p) not in classifier_ids]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params,   "lr": CFG["lr_phase2"]},
        {"params": classifier_params, "lr": CFG["lr_phase2"] * 5},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CFG["epochs_phase2"], eta_min=1e-6
    )

    best_val_acc = 0.0
    print("\n=== Фаза 2: fine-tune всей сети ===")
    for epoch in range(CFG["epochs_phase2"]):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer,
                                    criterion, scaler, gpu_augment, train=True)
        _,       vl_acc = run_epoch(model, val_loader,   optimizer,
                                    criterion, scaler, gpu_augment, train=False)
        scheduler.step()
        print(f"[{epoch+1}/{CFG['epochs_phase2']}] "
              f"loss={tr_loss:.4f}  train={tr_acc:.3f}  val={vl_acc:.3f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save({
                "model_state": model.state_dict(),
                "class_names": class_names,
                "cfg":         CFG,
            }, "plant_disease_best.pth")
            print(f"  ✅ Сохранена лучшая модель: val_acc={vl_acc:.4f}")

    print(f"\n Лучший val_acc: {best_val_acc:.4f}")