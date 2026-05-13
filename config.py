CFG = {
    "model_name": "tf_efficientnetv2_s",
    "num_classes": 38,
    "img_size": 256,
    "batch_size": 128,
    "epochs_phase1": 5,
    "epochs_phase2": 15,
    "lr_phase1": 1e-3,
    "lr_phase2": 3e-4,
    "num_workers": 4,
    "device": "cuda",
    "data_dir": "./New Plant Diseases Dataset(Augmented)/",
}