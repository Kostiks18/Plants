import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import timm

def get_inference_model(weights_path, device="cuda"):
    """
    Загружает веса и создает архитектуру модели.
    """
    print(f"Загрузка чекпоинта: {weights_path}...")
    checkpoint = torch.load(weights_path, map_location=device)
    
    CFG_saved = checkpoint["cfg"]
    class_names = checkpoint["class_names"]

    model = timm.create_model(
        CFG_saved["model_name"],
        pretrained=False, 
        num_classes=CFG_saved["num_classes"],
    )

    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)

    model.eval()
    
    return model, class_names, CFG_saved


def predict_image(image_path, model, class_names, img_size, device="cuda"):
    """
    Готовит изображение и делает предсказание.
    """
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Ошибка загрузки изображения {image_path}: {e}")
        return None, None, None

    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        with torch.autocast(device_type="cuda" if "cuda" in device else "cpu"):
            logits = model(input_tensor)
            probabilities = F.softmax(logits, dim=1)[0]

    confidence, predicted_idx = torch.max(probabilities, dim=0)
    
    pred_class = class_names[predicted_idx.item()]
    conf_percent = confidence.item() * 100
    
    return pred_class, conf_percent, probabilities

if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    WEIGHTS_PATH = "plant_disease_best.pth"

    TEST_IMAGE_PATH = "New Plant Diseases Dataset(Augmented)/test/TomatoBlight.png" 

    model, classes, saved_cfg = get_inference_model(WEIGHTS_PATH, device=DEVICE)
    
    print(f"Модель '{saved_cfg['model_name']}' успешно загружена!")
    print(f"Всего классов: {len(classes)}\n")

    pred_class, conf, all_probs = predict_image(
        image_path=TEST_IMAGE_PATH, 
        model=model, 
        class_names=classes, 
        img_size=saved_cfg["img_size"], 
        device=DEVICE
    )

    if pred_class is not None:
        print(f"Результат анализа фото: {TEST_IMAGE_PATH}\n\n")
        print(f"Болезнь / Класс: {pred_class}")
        print(f"Уверенность: {conf:.2f}%\n")
        
        print("Топ-3 похожих класса:")
        top_probs, top_indices = torch.topk(all_probs, 3)
        for i in range(3):
            idx = top_indices[i].item()
            cls_name = classes[idx]
            prob_percent = top_probs[i].item() * 100
            print(f" {i+1}. {cls_name:<30} | {prob_percent:5.2f}%")