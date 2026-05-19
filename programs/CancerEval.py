from PIL import Image
from .EfficientNetB3 import EfficientNetB3
from .EfficientNetB0 import EfficientNetB0
import torchvision.transforms as T
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class CancerEvaluate:
    def __init__(self, num_class: int, model_path: str, efficientb0:bool = False):
        self.efficientb0 = efficientb0
        self.model_path = model_path
        
        if efficientb0:
            self.model = EfficientNetB0()
            
        else:
            self.eval_augment = T.Compose([
                T.Resize((300, 300)),
                T.ToTensor(),
                T.Normalize([0.5]*3, [0.5]*3)
            ])
            self.model = EfficientNetB3(num_classes=num_class, dropout=0.4)
            self.model.load_state_dict(torch.load(model_path, map_location=device))
            self.model.to(device)
            self.model.eval()

    def predict(self, image_path: str, threshold: float = 0.5):
        if self.efficientb0:
            return self.model.predict_image(image_path=image_path, model_path=self.model_path, threshold=threshold)
            
        image = Image.open(image_path).convert("RGB")
        image = self.eval_augment(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = self.model(image)
            prob = torch.sigmoid(output).item()

        label = "No Cancer" if prob >= threshold else "Cancer"
        return label, prob