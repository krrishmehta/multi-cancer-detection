from PIL import Image
import torchvision.transforms as T
import torch
import torch.nn as nn
import numpy as np
import random
import warnings
import json

warnings.filterwarnings('ignore')

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def image_loader(path):
    return Image.open(path).convert("RGB")


def seed_manual(seed:int=42):
    random.seed(seed)
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False    
seed_manual(42)


class Stem(nn.Module):
    def __init__(self,in_ch:int,kernel:int,filter:int,stride:int):
        super().__init__()
        
        padding = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_ch,
                      out_channels=filter,
                      kernel_size=kernel,
                      stride=stride,
                      padding=padding,
                      bias = False
                      ),
            nn.BatchNorm2d(filter),
            nn.SELU()
        )
        
    def forward(self,x):
        return self.conv(x)
    
    
class SqueezeAndExcitation(nn.Module):
    def __init__(self,in_ch,reduction:int=4):
        super().__init__()
        
        squeeze = in_ch // reduction
        
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch,squeeze,1),
            nn.SiLU(),
            nn.Conv2d(squeeze,in_ch,1),
            nn.Sigmoid()
        )
        
    def forward(self,x):
        return x*self.se(x)
    
    
class MBConv6(nn.Module):
    def __init__(self,in_ch:int,out_ch:int,kernel:int,stride:int,expansion_factor:int,use_se:bool):
        super().__init__()
        
        expand_channel = in_ch * expansion_factor
        padding = kernel // 2
        self.use_residual = (stride == 1 and in_ch == out_ch)
        
        layers = list()
        if expansion_factor != 1:
            layers.append(nn.Conv2d(in_ch,expand_channel,kernel_size=1,bias=False))
            layers.append(nn.BatchNorm2d(expand_channel))
            layers.append(nn.SiLU())
            
        layers.append(nn.Conv2d(expand_channel,expand_channel,kernel_size=kernel,stride=stride,padding=padding,groups=expand_channel,bias=False))
        layers.append(nn.BatchNorm2d(expand_channel))
        layers.append(nn.SiLU())
        
        if use_se:
            layers.append(SqueezeAndExcitation(expand_channel))
        
        layers.append(nn.Conv2d(expand_channel,out_ch,kernel_size=1,bias=False))
        layers.append(nn.BatchNorm2d(out_ch))
        
        self.mbconv6 = nn.Sequential(*layers)
        
    def forward(self,x):
        out = self.mbconv6(x)
        if self.use_residual:
            return x + out
        return out
    

class FeatureMap(nn.Module):
    def __init__(self,in_ch:int,out_ch:int,kernel:int,stride:int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch,out_ch,kernel,stride,bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU()
        )
        
        self.pool = nn.AdaptiveAvgPool2d(1)
    
    def forward(self,x):
        x = self.head(x)
        return self.pool(x).flatten(1)
    
 
class EfficientNetB3(nn.Module):
    def __init__(self,num_classes:int,dropout:float):
        super().__init__()
        self.num_classes = num_classes
        self.dropout = dropout
        self.stages = list()
        
        self.stem = Stem(in_ch=3,kernel=3,filter=40,stride=2)
        
        # Stage configuration:
        # (expansion, kernel, out_channels, repeats, stride_first)
        self.conv_config = [
            (1, 3, 24, 1, 1),   # Stage 1: MBConv1
            (6, 3, 32, 2, 2),   # Stage 2: MBConv6 x2, first uses stride 2
            (6, 5, 40, 3, 2),   # Stage 3: MBConv6 x3
            (6, 3, 80, 3, 2),   # Stage 4: MBConv6 x3
            (6, 5, 112, 5, 1),  # Stage 5: MBConv6 x5 (stride 1)
            (6, 5, 192, 5, 2),  # Stage 6: MBConv6 x5
            (6, 3, 320, 3, 1),  # Stage 7: MBConv6 x3
        ]
        
        in_ch = 40
        for exp, k, ch, rep, stride in self.conv_config:
            self.stages.append(MBConv6(in_ch,ch,k,stride,exp,use_se=True))
            in_ch = ch
            for _ in range(1,rep):
               self.stages.append(MBConv6(in_ch,ch,k,1,exp,use_se=True))
            
        self.convblock = nn.Sequential(*self.stages)
        self.features = FeatureMap(in_ch,1280,kernel=1,stride=1)
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(1280,num_classes)
        
    def forward(self,x):
        x = self.stem(x)
        x = self.convblock(x)
        x = self.features(x)
        x = self.dropout(x)
        x = self.classifier(x)
        return x        
        
class Evaluate:
    def __init__(self, model_config_name:str, num_class:int, model_path:str):
        self.eval_augment = T.Compose([
            T.Resize((300,300)),
            T.ToTensor(),
            T.Normalize([0.5]*3, [0.5]*3)
        ])
        
        self.model = EfficientNetB3(num_classes=num_class,dropout=0.4)
        self.model.load_state_dict(torch.load(model_path,map_location=device))
        self.model.to(device=device)
        
        with open(r"config\classes_idx.json",'r') as file:
            self.class_to_idx = json.load(file)  
        self.idx_to_class = {v: k for k, v in self.class_to_idx[model_config_name].items()}
        
    def predict(self,image_path:str,k:int=1):
        self.model.eval()
        image = Image.open(image_path).convert("RGB")
        image = self.eval_augment(image).unsqueeze(0).to(device)
        parameter = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        with torch.no_grad():
            output = self.model(image)
            prob = torch.softmax(output,dim=1)
            topk_prob, topk_pred_idx = torch.topk(prob,k=k)
            
            return [
                (self.idx_to_class[str(topk_pred_idx[0][i].item())], topk_prob[0][i].item())
                for i in range(k)
            ]
      

# if __name__ == "__main__":
#     print("1. Train\n2. Fine Tune\n3. Predict\n4. Cancer Detection")
#     choice = int(input("Enter your choice: "))
#     if choice == 1:
#         trainer = Trainer(num_classes=135,dropout=0.3)
#         trainer.train(checkpoint=False)
#     elif choice == 2:
#         finetune = FineTune(135, 0.4, 4)
#         finetune.finetune(15,10,"classifier")
#     elif choice == 4:
#         image_path = input("Enter image path: ")
#         finetune = CancerEvaluate(1, r"Final-Models\breast_mri_detect.pth")
#         label, prob = finetune.predict(image_path)
#         print(label, prob)
#     else:
#         image_path = input("Enter image path: ")
#         eval = Evaluate("liver_mri_classification", 2, r'liver_mri_detect.pth')
#         output = eval.predict(image_path)
#         for label, confidence in output:
#             print(f"Output: {label}  |  Confidence: {confidence*100:.4f}%")
