from torch.utils.data import DataLoader
from torchvision.datasets import DatasetFolder
from PIL import Image
from torch.optim import AdamW, lr_scheduler
from tqdm import tqdm
from .EfficientNetB3 import EfficientNetB3
import torch
import torch.nn as nn
import torchvision.transforms as T
import random
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'

pretrain_model_path = r"Final-Models\efficientnet_b3_pretrained.pth"
finetune_dataset_path = r"datasets_clean"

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

class Trainer:
    def __init__(self,num_classes:int,dropout:float):
        self.train_augment = T.Compose([
            T.Resize((300,300)),
            T.RandomVerticalFlip(),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2,
                          contrast=0.2,
                          saturation=0.2),
            T.RandomResizedCrop(300, scale=(0.7,1.0)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ), 
        ])
        
        self.val_augment = T.Compose([
            T.Resize((300,300)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def train(self,checkpoint:bool, dataset_path:str):
        print("Dataset Loading...")
        dataset = DatasetFolder(dataset_path,loader=image_loader,extensions=("jpg","png","jpeg","tif"),transform=self.train_augment)
        
        train_size = int(0.96 * len(dataset))
        val_size = len(dataset) - train_size
        
        generator = torch.Generator().manual_seed(42)
        train_data, val_data = torch.utils.data.random_split(dataset,lengths=[train_size,val_size],generator=generator)
        val_data.dataset.transform = self.val_augment
        
        train_loader = DataLoader(train_data,batch_size=64,shuffle=True,num_workers=4,pin_memory=True,worker_init_fn=lambda id: seed_manual(42))
        val_loader = DataLoader(val_data,batch_size=64,shuffle=True,num_workers=4,pin_memory=True,worker_init_fn=lambda id: seed_manual(42))
        
        model = EfficientNetB3(num_classes=135,dropout=0.3)
        model.to(device)

        print("Model Initialized...")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer,T_max=80)

        print("Training Starting...")

        scaler = torch.cuda.amp.GradScaler()
        
        if checkpoint:
            checkpoint = torch.load("best_model.pth", map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
        else:
            start_epoch = 0
        
        for epoch in range(start_epoch,80):
            model.train()
            epoch_loss = 0
            
            for images, labels in tqdm(train_loader):
                images, labels = images.to(device), labels.to(device)

                with torch.cuda.amp.autocast(dtype=torch.float16):
                    output = model(images)
                    loss = criterion(output,labels)
                
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                epoch_loss += loss.item()
                
            scheduler.step()

            print(f"EPOCH {epoch+1}/{80} | TRAIN LOSS: {epoch_loss / len(train_loader):.4f}")
        
            if (epoch+1)%5 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict()
                }, "best_model.pth")
                
                
            model.eval()
            correct,total = 0,0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    
                    output = model(images)
                    _, pred = torch.max(output, dim=1)
                    
                    total += labels.size(0)
                    correct += (pred == labels).sum().item()
                    
            val_acc = 100*correct/total
            print(f"VAL ACCURACY: {val_acc:.2f}%")
        
        torch.save(model.state_dict(), pretrain_model_path)
        print("NORMAL PRETRAINING COMPLETED SUCCESSFULLY!")