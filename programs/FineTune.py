from torch.utils.data import DataLoader
from torchvision.datasets import DatasetFolder
from PIL import Image
from torch.optim import AdamW, lr_scheduler
from tqdm import tqdm
from collections import Counter
from .EfficientNetB3 import EfficientNetB3
import torchvision.transforms as T
import torch
import torch.nn as nn
import copy
import random
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'
finetune_dataset_path = r"datasets_clean"
pretrain_model_path = r"Final-Models\efficientnet_b3_pretrained.pth"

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

class FineTune:
    def __init__(self,old_num_classes:int, dropout:float, new_num_classes:int, finetune_model_path:str):
        self.train_augment = T.Compose([
            T.Resize((300,300)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ToTensor(),
            T.Normalize([0.5]*3, [0.5]*3)
        ])
        
        self.val_augment = T.Compose([
            T.Resize((300,300)),
            T.ToTensor(),
            T.Normalize([0.5]*3, [0.5]*3)
        ])
        
        dataset = DatasetFolder(finetune_dataset_path,image_loader,("png","jpg","tif","jpeg"),self.train_augment)
        print(dataset.class_to_idx)
        self.class_counts = Counter(dataset.targets)
        
        train_size = int(len(dataset) * 0.90)
        val_size = len(dataset) - train_size
        
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = torch.utils.data.random_split(dataset,lengths=[train_size,val_size],generator=generator)
        val_dataset.dataset.transform = self.val_augment
        
        self.train_dataset = DataLoader(train_dataset,batch_size=64,shuffle=True, pin_memory=True, num_workers=4, worker_init_fn=lambda id: seed_manual(42))
        self.val_dataset = DataLoader(val_dataset,batch_size=64, shuffle=False, pin_memory=True, num_workers=4, worker_init_fn=lambda id: seed_manual(42))
        
        self.model = EfficientNetB3(old_num_classes, dropout)
        self.model.load_state_dict(torch.load(pretrain_model_path))
        self.model.classifier = torch.nn.Linear(1280, new_num_classes)
        self.model.to(device)
        
        for param in self.model.parameters():
            param.requires_grad = False
            
        for param in self.model.classifier.parameters():
            param.requires_grad = True
            
        self.best_acc = 0
        self.best_model = copy.deepcopy(self.model.state_dict())
        
        self.finetune_model_path = finetune_model_path
        
        
    def __stage_train__(self, dataset:DataLoader, criterion:nn.CrossEntropyLoss, optimizer:AdamW, scheduler:lr_scheduler.CosineAnnealingLR):
        self.model.train()
        total_loss = 0
        scaler = torch.cuda.amp.GradScaler()
        
        for images, labels in dataset:
            images, labels = images.to(device), labels.to(device)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                output = self.model(images)
                loss = criterion(output,labels)
                
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
                
            total_loss += loss.item()   
        scheduler.step()
        return total_loss/len(dataset)
    
    
    def __stage_evaluate__(self, dataset:DataLoader):
        self.model.eval()
        total = 0
        correct = 0
        with torch.no_grad():
            for images, labels in dataset:
                images, labels = images.to(device), labels.to(device)
                
                output = self.model(images)
                _, pred = torch.max(output, dim=1)
                
                total += labels.size(0)
                correct += (pred == labels).sum().item()
                
        return (correct/total)*100
    
    
    def __weights__(self, loss_fn:object) -> list:
        if isinstance(loss_fn,nn.CrossEntropyLoss):
            target = np.array(list(self.class_counts.values()))
            weights = np.sum(target)/(len(target)*target)
            return torch.tensor(weights, dtype=torch.float16).to(device)
        
        elif isinstance(loss_fn, nn.BCEWithLogitsLoss):
            target = np.array(list(self.class_counts.values()))
            pos_weights = np.max(target)/np.min(target)
            return torch.tensor([pos_weights], dtype=torch.float16).to(device)
        
    
    def finetune(self, epochs_stage1:int, epochs_stage2:int, type:str=["classifier","detection"]):
        if type == "classifier" and isinstance(type,str):
            weights = self.__weights__(nn.CrossEntropyLoss())
            criterion = nn.CrossEntropyLoss(weight=weights)
            
        elif type == "detection" and isinstance(type,str):
            pos_weights = self.__weights__(nn.BCEWithLogitsLoss())
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
            
        else:
            print("Error: enter type attribute")
            SystemExit()
        
        optimizer = AdamW(self.model.classifier.parameters(),lr=1e-3)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer,T_max=10)
        
        print(f"Stage 1 Fine-Tuning started")
        for epoch in tqdm(range(epochs_stage1)):
            train_loss = self.__stage_train__(self.train_dataset, criterion, optimizer, scheduler)
            val_acc = self.__stage_evaluate__(self.val_dataset)
            
            print(f"Epoch {epoch+1}/{epochs_stage1} | Loss: {train_loss:.4f} | Val Accuracy: {val_acc:.4f}")
            
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.best_model = copy.deepcopy(self.model.state_dict())
                
        self.model.load_state_dict(self.best_model)
        self.best_acc = 0
        
        for name, param in self.model.named_parameters():
            if (
                'classifier' in name
            ):
                param.requires_grad = True
            else:
                param.requires_grad = False
                
        optimizer = AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=1e-4) 
        print("Stage 2 Fine-Tuning started")
        for epoch in tqdm(range(epochs_stage2)):
            train_loss = self.__stage_train__(self.train_dataset, criterion, optimizer, scheduler)
            val_acc = self.__stage_evaluate__(self.val_dataset)
            
            print(f"Epoch {epoch+1}/{epochs_stage2} | Loss: {train_loss:.4f} | Val Accuracy: {val_acc:.4f}")
            
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.best_model = copy.deepcopy(self.model.state_dict())
        
        self.model.load_state_dict(self.best_model)
        torch.save(self.model.state_dict(),self.finetune_model_path)
        print("Model saved successfully")