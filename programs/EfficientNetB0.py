import os
import cv2
import random
import numpy as np
from PIL import Image
from collections import Counter
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

import torchvision.transforms as T
from torchvision.datasets import DatasetFolder
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
dataset_path = None

def image_loader(path):
    # Read grayscale ultrasound image
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.fastNlMeansDenoising(img)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    img = clahe.apply(img)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(img)


class EfficientNetB0:
    def __init__(self):
        self.train_transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomRotation(10),
            T.RandomApply([
                T.GaussianBlur(kernel_size=3)
            ], p=0.2),
            T.ColorJitter(
                brightness=0.1,
                contrast=0.1
            ),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.val_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.model = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        )

        # Binary Classification
        self.model.classifier[1] = nn.Linear(1280, 1)

        self.model = self.model.to(device)
        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1e-4,
            weight_decay=1e-4
        )

    def __dataset__(self):
        self.dataset = DatasetFolder(
            root=dataset_path,
            loader=image_loader,
            extensions=("png", "jpg", "jpeg", "tif"),
            transform=self.train_transform
        )

        print("\nClass Mapping:")
        print(self.dataset.class_to_idx)

        train_size = int(len(self.dataset) * 0.9)
        val_size = len(self.dataset) - train_size

        generator = torch.Generator().manual_seed(42)

        train_dataset, val_dataset = random_split(
            self.dataset,
            [train_size, val_size],
            generator=generator
        )

        # Validation transform
        val_dataset.dataset.transform = self.val_transform
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=16,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=16,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

    def train_one_epoch(self):
        self.model.train()
        running_loss = 0
        correct = 0
        total = 0

        for images, labels in self.train_loader:

            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()

            # Prediction
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        accuracy = 100 * correct / total
        return running_loss / len(self.train_loader), accuracy

    def validate(self):
        self.model.eval()
        running_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        accuracy = 100 * correct / total
        return running_loss / len(self.val_loader), accuracy
    
    def train(self):
        epochs = 20
        best_acc = 0

        for epoch in tqdm(range(epochs)):
            train_loss, train_acc = self.train_one_epoch()
            val_loss, val_acc = self.validate()
            print(f"\nEpoch [{epoch+1}/{epochs}]")
            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2f}%"
            )
            print(
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2f}%"
            )
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(
                    self.model.state_dict(),
                    "best_liver_us_b0_2.pth"
                )
                print("Best Model Saved!")

        print("\nTraining Complete!")
        print("Best Validation Accuracy:", best_acc)

    def predict_image(self, image_path:str, model_path:str, threshold:float = 0.5):
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model = self.model.to(device)
        self.model.eval()
        
        image = image_loader(image_path)
        image = self.val_transform(image)
        image = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = self.model(image)
            prob = torch.sigmoid(output).item()

        if prob > threshold:
            return "No cancer"
        else:
            return "Cancer"