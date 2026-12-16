import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
import torch.optim as optim

import os
import glob
import random
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import transforms
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json


# ==================== CONFIGURATION ====================
# Directory paths
BASE_DIR = './GTSRB/GTSRB'
TRAIN_DIR = os.path.join(BASE_DIR, 'Training')
TEST_DIR = os.path.join(BASE_DIR, 'Final_Test', 'Images')

# Model and training hyperparameters
NUM_CLASSES = 43
BATCH_SIZE = 64
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ========================================================

# 定义 plot_training_curves 函数
def plot_training_curves(history, output_path='results/training_validation_curves.png'):
    """
    Plot and save training/validation loss and accuracy curves.
    """
    epochs = history['epochs']

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], marker='o', label='Train Loss')
    plt.plot(epochs, history['val_loss'], marker='o', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], marker='o', label='Train Accuracy')
    plt.plot(epochs, history['val_acc'], marker='o', label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training & Validation Accuracy')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved training curves to {output_path}")


def plot_confusion_matrix_image(labels, predictions, output_path='results/confusion_matrix.png'):
    """
    Plot and save confusion matrix from validation labels/predictions.
    """
    cm = confusion_matrix(labels, predictions, labels=range(NUM_CLASSES))

    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, cmap='Blues', square=True, cbar=True)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Validation Confusion Matrix (Best Epoch)')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix to {output_path}")


def visualize_saved_artifacts(history_path='results/training_history.json', model_path='model/best_model.pth'):
    """Generate training curves and confusion matrix from saved outputs without retraining."""
    if not os.path.exists(history_path):
        raise FileNotFoundError(f"Missing training history file: {history_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model checkpoint file: {model_path}")

    with open(history_path, 'r', encoding='utf-8') as f:
        history = json.load(f)

    plot_training_curves(history, output_path='results/training_validation_curves.png')

    train_transforms = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    train_set = GTSRBDataset(TRAIN_DIR, transform=train_transforms, mode='train')
    train_size = int(0.8 * len(train_set))
    val_size = len(train_set) - train_size
    _, val_set = random_split(train_set, [train_size, val_size])
    val_loader = DataLoader(dataset=val_set, batch_size=BATCH_SIZE, shuffle=False)

    model = CNN().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    criterion = nn.CrossEntropyLoss()
    _, _, val_predictions, val_labels = validation(model, val_loader, criterion)

    plot_confusion_matrix_image(val_labels, val_predictions, output_path='results/confusion_matrix.png')


# 数据加载
class GTSRBDataset(Dataset):
    def __init__(self, root_dir, transform = None, mode = 'train'):
        """
        Args:
            root_dir (str): Path to the dataset root directory
            mode (str): If 'train', load training data; else load test data
            transform (callable, optional): Optional transform to be applied on images
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode

        self.image_paths = []
        self.labels = []
        self.roi_coords = []

        if mode  == 'train':
            # for training: load images and labels from the class subfolders (00000-00042)
            for class_id in range(43):
                class_dir = os.path.join(root_dir,f"{class_id:05d}")
                
                if os.path.exists(class_dir):
                    #read csv file for ROI coordinates / sign region
                    csv_path = os.path.join(class_dir, f"GT-{class_id:05d}.csv")
                    with open(csv_path, 'r') as f:
                        #skip header line
                        lines = f.readlines()[1:] 

                        #read each line in the csv file
                        for line in lines:
                            parts = line.strip().split(";")
                            filename = parts[0]
                            width,height = int(parts[1]), int(parts[2])
                            x1,y1,x2,y2 = int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6])
                            class_label = int(parts[7])

                            #adding image paths, labels, and roi coords
                            image_path = os.path.join(class_dir, filename)
                            if os.path.exists(image_path):
                                self.image_paths.append(image_path)
                                self.labels.append(class_label)
                                self.roi_coords.append((x1,y1,x2,y2))
        #Load TEST DATA
        else:
            # for testing: load images from the test directory (no labels)
            test_image_paths = glob.glob(os.path.join(root_dir, "*.ppm"))
            self.image_paths = sorted(test_image_paths) #sort to ensure consistent order
    
    def __getitem__(self, index):
        # 添加getitem函数的相关内容
        img_paths = self.image_paths[index]
        
        #open image
        image = Image.open(img_paths).convert('RGB')

        #crop image using roi coords
        if self.mode == 'train':
            x1,y1,x2,y2 = self.roi_coords[index]
            image = image.crop((x1,y1,x2,y2))

        if self.transform:
            image = self.transform(image)

        if self.mode == 'train':
            label = self.labels[index]
            return image, label
        else:
            return image    
        
    def __len__(self):
        # 添加len函数的相关内容
        return len(self.image_paths)
        


# 构建模型
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # 定义模型的网络结构
        #BLock 1: Conv(3,64,3) -> BN -> ReLU -> MaxPool(2)
        self.conv1 = nn.Conv2d(3,64, kernel_size = 3, padding = 1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace = True)
        self.pool1 = nn.MaxPool2d(kernel_size = 2, stride = 2)

        #block 2: Conv(64,128,3) -> BN -> ReLU -> MaxPool(2)
        self.conv2 = nn.Conv2d(64,128, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU(inplace = True)
        self.pool2 = nn.MaxPool2d(kernel_size = 2, stride = 2)

        #block 3: Conv(128,256,3) -> BN -> ReLU -> MaxPool(2)
        self.conv3 = nn.Conv2d(128,256, kernel_size = 3, padding = 1)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU(inplace = True)
        self.pool3 = nn.MaxPool2d(kernel_size = 2, stride = 2)

        #after pooling: 32*32 -> 16*16 -> 8*8 -> 4*4
        #features = 256*4*4 = 4096

        #fully connected layers
        self.fc1 = nn.Linear(256*4*4, 512)
        self.relu_fc = nn.ReLU(inplace = True)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, NUM_CLASSES)

    def forward(self, x):
        # 定义模型前向传播的内容
        #Conv block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x) #32*32 -> 16*16

        #Conv block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x) #16*16 -> 8*8

        #Conv block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x) #8*8 -> 4*4

        # Flatten the tensor
        x = x.view(x.size(0), -1) #batch_size x 4096

        # Fully connected layers
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x #return raw logits 


# ==================== EVALUATION METRICS ====================
# 定义 compute_metrics 函数
def compute_metrics(predictions, labels, dataset_name="Validation"):
    """
    Compute comprehensive evaluation metrics
    """
    accuracy = accuracy_score(labels, predictions)
    precision_weighted = precision_score(labels, predictions, average='weighted', zero_division=0)
    recall_weighted = recall_score(labels, predictions, average='weighted', zero_division=0)
    f1_weighted = f1_score(labels, predictions, average='weighted', zero_division=0)
    
    precision_macro = precision_score(labels, predictions, average='macro', zero_division=0)
    recall_macro = recall_score(labels, predictions, average='macro', zero_division=0)
    f1_macro = f1_score(labels, predictions, average='macro', zero_division=0)
    
    return {
        'accuracy': accuracy * 100,
        'precision_weighted': precision_weighted * 100,
        'recall_weighted': recall_weighted * 100,
        'f1_weighted': f1_weighted * 100,
        'precision_macro': precision_macro * 100,
        'recall_macro': recall_macro * 100,
        'f1_macro': f1_macro * 100,
    }

def print_detailed_metrics(predictions, labels):
    """
    Print detailed classification metrics including per-class analysis
    """
    print(f"\n{'='*80}")
    print(f"DETAILED CLASSIFICATION METRICS")
    print(f"{'='*80}\n")
    
    metrics = compute_metrics(predictions, labels)
    
    print(f"Overall Metrics:")
    print(f"  Accuracy:           {metrics['accuracy']:.2f}%")
    print(f"  Precision (Weighted): {metrics['precision_weighted']:.2f}%")
    print(f"  Recall (Weighted):    {metrics['recall_weighted']:.2f}%")
    print(f"  F1-Score (Weighted):  {metrics['f1_weighted']:.2f}%")
    print(f"\n  Precision (Macro):  {metrics['precision_macro']:.2f}%")
    print(f"  Recall (Macro):     {metrics['recall_macro']:.2f}%")
    print(f"  F1-Score (Macro):   {metrics['f1_macro']:.2f}%")
    
    print(f"\n{'─'*80}")
    print(f"Per-Class Classification Report:")
    print(f"{'─'*80}\n")
    print(classification_report(labels, predictions, digits=3))
    
    # Compute per-class accuracy
    cm = confusion_matrix(labels, predictions, labels=range(NUM_CLASSES))
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    print(f"\n{'─'*80}")
    print(f"Per-Class Accuracy:")
    print(f"{'─'*80}\n")
    
    for class_id in range(NUM_CLASSES):
        acc = per_class_acc[class_id] * 100
        print(f"  Class {class_id:2d}: {acc:6.2f}%")
    
    # Find best and worst classes
    best_5_indices = np.argsort(per_class_acc)[-5:][::-1]
    worst_5_indices = np.argsort(per_class_acc)[:5]
    
    print(f"\n{'─'*80}")
    print(f"Top 5 Best Performing Classes:")
    print(f"{'─'*80}\n")
    for idx in best_5_indices:
        acc = per_class_acc[idx] * 100
        print(f"  Class {idx:2d}: {acc:6.2f}%")
    
    print(f"\n{'─'*80}")
    print(f"Top 5 Worst Performing Classes:")
    print(f"{'─'*80}\n")
    for idx in worst_5_indices:
        acc = per_class_acc[idx] * 100
        print(f"  Class {idx:2d}: {acc:6.2f}%")
    
    print(f"\n{'='*80}\n")
    
    return metrics

# ====================================================================

# 定义 train 函数
def train(model, train_loader, val_loader, criterion, optimizer, scheduler):

    best_val_acc = 0.0
    best_model_path = 'model/best_model.pth'
    best_predictions = None
    best_labels = None
    history = {
        'epochs': [],
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    print(f"\n{'='*70}")
    print(f"Starting Training...")
    print(f"Device: {DEVICE} | Epochs: {NUM_EPOCHS} | Batch Size: {BATCH_SIZE}")
    print(f"{'='*70}\n")

    for epoch in tqdm(range(NUM_EPOCHS), desc="Epochs"): 
        model.train() #设置模型为训练模式
        train_loss = 0.0
        train_correct = 0
        total = 0

        #progress bar
        progress_bar = tqdm(enumerate(train_loader), desc = f"Epoch {epoch+1}/{NUM_EPOCHS}", leave = False, total=len(train_loader))

        for batch_idx, (images, labels) in progress_bar:
            #move data to device (GPU or CPU)
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # statistics
            train_loss += loss.item() #sum of losses over the epoch
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})

        #validation after each epoch
        val_loss, val_acc, val_predictions, val_labels = validation(model, val_loader, criterion)

        #update learning rate after validation
        scheduler.step()

        #print epoch statistics
        epoch_loss = train_loss / len(train_loader)
        epoch_acc = (train_correct / total)*100
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Loss: {epoch_loss:.4f} | Train Accuracy: {epoch_acc:.2f}%")
        print(f"Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc:.2f}%")
        print(f"Current Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        print(f"{'-'*70}\n")

        history['epochs'].append(epoch + 1)
        history['train_loss'].append(float(epoch_loss))
        history['val_loss'].append(float(val_loss))
        history['train_acc'].append(float(epoch_acc))
        history['val_acc'].append(float(val_acc))

        #save best model based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_predictions = val_predictions
            best_labels = val_labels
            torch.save(model.state_dict(), best_model_path)
            print(f"✓ New best model saved with validation accuracy: {best_val_acc:.2f}%\n")

    #training completed
    print(f"\n{'='*70}")
    print(f"Training Completed!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"{'='*70}\n")
    
    # Print detailed metrics for best model
    if best_predictions is not None:
        print_detailed_metrics(best_predictions, best_labels)

    with open('results/training_history.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    print("Saved training history to results/training_history.json")

    plot_training_curves(history, output_path='results/training_validation_curves.png')
    if best_predictions is not None:
        plot_confusion_matrix_image(best_labels, best_predictions, output_path='results/confusion_matrix.png')
    
    return best_predictions, best_labels


# 定义 validation 函数
def validation(model, val_loader, criterion):
    model.eval() #设置模型为评估模式
    val_correct = 0
    total = 0
    val_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validating", leave=False)
        for images, labels in progress_bar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            
            # Collect predictions and labels for metrics
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
   
    val_acc = (val_correct / total)*100
    avg_val_loss = val_loss / len(val_loader)
    
    return avg_val_loss, val_acc, all_predictions, all_labels

# 定义 test 函数
def test(model, test_loader):
    # 将预测结果写入txt文件中
    print(f"\n{'='*70}")
    print(f"Starting Testing...")
    print(f"{'='*70}\n")

    best_model_path = 'model/best_model.pth'
    model.load_state_dict(torch.load(best_model_path))
    model.eval() #设置模型为评估模式

    predictions = []

    with torch.no_grad():
        for images in tqdm(test_loader, desc="Testing"):
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            predictions.extend(predicted.cpu().numpy())
    
    #write predictions to txt file
    output_file = 'results/test_predictions.txt'
    with open(output_file, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")
    
    print(f"Testing completed. Predictions saved to {output_file}.")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    
    # Define transform pipelines
    train_transforms = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    eval_transforms = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Build datasets using configuration constants
    print("Loading datasets...")
    train_set = GTSRBDataset(TRAIN_DIR, transform=train_transforms, mode='train')
    test_set = GTSRBDataset(TEST_DIR, transform=eval_transforms, mode='test')
    
    print(f"✓ Training set size: {len(train_set)} images")
    print(f"✓ Test set size: {len(test_set)} images")
    
    # Split training data into train/validation (80%/20%)
    train_size = int(0.8 * len(train_set))
    val_size = len(train_set) - train_size
    train_set, val_set = random_split(train_set, [train_size, val_size])
    
    print(f"✓ Training split: {train_size} (80%) | Validation split: {val_size} (20%)")
    
    # Build DataLoaders
    train_loader = DataLoader(dataset=train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(dataset=val_set, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(dataset=test_set, batch_size=BATCH_SIZE, shuffle=False)

    print(f"✓ DataLoaders created: train={len(train_loader)} | val={len(val_loader)} | test={len(test_loader)} batches")

    # Initialize model
    model = CNN().to(DEVICE)
    
    print(f"\nModel Summary:")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Define loss function
    criterion = nn.CrossEntropyLoss()

    # Define optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # Define learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)

    print(f"\n✓ All components initialized successfully!\n")

    # Model training
    best_predictions, best_labels = train(model, train_loader, val_loader, criterion, optimizer, scheduler)

    # Test and generate predictions
    test(model, test_loader)
    
    # Visualize training curves and confusion matrix from saved artifacts
    visualize_saved_artifacts(history_path='results/training_history.json', model_path='model/best_model.pth')