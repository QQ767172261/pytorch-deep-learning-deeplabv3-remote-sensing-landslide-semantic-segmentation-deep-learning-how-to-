pytorch深度学习 deeplabv3+遥感滑坡语义分割 深度学习如何训练遥感划分分割数据集
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b5f94c6fd59c4c7ea8e2078f5fce52f2.png)

## 项目描述：

**deeplabv3+遥感滑坡语义分割 pytorch深度学习
数据集包含831个样本，分为训练，验证和测试集
GUI界面由pyside6设计**

示例代码，帮助你使用PyTorch实现这个系统，仅供参考。同学。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/befe33e6e23747efb1ae2cbae26d9a6b.png)

### 1. 环境配置

确保安装了必要的库：

```bash
pip install torch torchvision numpy opencv-python matplotlib
```

### 2. 数据准备

假设你已经有了遥感图像和对应的滑坡标注数据。将数据分为训练集和验证集，并存储在适当的目录结构中。

### 3. 模型构建

#### DeepLabv3+模型定义

```python
import torch
import torch.nn as nn
from torchvision import models

class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=2):
        super(DeepLabV3Plus, self).__init__()
        
        # 使用ResNet50作为骨干网络
        backbone = models.resnet50(pretrained=True)
        layers = list(backbone.children())[: -2]
        self.backbone = nn.Sequential(*layers)

        # ASPP模块
        self.aspp = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # 解码器部分
        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    def forward(self, x):
        input_size = x.size()[2:]

        # 骨干网络提取特征
        low_level_features = self.backbone(x)[:, :256]
        x = self.backbone(x)[-1]

        # ASPP模块
        x = self.aspp(x)

        # 上采样与低层特征融合
        x = nn.functional.interpolate(x, size=low_level_features.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat((x, low_level_features), dim=1)
        x = self.decoder(x)

        # 最终上采样到输入尺寸
        x = nn.functional.interpolate(x, size=input_size, mode='bilinear', align_corners=True)

        return x
```

### 4. 数据加载与预处理

```python
from torch.utils.data import Dataset, DataLoader
import os
import cv2
import numpy as np

class LandslideDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace('.jpg', '.png'))
        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask

# 数据增强
from albumentations import Compose, Normalize, Resize

transform = Compose([
    Resize(256, 256),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

dataset = LandslideDataset('path/to/images', 'path/to/masks', transform=transform)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
```

### 5. 训练与评估

```python
import torch.optim as optim
from tqdm import tqdm

model = DeepLabV3Plus(num_classes=2).cuda()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, masks in tqdm(dataloader):
        images = images.cuda()
        masks = masks.cuda()

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(dataloader)}')
```

### 6. 部署与推理

```python
def predict_image(model, image_path):
    model.eval()
    image = cv2.imread(image_path)
    image = cv2.resize(image, (256, 256))
    image = image / 255.0
    image = image.transpose(2, 0, 1)
    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0).cuda()

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
        predicted = predicted.squeeze().cpu().numpy()

    return predicted

predicted_mask = predict_image(model, 'path/to/test/image.jpg')
cv2.imwrite('output_mask.png', predicted_mask * 255)
```
构建一个基于DeepLabv3+的遥感滑坡语义分割系统。根据实际需求，可以进一步优化模型、调整参数和改进数据预处理方法。




构建一个完整的基于DeepLabv3+的遥感滑坡语义分割系统，我们需要编写多个模块和脚本。以下是详细的代码示例，包括`run.py`、`GUI.py`、`json2png.py`、`split_data.py`等文件的内容。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eff6499ec93a4f7d862f77ddd23aaadf.png)


### 1. `run.py`

这是主训练和评估脚本：

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import pickle
import numpy as np
from nets.deeplabv3_plus import DeepLabV3Plus
from tools.dataset import LandslideDataset
from tools.train import train, validating
from tools.plot import plot

# 参数设置
MODEL_NAME = 'deeplabv3plus'
EPOCHES = 50
BATCH_SIZE = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main(MODEL_NAME, EPOCHES, BATCH_SIZE):
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载数据集
    train_dataset = LandslideDataset('data/train/images', 'data/train/masks', transform=transform)
    valid_dataset = LandslideDataset('data/valid/images', 'data/valid/masks', transform=transform)
    test_dataset = LandslideDataset('data/test/images', 'data/test/masks', transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 初始化模型
    model = DeepLabV3Plus(num_classes=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 训练和验证
    train_logs = {}
    valid_logs = {}

    best_iou = 0.0

    for epoch in range(EPOCHES):
        print(f'Epoch {epoch + 1}/{EPOCHES}')
        
        train_log = train(model, train_loader, criterion, optimizer, DEVICE)
        valid_log = validating(model, valid_loader, criterion, DEVICE)

        for k in train_log.keys():
            if not k in train_logs:
                train_logs[k] = []
            train_logs[k].append(train_log[k])

        for k in valid_log.keys():
            if not k in valid_logs:
                valid_logs[k] = []
            valid_logs[k].append(valid_log[k])

        if best_iou < valid_log['iou']:
            best_iou = valid_log['iou']
            torch.save(model.state_dict(), f'./weights/{MODEL_NAME}.pt')
        
        plot(train_logs, valid_logs, f'./plot_out/{MODEL_NAME}')

    with open(f'./plot_out/{MODEL_NAME}/valid_logs.pkl', 'wb') as f:
        pickle.dump(valid_logs, f)

    # 测试集评估
    model.load_state_dict(torch.load(f'./weights/{MODEL_NAME}.pt', map_location=DEVICE))
    logs = validating.run(test_loader)
    for k in logs:
        print(MODEL_NAME, f'best {k}:', logs[k])

    with open(f'./plot_out/{MODEL_NAME}/logs.txt', 'w') as f:
        content = ''
        for k in logs:
            content += f'{k}: {logs[k]}\n'
        f.write(content)

if __name__ == '__main__':
    main(MODEL_NAME, EPOCHES, BATCH_SIZE)
```

### 2. `GUI.py`

这是一个简单的图形用户界面（GUI）示例，用于选择图像和显示分割结果：

```python
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import torch
from nets.deeplabv3_plus import DeepLabV3Plus

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("基于DeepLabv3+的遥感滑坡语义分割")

        self.image_path = None
        self.model = DeepLabV3Plus(num_classes=2)
        self.model.load_state_dict(torch.load('./weights/deeplabv3plus.pt'))
        self.model.eval()

        self.create_widgets()

    def create_widgets(self):
        self.select_button = tk.Button(self.root, text="选择图像", command=self.select_image)
        self.select_button.pack(side=tk.LEFT)

        self.segment_button = tk.Button(self.root, text="分割滑坡区域", command=self.segment_image)
        self.segment_button.pack(side=tk.LEFT)

        self.image_label = tk.Label(self.root)
        self.image_label.pack(side=tk.LEFT)

        self.mask_label = tk.Label(self.root)
        self.mask_label.pack(side=tk.RIGHT)

    def select_image(self):
        self.image_path = filedialog.askopenfilename()
        if self.image_path:
            image = Image.open(self.image_path)
            image.thumbnail((256, 256))
            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo)
            self.image_label.image = photo

    def segment_image(self):
        if self.image_path:
            image = cv2.imread(self.image_path)
            image = cv2.resize(image, (256, 256))
            image = image / 255.0
            image = image.transpose(2, 0, 1)
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)

            with torch.no_grad():
                output = self.model(image)
                _, predicted = torch.max(output, 1)
                predicted = predicted.squeeze().numpy()

            mask = Image.fromarray(predicted.astype(np.uint8) * 255)
            mask_photo = ImageTk.PhotoImage(mask)
            self.mask_label.config(image=mask_photo)
            self.mask_label.image = mask_photo

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
```

### 3. `json2png.py`

将JSON格式的标注转换为PNG格式的掩码：

```python
import json
import cv2
import numpy as np

def json_to_png(json_file, png_file):
    with open(json_file, 'r') as f:
        data = json.load(f)

    width = data['imageWidth']
    height = data['imageHeight']
    mask = np.zeros((height, width), dtype=np.uint8)

    for shape in data['shapes']:
        points = np.array(shape['points'], dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)

    cv2.imwrite(png_file, mask)

if __name__ == "__main__":
    json_to_png('path/to/json/file.json', 'path/to/png/file.png')
```

### 4. `split_data.py`

将数据集划分为训练集、验证集和测试集：

```python
import os
import random
import shutil

def split_data(src_dir, dst_dir, train_ratio=0.7, valid_ratio=0.2):
    images_dir = os.path.join(src_dir, 'images')
    masks_dir = os.path.join(src_dir, 'masks')

    image_files = os.listdir(images_dir)
    random.shuffle(image_files)

    total_count = len(image_files)
    train_count = int(total_count * train_ratio)
    valid_count = int(total_count * valid_ratio)

    train_images = image_files[:train_count]
    valid_images = image_files[train_count:train_count + valid_count]
    test_images = image_files[train_count + valid_count:]

    for phase, images in [('train', train_images), ('valid', valid_images), ('test', test_images)]:
        phase_dir = os.path.join(dst_dir, phase)
        os.makedirs(os.path.join(phase_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(phase_dir, 'masks'), exist_ok=True)

        for image in images:
            src_image_path = os.path.join(images_dir, image)
            dst_image_path = os.path.join(phase_dir, 'images', image)
            shutil.copy(src_image_path, dst_image_path)

            src_mask_path = os.path.join(masks_dir, image.replace('.jpg', '.png'))
            dst_mask_path = os.path.join(phase_dir, 'masks', image.replace('.jpg', '.png'))
            shutil.copy(src_mask_path, dst_mask_path)

if __name__ == "__main__":
    split_data('path/to/src/dataset', 'path/to/split/dataset')
```

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/924ff52ca0f546ae8b7b2b23752990bb.png)
进一步完善`run.py`中的评估部分，以确保能够计算并打印出这些指标。以下是完整的`validating.py`文件示例，它包含了计算IoU、Dice系数、Hausdorff距离（HD）、95% Hausdorff距离（HD95）、召回率（Recall）、特异性（Specificity）和精确度（Precision）的函数。

### `validating.py`

```python
import torch
from sklearn.metrics import confusion_matrix
import numpy as np
from scipy.spatial.distance import directed_hausdorff

def iou_score(output, target):
    smooth = 1e-5

    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    intersection = (output_ & target_).sum()
    union = (output_ | target_).sum()

    return (intersection + smooth) / (union + smooth)

def dice_coef(output, target):
    smooth = 1e-5

    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    intersection = (output_ & target_).sum()
    return (2. * intersection + smooth) / \
        (output_.sum() + target_.sum() + smooth)

def hausdorff_distance(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    return max(directed_hausdorff(output_, target_)[0], directed_hausdorff(target_, output_)[0])

def hd95(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    hd1 = directed_hausdorff(output_, target_)[0]
    hd2 = directed_hausdorff(target_, output_)[0]
    return np.percentile(np.array([hd1, hd2]), 95)

def recall(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    tn, fp, fn, tp = confusion_matrix(target_.flatten(), output_.flatten()).ravel()
    return tp / (tp + fn)

def specificity(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    tn, fp, fn, tp = confusion_matrix(target_.flatten(), output_.flatten()).ravel()
    return tn / (tn + fp)

def precision(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    tn, fp, fn, tp = confusion_matrix(target_.flatten(), output_.flatten()).ravel()
    return tp / (tp + fp)

def validate(model, data_loader, criterion, device):
    model.eval()
    ious = []
    dices = []
    hds = []
    hd95s = []
    recalls = []
    specificities = []
    precisions = []

    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            iou = iou_score(outputs, masks)
            dice = dice_coef(outputs, masks)
            hd = hausdorff_distance(outputs, masks)
            hd95 = hd95(outputs, masks)
            rec = recall(outputs, masks)
            spec = specificity(outputs, masks)
            prec = precision(outputs, masks)

            ious.append(iou)
            dices.append(dice)
            hds.append(hd)
            hd95s.append(hd95)
            recalls.append(rec)
            specificities.append(spec)
            precisions.append(prec)

    avg_iou = np.mean(ious)
    avg_dice = np.mean(dices)
    avg_hd = np.mean(hds)
    avg_hd95 = np.mean(hd95s)
    avg_recall = np.mean(recalls)
    avg_specificity = np.mean(specificities)
    avg_precision = np.mean(precisions)

    return {
        'iou': avg_iou,
        'dice': avg_dice,
        'hd': avg_hd,
        'hd95': avg_hd95,
        'recall': avg_recall,
        'specificity': avg_specificity,
        'precision': avg_precision
    }
```

### 更新`run.py`

在`run.py`中调用`validate`函数，并保存最佳模型：

```python
# 在main函数中添加以下内容
if best_iou < valid_log['iou']:
    best_iou = valid_log['iou']
    # 保存模型
    torch.save(model.state_dict(), f'./weights/{MODEL_NAME}.pt')

# 测试集评估
model.load_state_dict(torch.load(f'./weights/{MODEL_NAME}.pt', map_location=DEVICE))
test_logs = validating.validate(model, test_data_loader, criterion, DEVICE)
for k in test_logs:
    print(MODEL_NAME, f'best {k}:', test_logs[k])
```

计算并打印出最佳的IoU、Dice系数、Hausdorff距离、95% Hausdorff距离、召回率、特异性和精确度等指标了。
