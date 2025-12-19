# パッケージのimport
import glob
import os.path as osp
import random
import numpy as np
import json
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
# %matplotlib inline

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision
from torchvision import models, transforms

#乱数シード設定
torch.manual_seed(1234)
np.random.seed(1234)
random.seed(1234)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False

from utils.dataloader_image_classification import ImageTransform, make_datapath_list, HymenopteraDataset


#モデルを学習させる関数を作成
def train_model(net, dataloaders_dict, criterion, optimizer, num_epochs):
    #初期設定
    #GPUが使えるかを確認
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
    
    #NWをGPUへ
    net.to(device)
    
    #NWがある程度固定であれば高速化させる
    torch.backends.cudnn.benchmark = True
    
    #epochのループ
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-------------------")
        
        #epochごとの学習と検証のループ
        for phase in ["train", "val"]:
            if phase == "train":
                net.train() #モデルを訓練モードに
            elif phase == "val":
                net.eval()  #モデルを検証モードに
        
            epoch_loss = 0.0  #epochの損失和
            epoch_corrects = 0#epochの正解数
            
            #未学習時の検証性能を確かめるため、epoch=0の訓練は省略
            if epoch==0 and phase=="train":
                continue
            
            #データローダからミニバッチを取り出すループ
            for inputs, labels in tqdm(dataloaders_dict[phase]):
                #GPUが使えるならGPUにデータを送る
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                #optimizerを初期化
                optimizer.zero_grad() #前のミニバッチで計算された勾配をゼロに戻す
                
                #forwardの計算
                with torch.set_grad_enabled(phase == "train"):
                    outputs = net(inputs)
                    loss = criterion(outputs, labels) #損失を計算, outputs: shape (batch_size, num_classes), labels: shape (batch_size,)
                    _, preds = torch.max(outputs, 1) #ラベルを予測, preds:最大スコアの 位置（= クラス番号）
                    
                    #訓練時はバックプロパゲーション
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                    
                    #結果の計算
                    epoch_loss += loss.item() * inputs.size(0)#lossの合計を更新
                    #正解数の合計を更新
                    epoch_corrects += torch.sum(preds == labels.data)
            
            #epochごとのlossと正解値を表示
            epoch_loss = epoch_loss / len(dataloaders_dict[phase].dataset)
            epoch_acc = epoch_corrects.double() / len(dataloaders_dict[phase].dataset)
            print(f"{phase} Loss: {epoch_loss :.4f} Acc: {epoch_acc :.4f}")


#画像へのファイルリストを作成
train_list = make_datapath_list(phase="train")
val_list   = make_datapath_list(phase="val")

#Datasetを作成
size = 244
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)
train_dataset = HymenopteraDataset(file_list=train_list, transform=ImageTransform(size, mean, std), phase='train')
val_dataset   = HymenopteraDataset(file_list=val_list,   transform=ImageTransform(size, mean, std), phase='val')

#DataLoaderの作成
batch_size = 32
train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader   = torch.utils.data.DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

#辞書型にまとめる
dataloaders_dict = {"train": train_dataloader, "val": val_dataloader}

#学習済vgg16をLoad
#vgg16のインスタンスを作成
use_pretrained = True
net = models.vgg16(pretrained=use_pretrained)

#最後の出力ユニットを2クラスに付け替え
net.classifier[6] = nn.Linear(in_features=4096, out_features=2)
#訓練モードに
net.train()
# print(net)
print("ネットワーク設定完了: 学習済みの重みをロードし、訓練モードに設定しました")

#Loss
criterion = nn.CrossEntropyLoss()

#finetuningで学習させるパラメータを、学習率ごとにまとめる
params_to_update_1 = []
params_to_update_2 = []
params_to_update_3 = []

#学習させる層のパラメータ名を指定
update_param_names_1 = ["features"]
update_param_names_2 = [
    "classifier.0.weight", "classifier.0.bias", 
    "classifier.3.weight", "classifier.3.bias", 
]
update_param_names_3 = [
    "classifier.6.weight", "classifier.6.bias", 
]

#パラメータごとに各リストに格納
for name, param in net.named_parameters():
    if update_param_names_1[0] in name:
        param.requires_grad = True
        params_to_update_1.append(param)
        print("params_to_update_1に格納:", name)
    
    elif name in update_param_names_2:
        param.requires_grad = True
        params_to_update_2.append(param)
        print("params_to_update_2に格納:", name)
    
    elif name in update_param_names_3:
        param.requires_grad = True
        params_to_update_3.append(param)
        print("params_to_update_3に格納:", name)
    
    else:
        param.requires_grad = False
        print("勾配計算なし。学習しない:", name)

#最適化手法の設定
optimizer = optim.SGD([
    {"params": params_to_update_1, "lr": 1e-4},
    {"params": params_to_update_2, "lr": 5e-4},
    {"params": params_to_update_3, "lr": 1e-3},
])

#学習と検証を実行
num_epochs = 2
train_model(net, dataloaders_dict, criterion, optimizer, num_epochs=num_epochs)

