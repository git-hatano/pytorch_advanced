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


class ImageTransform():
    '''
    入力画像の前処理を行うクラス.訓練時と推論時で処理が異なる
    画像サイズをリサイズし、色を標準化
    訓練時は、RandomResizedCropとRandomHorizonalFlipでデータオーギュメント
    
    Attributes
    --------------
    resize: int
        リサイズ先の画像の大きさ
    mean: (R, G, B)
        各色チャンネルの平均値
    std: (R, G, B)
        各色チャンネルの標準偏差
    '''
    def __init__(self, resize, mean, std):
        self.data_transform = {
            "train": transforms.Compose([
                transforms.RandomResizedCrop(resize, scale=(0.5, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ]),
            "val"  : transforms.Compose([
                transforms.Resize(resize),
                transforms.CenterCrop(resize),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]),
        }
    
    def __call__(self, img, phase="train"):
        '''
        Parameters
        --------------
        phase: "train" or "val"
            前処理のモードを指定
        '''
        return self.data_transform[phase](img)


def test_ImageTransform():
    #load image
    image_file_path = '/Users/kazu/Documents/workspace/pytorch_advanced/1_image_classification/data/goldenretriever-3724972_640.jpg'
    img = Image.open(image_file_path)
    plt.imshow(img)
    plt.show()
    
    #preprocess
    size = 244
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)
    transform = ImageTransform(size, mean, std)
    img_transformed = transform(img, phase="train") # torch.Size([3, 224, 224])
    
    #(色, 高さ, 幅) を (高さ, 幅, 色)に変換し、0-1に値を制限して表示
    img_transformed = img_transformed.numpy().transpose((1, 2, 0))
    img_transformed = np.clip(img_transformed, 0, 1)
    plt.imshow(img_transformed)
    plt.show()
    return


def make_datapath_list(phase="train"):
    '''
    データのパスを格納したリストを作成
    
    Parameters
    --------------
    phase: "train" or "val"
        前処理のモードを指定
    
    Returns
    --------------
    path_list : list
        データへのパスを格納したリスト
    '''
    rootpath = '/Users/kazu/Documents/workspace/pytorch_advanced/1_image_classification/data/hymenoptera_data'
    target_path = osp.join(rootpath, phase, '**/*.jpg')
    print(target_path)
    
    path_list = []
    for path in glob.glob(target_path):
        path_list.append(path)
    
    path_list = sorted(path_list)
    return path_list
    

class HymenopteraDataset(data.Dataset):
    """
    アリとハチの画像のDatasetクラス。PytorchのDatasetクラスを継承
    
    Attributes
    --------------
    file_list: list
        画像のパスを格納したリスト
    transform: object
        前処理クラスのインスタンス
    phase: "train" or "val"
        学習か検証かを指定
    """
    def __init__(self, file_list, transform=None, phase="train"):
        self.file_list = file_list
        self.transform = transform
        self.phase = phase
    
    def __len__(self):
        '''画像の枚数を返す'''
        return len(self.file_list)
    
    def __getitem__(self, index):
        '''前処理をした画像のtensor形式のデータとラベルを取得'''
        #index番目の画像をロード
        img_path = self.file_list[index]
        img = Image.open(img_path) #[height][width][channel]
        
        #画像の前処理を実施
        img_transformed = self.transform(img, self.phase) #torch.Size([3, 224, 224])
        
        #画像のラベルをファイル名から抜き出す
        if self.phase == "train":
            # label = img_path[30:34]
            label = img_path.split("/")[-2]
        elif self.phase == "val":
            # label = img_path[28:32]
            label = img_path.split("/")[-2]
        
        #ラベルを数値に変換
        if label == "ants":
            label = 0
        elif label == "bees":
            label = 1

        return img_transformed, label


def train_model(net, dataloaders_dict, criterion, optimizer, num_epochs):
    #epochのループ
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-------------------")
        
        #epochごとの学習と検証のループ
        for phase in ["train", "val"]:
            if phase == "train":
                net.train() #訓練モード
            else: 
                net.eval()  #検証モード

            epoch_loss = 0.0   #epochの損失和
            epoch_corrects = 0 #epochの正解数
            
            #未学習の検証性能を確かめるために、epoch=0の訓練は省略
            if epoch==0 and phase=="train":
                continue
            
            #データローダからミニバッチを取り出す
            for inputs, labels in tqdm(dataloaders_dict[phase]):
                #optimizerの初期化
                optimizer.zero_grad()
                #順伝播の計算
                with torch.set_grad_enabled(phase == "train"):
                    outputs = net(inputs)
                    loss = criterion(outputs, labels) #損失を計算
                    _, preds = torch.max(outputs, 1)  #ラベルを予測
                    
                    #訓練時はバックプロパゲーション
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                    
                    #イテレーション結果の計算
                    #lossの合計を更新
                    epoch_loss += loss.item() * inputs.size(0)
                    #正解数の合計を更新
                    epoch_corrects += torch.sum(preds == labels.data)
            
            #epochごとにlossと正解値を表示
            epoch_loss = epoch_loss / len(dataloaders_dict[phase].dataset) #len(dataloader.dataset)はデータの総数
            epoch_acc  = epoch_corrects.double() / len(dataloaders_dict[phase].dataset)
            print(f"{phase} Loss: {epoch_loss :.4f} Acc: {epoch_acc :.4f}")


# test_ImageTransform()

#データのパスを格納したリストを作成
train_list = make_datapath_list(phase="train")
val_list = make_datapath_list(phase="val")
# print(train_list)

#Datasetを作成
size = 244
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)
train_dataset = HymenopteraDataset(file_list=train_list, transform=ImageTransform(size, mean, std), phase='train')
val_dataset   = HymenopteraDataset(file_list=val_list,   transform=ImageTransform(size, mean, std), phase='val')

# index = 0
# print(train_dataset.__getitem__(index)[0].size())
# print(train_dataset.__getitem__(index)[1])

#DataLoaderの作成
batch_size = 32
train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader   = torch.utils.data.DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
#辞書型にまとめる
dataloaders_dict = {"train": train_dataloader, "val": val_dataloader}

# batch_iterator = iter(dataloaders_dict["train"]) #イテレータに変換
# inputs, labels = next(batch_iterator) #1番目の要素を取り出す
# print(inputs.size())
# print(labels)

#学習済みのvgg-16をロード
use_pretrained = True #学習済みモデルを使用
net = models.vgg16(pretrained=use_pretrained)
#vgg-16の最後の出力層の出力ユニットをアリとハチの2つに付け替える
net.classifier[6] = nn.Linear(in_features=4096, out_features=2)
#訓練モードを指定
net.train()
print("ネットワーク設定完了: 学習済みの重みをロードし、訓練モードに設定しました")
# print(net)

#損失関数の設定
criterion = nn.CrossEntropyLoss()

#転移学習で学習させるパラメータを、params_to_updateに格納
params_to_update = []
#学習させるパラメータ
update_param_names = [
    "classifier.6.weight", "classifier.6.bias",
    "classifier.3.weight", "classifier.3.bias",
]

#学習させるパラメータ以外は勾配計算をなくし、変化しないように設定
for name, param in net.named_parameters():
    if name in update_param_names:
        param.requires_grad = True
        params_to_update.append(param)
        print(name)
    else:
        param.requires_grad = False

# print("---------------")
# print(params_to_update)

#最適化手法の設定
optimizer = optim.SGD(params=params_to_update, lr=0.001, momentum=0.9)

#学習と検証を実行
num_epochs = 5#2
train_model(net, dataloaders_dict, criterion, optimizer, num_epochs=num_epochs)
