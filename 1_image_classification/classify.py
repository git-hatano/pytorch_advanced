import numpy as np
import json
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torchvision
from torchvision import models, transforms

#check version of pytorch
# print(torch.__version__) #2.2.2
# print(torchvision.__version__) #0.17.2

#入力画像の前処理のクラス
class BaseTransform():
    '''
    画像のサイズをリサイズし、色を標準化
    
    Attributes
    ---------------
    resize: int
        リサイズ画像の大きさ
    mean: (R, G, B)
        各色チャンネルの平均値
    std: (R, G, B)
        各色チャンネルの標準偏差
    '''
    
    def __init__(self, resize, mean, std):
        self.base_trainsform = transforms.Compose([
            transforms.Resize(resize), #短い辺の長さがresizeの大きさになる
            transforms.CenterCrop(resize), # 画像の中央をresize x resize でclop
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    
    def __call__(self, img):
        return self.base_trainsform(img)


#出力結果からラベルを予測するクラス
class ILSVRCPredictor():
    '''
    ILSVRCデータに対するモデルの出力からラベルを求める
    
    Attributes
    ---------------
    class_index: doctionary
        クラスindexとラベル名を対応させた辞書型変数
    '''
    
    def __init__(self, class_index):
        self.class_index = class_index
    
    def predict_max(self, out):
        '''
        確率最大のラベル名を取得
        
        Parameters
        -----
        out: torch.Size([1, 1000])
            Netからの出力
        
        Returns
        ------
        predicted_label_name: str
            最も予測確率が高いラベルの名前
        '''
        maxid = np.argmax(out.detach().numpy())
        predicted_label_name = self.class_index[str(maxid)][1]
        return predicted_label_name
        
    
#ILSVRCのラベル情報を読み込み
ILSVRC_class_index = json.load(open('/Users/kazu/Documents/workspace/pytorch_advanced/1_image_classification/data/imagenet_class_index.json', "r"))
predictor = ILSVRCPredictor(ILSVRC_class_index)

#load image
# image_file_path = '/Users/kazu/Documents/workspace/pytorch_advanced/1_image_classification/data/goldenretriever-3724972_640.jpg'
image_file_path = 'mycode/1_image_classification/641c5cd5baf600015d2297d7.jpg'
img = Image.open(image_file_path)
# plt.imshow(img)
# plt.show()

#preprocess
resize = 244
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)
transform = BaseTransform(resize, mean, std)
img_transformed = transform(img) # torch.Size([3, 224, 224])
# print(img_transformed.shape)
inputs = img_transformed.unsqueeze_(0) # torch.Size([1, 3, 224, 224])

# #for display
# img_transformed = img_transformed.numpy().transpose((1, 2, 0))
# img_transformed = np.clip(img_transformed, 0, 1)
# plt.imshow(img_transformed)


# #学習済みのvgg16 modelをロード
use_pretrained = True
net = models.vgg16(pretrained=use_pretrained) #学習済みのパラメータを選択
net.eval() #推論モード
# print(net)

#モデルに入力し、モデル名をラベルに変換
out = net(inputs) #torch.Size([1, 1000])
result = predictor.predict_max(out)
print("予測結果:", result)

