# Memo

## AWSへSSH
ssh -i ec2-key-pytorch.pem ubuntu@<Public-IP>
ssh -i ec2-key-pytorch.pem ubuntu@13.217.216.181

## GPUが見えるかを確認
nvidia-smi

## PyTorch の場所を確認
ls -l /opt/pytorch/bin/python 
```
lrwxrwxrwx 1 ubuntu root 10 Dec 17 22:08 /opt/pytorch/bin/python -> python3.12
```
/opt/pytorch/bin/python -c "import torch; print(torch.__version__)"
```
2.9.1+cu130
```

## GPU までまとめて確認
/opt/pytorch/bin/python - << 'EOF'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
EOF
```
PyTorch: 2.9.1+cu130
CUDA available: True
GPU: Tesla T4
```

## python をこれに固定
echo 'export PATH=/opt/pytorch/bin:$PATH' >> ~/.bashrc
source ~/.bashrc

## 作業フォルダ作成
mkdir -p ~/work/{repo,data,checkpoints,logs}
ls -R ~/work

## ~/.ssh/confingに追記

## VScodeでRemoteSSH
VS Code で：Cmd + Shift + P
Remote-SSH: Connect to Host...

EC2_pytorch を選ぶ

## 止める時
コンソールから or ターミナルでシャットダウン
起動するときはコンソールから。
IPが変わるので、~/.ssh/confingも更新が必要

## AWSにGithubからコードを持ってくる
git clone https://github.com/git-hatano/pytorch_advanced.git

## データセットをS3からダウンロード
curl -L -o hymenoptera_data.zip https://download.pytorch.org/tutorial/hymenoptera_data.zip
curl -L -o imagenet_class_index.json https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json


