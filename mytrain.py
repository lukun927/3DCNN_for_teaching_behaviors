from model import ConvColumn6
from torch.utils.data import DataLoader,Dataset
from torchvision.transforms import *
import torch.nn as nn
import torch
import torch.optim as optim
import numpy as np
import random
from dataparse import NUM_CLASSES

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class MyDataset(Dataset):
    def __init__(self, data, target):
        self.data=data
        self.target=target
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        x = torch.Tensor(self.data[index])
        y = torch.Tensor(self.target[index])
        return x, y

#train函数
def train_step(
    train_data_loader:DataLoader, 
    model:nn.Module, 
    loss_func, 
    optimizer:optim.Optimizer, 
    epoch
):
    losses = []
    #换成train模式
    model.train()
    for i, (input, target) in enumerate(train_data_loader):
        #input, target = input.to(device), target.to(device)
        target = target.type(torch.LongTensor).to(device)
        model.zero_grad()
        output, _ = model(input.to(device))
        #计算loss, acc
        loss = loss_func(output, target)
        losses.append(loss.cpu().detach().numpy())
        pred = torch.argmax(output, 1)
        acc = np.sum((pred==target).detach().cpu().numpy())/target.shape[0]
        
        #print(f'output:{torch.argmax(output, 1)}\ntarget:{target}')
        #backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i%1 == 0:
            print(f'train, epoch:{epoch} '
                  f'loss: {loss} '
                  f'acc:{acc} '  
            )
    return np.mean(losses)

def val_step(
    val_data_loader:DataLoader, 
    model:nn.Module
):
    #换成eval模式
    model.eval()
    cnt=0
    right=0
    acc_list = {}
    for _, (input, target) in enumerate(val_data_loader):
        input, target = input.to(device), target.to(device)
        model.zero_grad()
        output, _ = model(input)
        #计算acc
        pred = torch.argmax(output, 1)
        right += np.sum((pred==target).detach().cpu().numpy())
        for j in len(pred):
            if pred[j] == target[j]:
                if acc_list[pred[j]]==None:
                    acc_list[pred[j]]=1
                else:
                    acc_list[pred[j]]+=1
        cnt += target.shape[0]
    #返回了最后一次的acc
    print(acc_list)
    return right/cnt


def main():

    EPOCH = 3
    #datas, targets = getTrainData()
    datas, targets = np.load('./tensor.npy'), np.load('./label.npy') #TODO :加载数据，先运行datareader.py
    print('finish reading')
    random.shuffle(datas)
    random.shuffle(targets)
    datas = torch.tensor(datas, dtype=torch.float32)
    targets = torch.tensor(targets, dtype=torch.int64)
    random.shuffle(datas)
    random.shuffle(targets)
    train_dataset = MyDataset(
        datas[0:-50],
        targets[0:-50])
    valid_dataset = MyDataset(
        datas[-50:], 
        targets[-50:])
    '''
    train_dataset = MyDataset(
        datas[0:],
        targets[0:],
        transform_train)
    valid_dataset = MyDataset(
        datas[0:],
        targets[0:],
        transform_valid
    )
    '''
    train_loader = DataLoader(
        train_dataset,
        batch_size=10, shuffle=True,
        pin_memory=True,
        drop_last=True)
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=10
    )

    model = ConvColumn6( NUM_CLASSES ).to(device)

    print(f'device = {device}, num_classes = {NUM_CLASSES}')
    #device_ids = [0, 1]
    # model = nn.DataParallel(model, device_ids=[0]).cuda()
    optimizer = optim.Adam(
        model.parameters(), 
        lr=0.001
    )
    loss_func = nn.CrossEntropyLoss() #.to(device)
    losses = []
    for epoch in range(1, EPOCH+1):
        loss = train_step(train_loader, model, loss_func, optimizer, epoch)
        losses.append(loss)
        acc = val_step(valid_loader, model)
        print(f'epoch:{epoch}, acc:{acc}')
    torch.save(model.state_dict(), './model')

if __name__=='__main__':
    main()