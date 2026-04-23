import cv2
import numpy as np
from torchvision.transforms import *
from face_detect import detect_and_crop_faces
from tqdm import tqdm

def readFramesLabel():
    res=dict()
    with open('./frames_label.txt','r') as f:
        lines=f.readlines()
        for l in lines:
            folder, label = l.split(' ')
            res[folder]=int(label)
    return res


def getTrainData():
    frames_label = readFramesLabel()
    tensor = []
    label = []
    print('开始读取')
    for folder in tqdm(frames_label):
        # if(k%10!=0):
        #     k+=1
        #     continue
        video_folder = './frames/%s'%folder
        frames = []
        for i in range(20):
            path = '%s/%d.jpg'%(video_folder, i)
            img0 = cv2.imread(path) #HWC
            _, imgs = detect_and_crop_faces(img0, resize=(256,256))
            img=imgs[0]
            # tqdm.write(f'{img.shape}')
            frames.append(img.transpose(-1,0,1))
        tensor.append(frames)
        label.append(frames_label[folder])
    tensor = np.array(tensor).transpose(0, 2, 1, 3, 4) # Nx帧数xCxHxW->NxCx帧数xHxW
    print("训练集数据读取完毕")
    np.save('./tensor',tensor)
    np.save('./label', np.array(label))
    return tensor, np.array(label)

if __name__=='__main__':
    getTrainData()
    #TODO :加载数据在这里加载，加载一次就行，后面直接从文件里读ndarray；运行本文件前先运行dataparse.py

