import cv2
import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

label_num={}
def labelToNum(label:str)->int:
    global label_num
    if(isinstance(label, int)):
        label_num[label]=label
        return label
    if not label in label_num:
        label_num[label]=len(label_num)
    return label_num[label]
label_cnt={}
def computeLabelCount(label:str)->int:
    global label_cnt
    if not label in label_cnt:
        label_cnt[label]=1
    else: label_cnt[label]+=1
    #label_cnt[label[0]]

NUM_CLASSES = 7
def getIndex(df, lbc):
    res = (df['教师体态语言']==lbc[0])
    for i in range(1, NUM_CLASSES):
        res = res | (df['教师体态语言']==lbc[i])
    return res

def read_and_process_csv(file_path):
    # 读取CSV文件
    df = pd.read_csv(file_path)
    # 去除无用的空列
    df = df.drop(columns=[col for col in df.columns if col.strip() == ''])

    # 计算开始时间和结束时间为总秒数
    df['开始总秒'] = df['开始_时']*3600 + df['开始_分']*60 + df['开始_秒']
    df['结束总秒'] = df['结束_时']*3600 + df['结束_分']*60 + df['结束_秒']
    df['持续时间'] = df['结束总秒'] - df['开始总秒']

    inf,sup = 0, 2
        
    df = df[(df['持续时间'] <=sup) & (df['持续时间'] >=inf)]
    #只留下了0~2秒的数据
    df.reset_index(drop=True, inplace=True)

    for i in range(len(df)):
        computeLabelCount(df.at[i , '教师体态语言'])
    
    lbc = sorted(label_cnt,  key=lambda d: label_cnt[d], reverse=True)
    # print(lbc, label_cnt)
    # input() 

    df = df[
        # (df['教师体态语言']==lbc[0])|
        # (df['教师体态语言']==lbc[1])|
        # (df['教师体态语言']==lbc[2])
        #|
        # (df['教师体态语言']==lbc[3])|
        # (df['教师体态语言']==lbc[4])|
        # (df['教师体态语言']==lbc[5])|
        # (df['教师体态语言']==lbc[6])
        getIndex(df, lbc)
    ] #TODO: 加类别在这里加
    df.reset_index(drop=True, inplace=True)

    print('舍去时间不合规范的片段和数量少的标签后，剩余片段数',len(df))
    # input()

    return df

result_df = read_and_process_csv('data.csv')
get_video_path = {1 : "1.mp4", 2 : "2.mp4", 3 : "3.mp4", 4 :"4.mp4"}
frame_label_dict = dict()

def extract_frames(cap:cv2.VideoCapture, framesFolder:StopIteration, start_time, end_time):
    fps = cap.get(cv2.CAP_PROP_FPS)
    start_frame = int(start_time * fps)
    end_frame = int((end_time+1) * fps)
    total_frames = end_frame - start_frame
    # print("总的帧数:" , total_frames)
    if start_frame < 0 or end_frame < 0 or start_frame > end_frame:
        raise ValueError("Invalid start or end time111")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    #将视频文件中的读取位置设置到指定的帧号 start_frame

    nums = 0
    num_fps_right = False
    frameCount=20
    stepSize = total_frames/frameCount
    for i in range(frameCount):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame+i*stepSize)
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = '%s/%d.jpg'%(framesFolder,i)
        cv2.imwrite(frame_path, frame)
        nums+=1
        if(nums==20):
            num_fps_right = True
            break

    return num_fps_right


import os
def saveAsFrames(videoIdx):
    k=0
    cap = cv2.VideoCapture('%d.mp4'%videoIdx)
    for i in range(len(result_df)):
        if result_df.at[i , "序号"] != videoIdx:
            continue
        start_time = result_df.at[i , "开始总秒"]
        end_time = result_df.at[i , "结束总秒"]
        framesFolder = './frames/%d_%d'%(videoIdx, k)
        if not os.path.exists(framesFolder):
            os.makedirs(framesFolder)
        k+=1
        extract_frames(cap,framesFolder , start_time, end_time)
        with open(framesFolder+'/label.txt', 'w') as labelTxt:
            labelTxt.write(str(labelToNum(result_df.at[i , "教师体态语言"])))
        frame_label_dict['%d_%d'%(videoIdx, k-1)] = labelToNum(result_df.at[i, '教师体态语言'])
        if k%20==0:
            print(f'{k}/{len(result_df)}={k/len(result_df)*100}%')
    cap.release()
        
print('先在同级创建一个文件夹叫frames再运行我！')
saveAsFrames(1)
# saveAsFrames(2)
# saveAsFrames(3)
# saveAsFrames(4)
with open('./label_num.txt','w') as label_num_file:
    for i in label_num:
        label_num_file.write('%s %d\n'%(i, label_num[i]))

with open('./frames_label.txt','w') as frame_label_file:
    for i in frame_label_dict:
        frame_label_file.write('%s %d\n'%(i, frame_label_dict[i]))
        
    