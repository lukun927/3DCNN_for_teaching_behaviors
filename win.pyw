import tkinter as tk
from tkinter import filedialog,END
from pathlib import Path
import torch
import cv2
from face_detect import detect_and_crop_faces
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'

import tkinter as tk
from tkinter import ttk, filedialog, END
from pathlib import Path
import torch
import cv2
from face_detect import detect_and_crop_faces
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'

root = tk.Tk()
root.title("视频动作统计")

# 使用ttk样式
style = ttk.Style(root)
style.theme_use("clam")  # 选择一个样式主题

# 文件上传部分
file_frame = ttk.Frame(root, padding="3 3 12 12")
file_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))

file_label = ttk.Label(file_frame, text="上传视频文件:")
file_label.grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)

file_txt = tk.Text(file_frame, width=50, height=1, wrap=tk.WORD)
file_txt.grid(row=0, column=1, sticky=tk.W, padx=5, pady=5)


video = None
def upload_file():
    global file_txt,video
    selectFileName = filedialog.askopenfilename()
    file_txt.insert('insert', selectFileName)
    video = VideoManager(selectFileName)

file_btn = ttk.Button(file_frame, text="选择文件", command=upload_file)
file_btn.grid(row=0, column=2, sticky=tk.E, padx=5, pady=5)

# 预测结果部分
pred_frame = ttk.Frame(root, padding="3 3 12 12")
pred_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))

pred_label = ttk.Label(pred_frame, text="动作统计结果:")
pred_label.grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)

pred_list = tk.Listbox(pred_frame, width=50, height=10, selectmode=tk.MULTIPLE)
pred_list.grid(row=1, column=0, sticky=tk.W+tk.E, padx=5, pady=5)

action_cnt = [0]*7
@torch.no_grad()
def run_model():
    global model, action_cnt
    while video.hasNext():
        frames = video.nextAction()
        # print(frames.shape)
        preds,_ = model(frames) #1*7
        preds = preds.cpu().numpy()
        which = np.argmax(preds, axis=-1)[0] #1*1
        action_cnt[which] += 1
    s=sum(action_cnt)
    action_cnt = [i/s for i in action_cnt]

pred_btn = ttk.Button(pred_frame, text="开始统计", command=run_model)
pred_btn.grid(row=2, column=0, sticky=tk.W+tk.E, padx=5, pady=5)

class VideoManager:
    def __init__(self, path:str):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_cnt = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.f_idx = 0
    
    def __del__(self):
        self.cap.release()
    
    def hasNext(self):
        return self.f_idx<self.frame_cnt
    
    def nextAction(self, length_sec=1.5):
        frames = []
        stepSize = length_sec * self.fps / 20
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.f_idx)
        for i in range(20):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.f_idx+i*stepSize)
            success, frame = self.cap.read()
            if not success:
                raise RuntimeError('Unsuccess in nextAction')
            _, frame = detect_and_crop_faces(frame,resize=(256,256))
            frame = frame[0] #TODO: 改成和老师最近的脸
            frames.append(frame)
        self.f_idx = min(self.fps*length_sec/2+self.f_idx, self.frame_cnt)
        frames = np.array(frames).transpose(-1,0,1,2) # 20 * HWC -> C * 20 * HW
        return torch.tensor(np.array([frames], dtype=np.float32)).to(device) #1*C*20*H*W



def load_model(model_path = './model.pt'):
    return torch.load(model_path).to(device)

if __name__=='__main__':

    model = load_model()
    root.mainloop()    

