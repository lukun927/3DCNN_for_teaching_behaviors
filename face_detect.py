import cv2
import os
import numpy as np

def detect_and_crop_faces(img, scale_factor=5, shift_factor=1 / 4, resize=None, showFig=False):
    '''
    Params:
        img: 原图
        scale_factor: 结果图片相比脸大小的放大倍数
        shift_factor: 平移的倍数
    Return:
        (人脸位置, 图片中根据人脸识别结果得到的以人为主体的图片)
        如果没有人脸，返回(None, 原图)
    '''
    if img is None:
        raise ValueError(f"Image at {image_path} could not be read.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

    # print("\n [INFO] Initializing face capture. Processing the image ...")

    faces = face_detector.detectMultiScale(gray, 1.3, 5)
    face_positions = []
    cropped_faces = []
    if len(faces)==0:
        if resize is not None:
            img = cv2.resize(img, resize)
        if showFig:
            cv2.imshow('image(can\'t be cropped)', img)
            cv2.waitKey(0)  # Press any key to close the window
            cv2.destroyAllWindows()
        return None, [img]
    for (x, y, w, h) in faces:
        # 扩大人脸区域的范围
        new_w = int(w * scale_factor *1.5)
        new_h = int(h * scale_factor)
        new_x = max(x - (new_w - w) // 2, 0)
        new_y = max(y - (new_h - h) // 2, 0)

        # 向下平移新区域
        new_y = int(new_y + new_h * shift_factor)

        # 确保新的下移区域不会超出图像范围
        new_x = min(new_x, img.shape[1] - new_w)
        new_y = min(new_y, img.shape[0] - new_h)

        # 画一个矩形框在扩大且下移后的人脸区域周围
        # cv2.rectangle(img, (new_x, new_y), (new_x + new_w, new_y + new_h), (255, 0, 0), 2)

        # 将扩大且下移后的人脸位置添加到face_positions列表中
        face_positions.append((new_x, new_y, new_w, new_h))

        # 从图像中裁剪出扩大且下移后的人脸区域
        cropped_face = img[new_y:new_y + new_h, new_x:new_x + new_w]
        if resize is not None:
            cropped_face = cv2.resize(cropped_face, resize)
        cropped_faces.append(cropped_face)

    if showFig:
        cv2.imshow('image cropped', cropped_face)
        cv2.waitKey(0)  # Press any key to close the window
        cv2.destroyAllWindows()

    return face_positions, cropped_faces

if __name__=='__main__':
    # 示例调用
    image_path = './test_face.jpg'
    img = cv2.imread(image_path)
    face_positions, cropped_faces = detect_and_crop_faces(img)

    for i, (pos, face) in enumerate(zip(face_positions, cropped_faces)):
        x, y, w, h = pos
        print(f"Face {i + 1}: Position (x={x}, y={y}), Size (w={w}, h={h})")
        cv2.imshow(f'Face {i + 1}', face)
        cv2.waitKey(0)
    cv2.destroyAllWindows()
