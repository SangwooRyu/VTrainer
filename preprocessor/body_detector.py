# TODO
# 이미지들을 읽어들여서 bbox 찾고 224*224로 만들고 keypoint 저장하는 코드

# TensorFlow and tf.keras
import tensorflow as tf
import numpy as np
import json
import os
import shutil
import sys
import glob
import cv2
import blazepose_utils as but
import display_utils as dut

target_shape = (224, 224)
detect_threshold = 0.5
estimate_threshold = 0.5
IMAGE_SIZE=256


if __name__ == '__main__':
    target_exercise = sys.argv[1]
    root_dir = 'E:/Dataset/BodyPose/fitness_data/'

    views = ["view1", "view2", "view3", "view4", "view5"]
    img_folder = root_dir + 'Training/images/' + target_exercise + '/'
    label_folder = root_dir + 'Training/labels_fixed/' + target_exercise + '/'
    img_bbox_folder = root_dir + 'Training/images_bbox/' + target_exercise + '/'
    label_3d_folder = root_dir + 'Training/labels_3d/' + target_exercise + '/'


    os.makedirs(img_bbox_folder, exist_ok=True)
    os.makedirs(label_3d_folder, exist_ok=True)

    # Load TFLite model and allocate tensors.
    interpreter = tf.lite.Interpreter(model_path="pose_models/pose_detection.tflite")
    interpreter.allocate_tensors()

    # Get input and output tensors.
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print('Input Details')
    print(input_details)
    print('Output Details')
    print(output_details)

    interpreter_lm = tf.lite.Interpreter(model_path="pose_models/pose_landmark_heavy.tflite")
    interpreter_lm.allocate_tensors()

    # Get input and output tensors.
    input_details_lm = interpreter_lm.get_input_details()
    output_details_lm = interpreter_lm.get_output_details()

    print('Input Details_lm')
    print(input_details_lm)
    print('Output Details_lm')
    print(output_details_lm)

    def preprocessing_img(img):
        if len(img.shape) < 3:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        elif img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        return img

    def load_image(image_path):
        if os.path.isfile(image_path):
            img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        else:
            raise IOError("Fail to read %s" % image_path)
        return preprocessing_img(img)

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def postprocess(landmarks):
        num = len(landmarks)
        normalized_landmarks = np.zeros((num, 33, 4))
        for i in range(num):
            xx = landmarks[i]
            for j in range(33):
                x = xx[j * 5] / IMAGE_SIZE
                y = xx[j * 5 + 1] / IMAGE_SIZE
                z = xx[j * 5 + 2] / IMAGE_SIZE
                visibility = xx[j * 5 + 3]
                presence = xx[j * 5 + 4]
                normalized_landmarks[i, j] = (x, y, z, sigmoid(min(visibility, presence)))

        return normalized_landmarks

    # root_dir needs a trailing slash (i.e. /root/dir/)
    for filename in glob.iglob(label_folder + '**/*.json', recursive=True):
        if filename[-8:-5] == '-3d':
            continue
        sub_folder = filename.split("/")
        print(sub_folder)

        with open(filename, encoding='UTF8') as json_file:
            json_data = json.load(json_file)
            frames = json_data["frames"]

            for frame in frames:
                for view in views:
                    img_path = img_folder + frame[view]["img_key"]
                    img = load_image(img_path)
                    img = src_img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                    _, img224, scale, pad = but.resize_pad(img)
                    img224 = img224.astype('float32') / 255.
                    img224 = np.expand_dims(img224, axis=0)

                    interpreter.set_tensor(input_details[0]['index'], img224)
                    interpreter.invoke()

                    output_data_bbox = interpreter.get_tensor(output_details[0]['index'])
                    output_data_conf = interpreter.get_tensor(output_details[1]['index'])

                    detections = but.detector_postprocess(output_data_bbox, output_data_conf, 'pose_models/anchors-full.npy', detect_threshold)
                    # print(detections)
                    count = len(detections) if detections[0].size != 0 else 0

                    imgs = []
                    if 0 < count:
                        imgs, affine, _ = but.estimator_preprocess(src_img, detections, scale, pad)

                    print(len(imgs))

                    flags = []
                    landmarks = []
                    for i, img in enumerate(imgs):
                        cv2.imshow('Input', img)
                        cv2.waitKey(0)
                        img = np.expand_dims(img, axis=0)

                        interpreter_lm.set_tensor(input_details_lm[0]['index'], img)
                        interpreter_lm.invoke()

                        normalized_landmarks = interpreter_lm.get_tensor(output_details_lm[0]['index'])
                        f = interpreter_lm.get_tensor(output_details_lm[1]['index'])

                        normalized_landmarks = postprocess(normalized_landmarks)

                        flags.append(f[0])
                        landmarks.append(normalized_landmarks[0])

                    if len(imgs)>=1:
                        landmarks = np.stack(landmarks)
                        landmarks = but.denormalize_landmarks(landmarks, affine)

                    interpreter.allocate_tensors()
                    interpreter_lm.allocate_tensors()

                    src_img = cv2.cvtColor(src_img, cv2.COLOR_BGRA2RGB)
                    dut.display_result(src_img, landmarks, flags)
                    cv2.imshow('Test', src_img)
                    cv2.waitKey(0)

