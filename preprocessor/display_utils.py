import cv2
import blazepose_utils as but
import numpy as np

estimate_threshold = 0.5

def hsv_to_rgb(h, s, v):
    bgr = cv2.cvtColor(
        np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
    )[0][0]
    return (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def line(input_img, landmarks, flags, point1, point2):
    threshold = estimate_threshold

    for i in range(len(flags)):
        landmark, flag = landmarks[i], flags[i]
        conf1 = landmark[point1, 3]
        conf2 = landmark[point2, 3]

        if flag >= threshold and conf1 >= threshold and conf2 >= threshold:
            color = hsv_to_rgb(255 * point1 / but.BLAZEPOSE_KEYPOINT_CNT, 255, 255)

            line_width = 5

            x1 = int(landmark[point1, 0])
            y1 = int(landmark[point1, 1])
            x2 = int(landmark[point2, 0])
            y2 = int(landmark[point2, 1])
            cv2.line(input_img, (x1, y1), (x2, y2), color, line_width)

def circle(input_img, landmarks, flags):
    threshold = estimate_threshold

    for i in range(len(flags)):
        for point1 in range(11,33):
          landmark, flag = landmarks[i], flags[i]
          conf1 = landmark[point1, 3]

          if flag >= threshold and conf1 >= threshold:
               color = hsv_to_rgb(255 * point1 / but.BLAZEPOSE_KEYPOINT_CNT, 255, 255)

               base_line_width = 5

               line_width = landmark[point1, 2]
               line_width = base_line_width - line_width/2 * 100
               line_width = max(int(line_width),1)

               x1 = int(landmark[point1, 0])
               y1 = int(landmark[point1, 1])
               cv2.circle(input_img, (x1, y1), line_width, color, thickness=2, lineType=cv2.LINE_8, shift=0)


def display_result(img, landmarks, flags):
    circle(img, landmarks, flags)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_NOSE,
         but.BLAZEPOSE_KEYPOINT_EYE_LEFT_INNER)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_EYE_LEFT_INNER,
         but.BLAZEPOSE_KEYPOINT_EYE_LEFT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_EYE_LEFT,
         but.BLAZEPOSE_KEYPOINT_EYE_LEFT_OUTER)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_EYE_LEFT_OUTER,
         but.BLAZEPOSE_KEYPOINT_EAR_LEFT)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_NOSE,
         but.BLAZEPOSE_KEYPOINT_EYE_RIGHT_INNER)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_EYE_RIGHT_INNER,
         but.BLAZEPOSE_KEYPOINT_EYE_RIGHT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_EYE_RIGHT,
         but.BLAZEPOSE_KEYPOINT_EYE_RIGHT_OUTER)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_EYE_RIGHT_OUTER,
         but.BLAZEPOSE_KEYPOINT_EAR_RIGHT)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_MOUTH_LEFT,
         but.BLAZEPOSE_KEYPOINT_MOUTH_RIGHT)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_SHOULDER_LEFT,
         but.BLAZEPOSE_KEYPOINT_SHOULDER_RIGHT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_SHOULDER_LEFT,
         but.BLAZEPOSE_KEYPOINT_ELBOW_LEFT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_ELBOW_LEFT,
         but.BLAZEPOSE_KEYPOINT_WRIST_LEFT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_SHOULDER_RIGHT,
         but.BLAZEPOSE_KEYPOINT_ELBOW_RIGHT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_ELBOW_RIGHT,
         but.BLAZEPOSE_KEYPOINT_WRIST_RIGHT)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_WRIST_LEFT,
         but.BLAZEPOSE_KEYPOINT_PINKY_LEFT_KNUCKLE1)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_PINKY_LEFT_KNUCKLE1,
         but.BLAZEPOSE_KEYPOINT_INDEX_LEFT_KNUCKLE1)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_WRIST_LEFT,
         but.BLAZEPOSE_KEYPOINT_INDEX_LEFT_KNUCKLE1)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_WRIST_LEFT,
         but.BLAZEPOSE_KEYPOINT_THUMB_LEFT_KNUCKLE2)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_WRIST_RIGHT,
         but.BLAZEPOSE_KEYPOINT_PINKY_RIGHT_KNUCKLE1)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_PINKY_RIGHT_KNUCKLE1,
         but.BLAZEPOSE_KEYPOINT_INDEX_RIGHT_KNUCKLE1)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_WRIST_RIGHT,
         but.BLAZEPOSE_KEYPOINT_INDEX_RIGHT_KNUCKLE1)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_WRIST_RIGHT,
         but.BLAZEPOSE_KEYPOINT_THUMB_RIGHT_KNUCKLE2)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_SHOULDER_LEFT,
         but.BLAZEPOSE_KEYPOINT_HIP_LEFT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_SHOULDER_RIGHT,
         but.BLAZEPOSE_KEYPOINT_HIP_RIGHT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_HIP_LEFT,
         but.BLAZEPOSE_KEYPOINT_HIP_RIGHT)

    # Upper body: stop here

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_HIP_LEFT,
         but.BLAZEPOSE_KEYPOINT_KNEE_LEFT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_KNEE_LEFT,
         but.BLAZEPOSE_KEYPOINT_ANKLE_LEFT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_HIP_RIGHT,
         but.BLAZEPOSE_KEYPOINT_KNEE_RIGHT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_KNEE_RIGHT,
         but.BLAZEPOSE_KEYPOINT_ANKLE_RIGHT)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_ANKLE_LEFT,
         but.BLAZEPOSE_KEYPOINT_HEEL_LEFT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_HEEL_LEFT,
         but.BLAZEPOSE_KEYPOINT_FOOT_LEFT_INDEX)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_ANKLE_LEFT,
         but.BLAZEPOSE_KEYPOINT_FOOT_LEFT_INDEX)

    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_ANKLE_RIGHT,
         but.BLAZEPOSE_KEYPOINT_HEEL_RIGHT)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_HEEL_RIGHT,
         but.BLAZEPOSE_KEYPOINT_FOOT_RIGHT_INDEX)
    line(img, landmarks, flags, but.BLAZEPOSE_KEYPOINT_ANKLE_RIGHT,
         but.BLAZEPOSE_KEYPOINT_FOOT_RIGHT_INDEX)

