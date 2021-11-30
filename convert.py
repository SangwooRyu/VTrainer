import torch
import onnx
from onnx_tf.backend import prepare
import tensorflow as tf
import json
import sys
from model import VTModel

img_size = 224
batch_size = 1
target_exercise = sys.argv[1]
root_dir = 'E:/Dataset/BodyPose/fitness_data/'
frame_per_seg = 8
joint_num = 19
model_filename = "model_" + target_exercise

with open(root_dir + 'labels_list.json', encoding='UTF8') as json_file:
    json_data = json.load(json_file)
    label_info = json_data[target_exercise]


model = VTModel(len(label_info), joint_num, batch_size)
model = model.cuda()
model.eval()

vid_input = torch.rand((batch_size, frame_per_seg, 3, img_size, img_size))
pose_input = torch.rand((batch_size, frame_per_seg, joint_num, 2))

sample_input = {
    'video': vid_input.cuda(),
    'pose_coords': pose_input.cuda()
}

y = model(sample_input)

# torch2onnx
onnx_model_path = model_filename + '.onnx'
torch.onnx.export(
    model,
    sample_input, 
    onnx_model_path,
    verbose=False,
    input_names=['vid', 'pose'],
    output_names=['output'],
    opset_version=12
)

model_onnx = onnx.load(onnx_model_path)
onnx.checker.check_model(model_onnx)
print('ONNX Model :\n\n{}'.format(onnx.helper.printable_graph(model_onnx.graph)))

# onnx2tf
model_tf = model_filename + '_tf'
tf_rep = prepare(model_onnx)
tf_rep.export_graph(model_tf)

# tf2tflite
model_tflite_path = model_filename + '.tflite'

# Convert the model
converter = tf.lite.TFLiteConverter.from_saved_model(model_tf)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
# converter.target_spec.supported_types = [tf.float16]
model_tflite = converter.convert()

# Save the model
with open(model_tflite_path, 'wb') as f:
    f.write(model_tflite)