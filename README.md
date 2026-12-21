# VTrainer: Mobile Video Conferencing for Fitness Training

A mobile video conferencing system that analyzes exercise
postures and provides real-time feedback to instructors.
The system supports push-ups, crunches, and planks.

## Key Features

- On-device pose estimation using TensorFlow.js BlazePose.
- Exercise repetition counting based on joint angles.
- Multi-label exercise posture classification using a
  MobileNetV3-based model with video frames and pose heatmaps.
- Optimized inference pipeline for mobile devices.
- Real-time visualization of participants' exercise status
  and repetition counts on the instructor's screen.

## Technologies

- WebRTC
- TensorFlow.js / BlazePose
- PyTorch / MobileNetV3
- ONNX / TensorFlow
- Web Workers / XMPP
