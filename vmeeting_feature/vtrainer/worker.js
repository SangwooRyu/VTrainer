'use strict';

import * as poseDetection from '@tensorflow-models/pose-detection';

import * as tf from '@tensorflow/tfjs';
import { isEqual, map } from 'lodash';


import '@tensorflow/tfjs-backend-webgl';

import CrunchModel from './CrunchModel';
import PushupModel from './PushupModel';
import PlankModel from './PlankModel';


async function inferenceFrame(model, frame, pose) {
  //TODO
  //construct valid input
  //뒤에서부터 8개쓰는게 맞음

  /*const input = {
    'vid': tf.ones([1, 8, 3, 224, 224]),
    'pose': tf.ones([1, 8, 19, 2])
  }*/

  const target_frames = frame.slice(-8);
  const target_pose = pose.slice(-8);

  const input = {
    'vid': tf.stack(target_frames).expandDims(0),
    'pose': tf.tensor(target_pose).expandDims(0)
  }

  //console.log(input['vid'].shape);
  //console.log(input['pose'].shape);

  const probs = await model.predict(input);
  input['vid'].dispose();
  input['pose'].dispose();

  return probs;
}

function formatPose(pose){
  const valid_idx = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
  let result_pose = [];

  for (let i = 0; i < valid_idx.length; i++) {
    const idx = valid_idx[i];
    const {x, y, score} = pose[idx];
    
    const temp_point = [x, y];

    result_pose.push(temp_point);
  }
  const up_ref_point_1 = {
     'x': pose[11]['x'],
     'y': pose[11]['y']
  };
  const up_ref_point_2 = {
    'x': pose[12]['x'],
    'y': pose[12]['y']
 };
  const up_ref_point = {
    'x': (up_ref_point_1['x'] + up_ref_point_2['x']) / 2.0,
    'y': (up_ref_point_1['y'] + up_ref_point_2['y']) / 2.0
  };

  const down_ref_point_1 = {
    'x': pose[23]['x'],
    'y': pose[23]['y']
  };
  const down_ref_point_2 = {
    'x': pose[24]['x'],
    'y': pose[24]['y']
  };
  const down_ref_point = {
    'x': (down_ref_point_1['x'] + down_ref_point_2['x']) / 2.0,
    'y': (down_ref_point_1['y'] + down_ref_point_2['y']) / 2.0
  };

  // Back
  const back_point = [
    up_ref_point['x'] * (2.0 / 3.0) + down_ref_point['x'] * (1.0 / 3.0),
    up_ref_point['y'] * (2.0 / 3.0) + down_ref_point['y'] * (1.0 / 3.0),
  ];
  result_pose.push(back_point);

  // Waist
  const waist_point = [
    up_ref_point['x'] * (1.0 / 3.0) + down_ref_point['x'] * (2.0 / 3.0),
    up_ref_point['y'] * (1.0 / 3.0) + down_ref_point['y'] * (2.0 / 3.0),
  ];
  result_pose.push(waist_point);

  //console.log(result_pose);

  return result_pose;
}

addEventListener('message', async event => {
  const { command, data, exercise } = event.data;
  // console.log('worker:', command, data);

  if (command === 'initialize') {
    console.time('initialize');
    await tf.ready();
    // await tf.setBackend('webgl');
    console.log('TensorFlow backend:', tf.getBackend());

    self.inputPoses = [];
    self.inputFrames = [];
    
    self.model_crunch = new CrunchModel();
    self.model_plank= new PlankModel();
    self.model_pushup = new PushupModel();

    const pose_model = poseDetection.SupportedModels.BlazePose;
    const detectorConfig = {
      runtime: 'tfjs', //'mediapipe' or 'tfjs'
      modelType: 'lite'
    };
    
    self.pose_detector = await poseDetection.createDetector(pose_model, detectorConfig);
    //self.pose_detector = await poseDetection.createDetector(poseDetection.SupportedModels.MoveNet);
    console.timeEnd('initialize');

    postMessage({ done: true, data: 'initialized' });
    return;
  } else {
    try {
      //console.log('  Tensors before:', tf.memory().numTensors);
      let frame = tf.browser.fromPixels(data);
      if (!frame || !frame.shape[0] || !frame.shape[1]) {
          console.error('runInference is failed. frame is empty');
          postMessage({ done: true });
          return;
      }
      const estimationConfig = {flipHorizontal: true};
      const poses = await self.pose_detector.estimatePoses(frame, estimationConfig);
      //console.log(poses);
      if(poses.length === 0){
        console.error('inferenceFrame is failed.', 'No pose detected');
        postMessage({ done: true });
        return;
      }

      const formattedPose = formatPose(poses[0]['keypoints']);
      
      if (self.inputPoses.length < 8) {
        self.inputPoses.push(formattedPose);
      }
      else{
        self.inputPoses.shift();
        self.inputPoses.push(formattedPose);
      }

      if (self.inputFrames.length < 8) {
        const resized = tf.image.resizeBilinear(frame, [224, 224]);
        const transposed = resized.transpose([2, 0, 1]);
        self.inputFrames.push(transposed);
        resized.dispose();
        frame.dispose();
      }
      else{
        const removed = self.inputFrames.shift();
        removed.dispose();

        const resized = tf.image.resizeBilinear(frame, [224, 224]);
        const transposed = resized.transpose([2, 0, 1]);
        self.inputFrames.push(transposed);
        resized.dispose();
        frame.dispose();
      }

      if (self.inputPoses.length < 8 || self.inputFrames.length < 8){
        console.error('inferenceFrame is failed.', 'Not enough frames/poses');
        postMessage({ done: true });
        return;
      }

      var target_model = null;

      if (exercise === 'crunch')
        target_model = self.model_crunch;
      else if (exercise === 'plank')
        target_model = self.model_plank;
      else if (exercise === 'pushup')
        target_model = self.model_pushup;
      else{
        console.error('inferenceFrame is failed.', 'Invalid exercise type');
        postMessage({ done: true });
      }

      let res = await inferenceFrame(target_model, self.inputFrames, self.inputPoses);
      //frame.dispose();
      //console.log('  Tensors after:', tf.memory().numTensors);

      postMessage({ done: true, data: { poses, res }});
    } catch (err) {
      console.error('inferenceFrame is failed.', err);
      postMessage({ done: true });
    }
  }
});