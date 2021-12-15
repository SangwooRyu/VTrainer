import * as tf from '@tensorflow/tfjs';

const input_shape = {
    height: 224,
    width: 224
};

const models = {
    js: {
        crunch: '/libs/crunch/crunch.json',
        pushup: '/libs/pushup/pushup.json',
        plank: '/libs/plank/plank.json' 
    },
    tflite: {
        crunch: 'libs/crunch.tflite',
        pushup: 'libs/pushup.tflite',
        plank: 'libs/plank.tflite'
    }
};

export default class PushupTFjs {
    constructor() {
    }

    async predict(input) {
        if (!this.model) {
            this.model = await tf.loadGraphModel(models.js.pushup);
        }

        console.log('Running Pushup Model');

        const p = await this.model.executeAsync(input);
        p.print();
        const p_arr = p.array();
        
        p.dispose();
        return p_arr;
    }
}