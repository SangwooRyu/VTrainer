
import { COMMAND_VTRAINER_RESULT } from './constants';
import {
    getRemoteParticipants,
    isParticipantModerator,
    isLocalParticipantModerator
 } from '../base/participants';

/**
 * Represents a modified MediaStream that detect effects from video.
 * <tt>FaceDetectEffect</tt> does the processing of the original
 * video stream.
 */
export default class VTrainer {
    /**
     * Represents a modified video MediaStream track.
     */
    constructor(dispatch, getState) {
        const state = getState();
        const { faceDetect = {} } = state['features/base/config'].testing || {};
        const {
            referenceInterval = (1000 / 5),
            frameInterval = 1000,
            patience,
            showResult = false
        } = faceDetect;

        // Bind event handler so it is only bound once for every instance.
        this._conference = state['features/base/conference'].conference;
        this._sender = state['features/base/participants'].local.id;
        this._isModerator = isLocalParticipantModerator(state);
        this._dispatch = dispatch;
        this._getState = getState;
        this._frameInterval = referenceInterval;
        this._initialized = false;
        this._isWaiting = false;
        this._showResult = showResult;
        this._enabled = false;
        this._prevStatus = -1;
        this._timerId = null;
        this._timestamp = 0;
        this._frames = [];
        this._patience = patience;
        this._statusList = [];

        this._inputVideo = document.getElementById('localVideo_container');

        this._worker = new Worker(
            new URL('./worker.js', import.meta.url),
            { name: 'workerV', type: 'module' }
        );

        this._onMessage = this._onMessage.bind(this);
        this._worker.onmessage = this._onMessage;
        this._worker.postMessage({ command: 'initialize'});
        this._loop = this._loop.bind(this);
    }

    /**
     * Represents the run OnnxRuntimeWeb Interference.
     *
     * @returns {void}
     */
    async runInference() {
        if (!this._initialized) {
            // console.log('face-detect worker is not initialized.');
            return;
        }

        if (this._isWaiting) {
            return;
        }

        this._inputVideo = document.getElementById('localVideo_container');
        const { videoWidth, videoHeight } = this._inputVideo;
        if (!this._videoCanvas && videoWidth > 0 && videoHeight > 0) {
            this._videoCanvas = document.createElement('canvas');
            this._videoCanvas.width = videoWidth;
            this._videoCanvas.height = videoHeight;
            this._videoContext = this._videoCanvas.getContext('2d');
            console.log('videoCanvas:', videoWidth, videoHeight);
        }

        if (this._enabled) {
            const state = this._getState();
            const exercise = state['features/vtrainer'].exercise;

            if (this._videoCanvas && (!this._ready || this._started)) {
                try {
                    // Get face detect output
                    // console.time('inferenceImage');
                    this._videoContext.drawImage(this._inputVideo, 0, 0, videoWidth, videoHeight);
                    const frame = this._videoContext.getImageData(0, 0, videoWidth, videoHeight);
                    if (this._started) {
                        this._worker.postMessage({ command: 'frame', data: frame, exercise: exercise });
                        this._isWaiting = true;
                    } else {
                        this._frames.push(frame);
                        if (this._frames.length > this._patience) {
                            this._frames.shift();
                            // this._dispatch(setAttentionAnalysisReady(true));
                        }
                    }
                    // console.timeEnd('inferenceImage');
                } catch (e) {
                    // ignore
                    console.error(e);
                }
            }
        }
    }

    _onMessage(event) {
        const result = event.data;

        if (!result.done) {
            console.error('onMessage is failed!', result);
            return;
        }

        if (!this._initialized) {
            if (result.data === 'initialized') {
                this._initialized = true;
                console.log('vtrainer worker is initialized!');
                this._started = true;
                this._isWaiting = false;
                return;
            }
            console.error('VTrainer worker is not initialized.');
            return;
        };

        this._isWaiting = false;

        if (!result.data) {
            return;
        }

        /*if (result.data === 'started') {
            this._started = true;
            return;
        }*/
        console.log('Result Data: ', result.data);

        let { poses, res } = result.data;

        // TODO
        // res를 moderator에게 보냄

        const state = this._getState();
        const remoteParticipants = getRemoteParticipants(state);
        const conf = this._conference;
        const sender = this._sender;

        remoteParticipants.forEach(function (value, key) {
            const isMod = isParticipantModerator(value);
            if (isMod){
                conf.sendMessage({
                    type: COMMAND_VTRAINER_RESULT,
                    sender: sender,
                    result: res[0]
                }, key); 
            }
        });

        const largeVideo = document.getElementById('largeVideo');
        const rc = largeVideo.getClientRects()[0];
        const { videoWidth, videoHeight } = this._inputVideo;

        if (rc && videoWidth > 0 && videoHeight > 0 && this._showResult) {
            if (!this._canvas) {
                console.log('largeVideo.canvas:', videoWidth, videoHeight);
                this._canvas = document.createElement('canvas');
                document.body.appendChild(this._canvas);
                this._canvas.className = 'face-detect-canvas';
                this._canvas.width = videoWidth;
                this._canvas.height = videoHeight;
            }
            this._canvas.style.left = rc.x;
            this._canvas.style.top = rc.y;
            this._canvas.style.width = `${rc.width}px`;
            this._canvas.style.height = `${rc.height}px`;
            this._ctx = this._canvas?.getContext('2d');
            
            this._ctx.clearRect(0, 0, videoWidth, videoHeight);
            if (!this._enabled) return;
      
            if (poses[0]['keypoints'].length) {
                for (let i = 0; i < poses[0]['keypoints'].length; i++) {
                    const {x, y} = poses[0]['keypoints'][i];
                    this._ctx.beginPath();
                    this._ctx.fillStyle = "red";
                    this._ctx.arc(videoWidth - x, y, 2, 0, 2 * Math.PI);
                    this._ctx.fill();
                }
            }
        }


        if (!this._started) {
            return;
        }
    }

    /**
     * Loop function to detect a face.
     *
     * @private
     * @returns {void}
     */
    async _loop(timestamp) {
        if ((timestamp - this._timestamp) > this._frameInterval) {
            this._timestamp = timestamp;
            await this.runInference();
            this._enabled = true;
            
            //this._enabled = isAttentionAnalysisEnabled(this._getState());
        }
        
        this._timerId = requestAnimationFrame(this._loop);
    }

    /**
     * Starts loop to capture video frame and render the AR object.
     *
     * @param {MediaStream} stream - Stream to be used for processing.
     * @returns {MediaStream} - The stream with the applied effect.
     */
    init() {
        this._timerId = requestAnimationFrame(this._loop);
    }

    /**
     * Start the inference.
     *
     * @returns {void}
     */
    start() {
        const frameInterval = 1000;

        this._frameInterval = frameInterval;
        //this._worker.postMessage({ command: 'inference', data: this._frames });
        this._frames = [];
        this._isWaiting = true;
    }

    /**
     * Stops the capture and render loop.
     *
     * @returns {void}
     */
    stop() {
        if (this._timerId) {
            cancelAnimationFrame(this._timerId);
            this._timerId = null;
        }
    }
};