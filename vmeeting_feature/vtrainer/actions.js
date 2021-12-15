import { filter } from 'lodash';

import { getCurrentConference } from '../base/conference';
import { IconCameraEmptyDisabled } from '../base/icons';
import {
    getLocalParticipant,
    getRemoteParticipants,
    getRemoteParticipantsSorted,
    isLocalParticipantModerator
} from '../base/participants';

import {
    TOGGLE_VTRAINER,
    INIT_VTRAINER,
    STOP_VTRAINER,
    START_VTRAINER,
    CHANGE_EXERCISE_TYPE,
    UPDATE_VTRAINER_STATUS
} from './actionTypes';
import {
    getVTrainer
} from './functions';
import VTrainer from './VTrainer';


export function enableVTrainer(enable) {
    return function(dispatch, getState) {
        console.log('==> enableVTrainer');
        const state = getState();
        const prev_enable = state['features/vtrainer'].enable;

        if (prev_enable === enable) // if enable state not changed
            return;

        // Not to make multiple instance
        if (enable && state['features/vtrainer'].instance)
            return;
        if (!isLocalParticipantModerator(state)){
            if (enable){
                //Init Vtrainer
                dispatch(initVTrainer());
                //Start Vtrainer
                dispatch(startVTrainer());
            }
            else{
                //Stop Vtrainer
                dispatch(stopVTrainer());
            }
        }

        dispatch({
            type: TOGGLE_VTRAINER,
            enabled: enable
        });
    };
}

export function initVTrainer() {
    return function(dispatch, getState) {
        if (!MediaStreamTrack.prototype.getSettings && !MediaStreamTrack.prototype.getConstraints) {
            throw new Error('VTrainer not supported!');
        }
    
        const state = getState();
        
        console.log('==> initVTrainer');
        const instance = new VTrainer(dispatch, getState);
        instance.init();

        dispatch({
            type: INIT_VTRAINER,
            instance
        });
    };
}

export function startVTrainer() {
    return function(dispatch, getState) {
        console.log('==> startVTrainer');
        const state = getState();
        const instance = getVTrainer(state);
        instance?.start();

        dispatch({
            type: START_VTRAINER,
            instance
        });
    };
}

export function stopVTrainer() {
    return function(dispatch, getState) {
        console.log('==> stopVTrainer');
        const state = getState();
        const instance = getVTrainer(state);
        instance?.stop();

        dispatch({
            type: STOP_VTRAINER,
            instance: null
        });
    };
}

export function changeExerciseType(exercise) {
    return function(dispatch, getState) {
        console.log('==> changeExerciseType');
        const state = getState();
        const prev_exercise = state['features/vtrainer'].exercise;

        if (prev_exercise === exercise) // if enable state not changed
            return;

        dispatch({
            type: CHANGE_EXERCISE_TYPE,
            exercise: exercise
        });
    };
}

export function updateStatus(sender, result){
    return function(dispatch, getState) {
        console.log('==> updateStaus');

        dispatch({
            type: UPDATE_VTRAINER_STATUS,
            sender: sender,
            status: result
        });
    };
}