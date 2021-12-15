// @flow

import { ReducerRegistry } from '../base/redux';

import {
    TOGGLE_VTRAINER,
    START_VTRAINER,
    STOP_VTRAINER,
    INIT_VTRAINER,
    CHANGE_EXERCISE_TYPE,
    UPDATE_VTRAINER_STATUS
} from './actionTypes';

const DEFAULT_STATE = {
    enabled: false,
    exercise: 'crunch',
    instance: null,
    status: {}
};

/**
 * Reduces the Redux actions of the feature features/vtrainer.
 */
ReducerRegistry.register('features/vtrainer', (state = DEFAULT_STATE, action) => {
    const { type, ...data } = action;
    const { enabled, exercise, instance, sender, status } = action;

    switch (action.type) {
    case TOGGLE_VTRAINER: {
        return {
            ...state,
            enabled
        };
    }
    case CHANGE_EXERCISE_TYPE: {
        return {
            ...state,
            exercise
        };
    }
    case UPDATE_VTRAINER_STATUS: {
        let new_status = state.status;
        /*if (!(sender in state.status)){
            new_status[sender] = status;
        }
        else {
            new_status[sender] = status;
        }*/
        new_status[sender] = status;

        return {
            ...state,
            status: new_status
        }
    }
    case INIT_VTRAINER:
    case START_VTRAINER:
    case STOP_VTRAINER:
        return {
            ...state,
            ...data
        };

    default:
        return state;
    }
});