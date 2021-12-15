// @flow

import { CONFERENCE_LEFT } from '../base/conference';
import { CONNECTION_ESTABLISHED } from '../base/connection';
import {
    getParticipantPresenceStatus,
    PARTICIPANT_JOINED,
    PARTICIPANT_LEFT,
    PARTICIPANT_UPDATED
} from '../base/participants';
import { batch, MiddlewareRegistry } from '../base/redux';
import { PREJOIN_INITIALIZED, PREJOIN_START_CONFERENCE } from '../prejoin';

import {
    initVTrainer,
    startVTrainer,
    stopVTrainer
} from './actions';

import './subscriber';

MiddlewareRegistry.register(store => next => action => {
    switch (action.type) {
    case PREJOIN_INITIALIZED: {
        //store.dispatch(initVTrainer());
        break;
    }
    case PREJOIN_START_CONFERENCE: {
        //store.dispatch(startVTrainer());
        break;
    }
    case CONFERENCE_LEFT:{
        store.dispatch(stopVTrainer());
        break;
    }
    }

    return next(action);
});