// @flow

import { getCurrentConference } from '../base/conference';
import { JitsiConferenceEvents } from '../base/lib-jitsi-meet';
import { StateListenerRegistry } from '../base/redux';
import {
    NOTIFICATION_TIMEOUT,
    NOTIFICATION_TYPE,
    showNotification
} from '../notifications';
import {
    enableVTrainer,
    changeExerciseType,
    updateStatus
} from './actions';

import { COMMAND_CHANGE_ENABLE, COMMAND_CHANGE_EXERCISE, COMMAND_VTRAINER_RESULT } from './constants';


StateListenerRegistry.register(
    state => getCurrentConference(state),
    (conference, store, previousConference) => {
        if (conference && conference !== previousConference) {
            const receiveMessage = (_, data) => {
                switch (data.type) {
                case COMMAND_CHANGE_ENABLE: {
                    const { enable } = data;
                    store.dispatch(enableVTrainer(enable));
                    //console.log('Message!: ', enable);


                    break;
                }
                case COMMAND_CHANGE_EXERCISE: {
                    const { exercise } = data;
                    //console.log('Message!: ', exercise);
                    store.dispatch(changeExerciseType(exercise));

                    break;
                }
                case COMMAND_VTRAINER_RESULT: {
                    const { sender, result } = data;
                    //console.log(`Message from ${sender}: ${result}`);
                    store.dispatch(updateStatus(sender, result));

                    break;
                }
                }
            };

            conference.on(JitsiConferenceEvents.ENDPOINT_MESSAGE_RECEIVED, receiveMessage);
            conference.on(JitsiConferenceEvents.NON_PARTICIPANT_MESSAGE_RECEIVED, receiveMessage);
        }
    }
);
