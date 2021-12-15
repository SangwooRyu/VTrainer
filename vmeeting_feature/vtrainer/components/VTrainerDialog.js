// @flow

import Spinner from '@atlaskit/spinner';
import DropdownMenu, {
    DropdownItem,
    DropdownItemGroup
} from '@atlaskit/dropdown-menu';
import axios from 'axios';
import React, { useState, useEffect, useCallback, useRef } from 'react';
import { getAuthUrl } from '../../../api/url';

import { Dialog, hideDialog, openDialog } from '../../base/dialog';
import { translate } from '../../base/i18n';
import { connect } from '../../base/redux';
import { Switch } from '../../base/react';
import { Tooltip } from '../../base/tooltip';
import { showErrorNotification, showWarningNotification } from '../../notifications';
import { enableVTrainer, changeExerciseType } from '../actions';
import { COMMAND_CHANGE_ENABLE, COMMAND_CHANGE_EXERCISE } from '../constants';


const COL_WIDTH = 105 + 9;
const ROW_HEIGHT = 60 + 8;

type Props = {
    conference: Object,

    _enabled: Boolean,

    exerciseType: String,

    /**
     * The redux {@code dispatch} function.
     */
    dispatch: Function,

    /**
     * Invoked to obtain translated strings.
     */
    t: Function
};

const onError = event => {
    event.target.style.display = 'none';
};


/**
 * Renders virtual background dialog.
 *
 * @returns {ReactElement}
 */
function VTrainer({
    conference,
    _enabled,
    exerciseType,
    dispatch,
    t
}: Props) {
    const [ loading, setLoading ] = useState(false);
    const [ enabled, setEnable ] = useState(_enabled);
    const [ typeDropdownOpen, setTypeDropdownOpen ] = useState(false);
    const [ currentType, setCurrentType ] = useState(exerciseType);

    /**
     * Loads images from server.
     */
    useEffect(() => {
        console.log('VTrainer Option');
    }, []);

    const cancelVTrainer = useCallback(async () => {
        console.log('Cancel Vtrainer');
        dispatch(hideDialog());
    }, [ dispatch ]);

    const applyVTrainer = (() => {
        console.log('Apply Vtrainer');

        if(enabled !== _enabled){
            dispatch(enableVTrainer(enabled));
            conference.sendMessage({
                type: COMMAND_CHANGE_ENABLE,
                enable: enabled
            }); 
        }
        
        if(currentType !== exerciseType){
            dispatch(changeExerciseType(currentType));
            conference.sendMessage({
                type: COMMAND_CHANGE_EXERCISE,
                exercise: currentType
            });
        }

        dispatch(hideDialog());
    });

    const onToggleEnable = (() => {
        const newValue = !enabled
        setEnable(newValue);
    });

    const onChangeTypeDropdown = (() => {
        const newValue = !typeDropdownOpen
        setTypeDropdownOpen(newValue);
    });

    const onTypeItemSelect = ((e) => {
        const selected = e.currentTarget.getAttribute('data-framerate');

        setCurrentType(selected);
    });

    return (
        <Dialog
            className = 'vtrainer-dialog-content'
            hideCancelButton = { false }
            okKey = { 'vtrainer.apply' }
            onCancel = { cancelVTrainer }
            onSubmit = { applyVTrainer }
            submitDisabled = { loading }
            titleKey = { 'vtrainer.title' } >
            <div className = 'vtrainer-content'>
                {loading ? (
                    <div className = 'vtrainer-loading'>
                    <Spinner
                        isCompleting = { false }
                        size = 'small' />
                    </div>
                ) : (
                    <>
                    <div id = 'enable-section'>
                        <p
                            className = 'description'
                            role = 'banner'>
                            { t('vtrainer.enableDialogText') }
                        </p>
                        <div className = 'control-row'>
                            <label htmlFor = 'enable-section-switch'>
                                { t('vtrainer.toggleLabel') }
                            </label>
                            <Switch
                                id = 'vtrainer-section-switch'
                                onValueChange = { onToggleEnable }
                                value = { enabled } />
                        </div>
                    </div>
                    <div className = 'separator-line' />
                    {
                        enabled? (
                            <div id = 'setting-section'>
                                <p
                                    className = 'description'
                                    role = 'banner'>
                                    { t('vtrainer.selectExerciseText') }
                                </p>
                                <div className = 'control-row'>
                                    <label htmlFor = 'setting-section-dropdown'>
                                        { t('vtrainer.selectExercise') }
                                    </label>
                                    <DropdownMenu
                                        isOpen = { typeDropdownOpen }
                                        onOpenChange = { onChangeTypeDropdown }
                                        shouldFitContainer = { true }
                                        trigger = { `${t('vtrainer.' + currentType)}` }
                                        triggerButtonProps = {{
                                            shouldFitContainer: true
                                        }}
                                        triggerType = 'button'>
                                        <DropdownItemGroup>
                                            <DropdownItem
                                                data-framerate = { 'crunch' }
                                                key = { 'crunch' }
                                                onClick = { onTypeItemSelect }>
                                                { `${t('vtrainer.crunch')}` }
                                            </DropdownItem>
                                            <DropdownItem
                                                data-framerate = { 'pushup' }
                                                key = { 'pushup' }
                                                onClick = { onTypeItemSelect }>
                                                { `${t('vtrainer.pushup')}` }
                                            </DropdownItem>
                                            <DropdownItem
                                                data-framerate = { 'plank' }
                                                key = { 'plank' }
                                                onClick = { onTypeItemSelect }>
                                                { `${t('vtrainer.plank')}` }
                                            </DropdownItem>
                                        </DropdownItemGroup>
                                    </DropdownMenu>
                                </div>
                            </div>
                        ): null
                    }
                    </>
                )}
            </div>
        </Dialog>
    );
}

/**
 * Maps (parts of) the Redux state to the associated props for the
 * {@code VirtualBackgroundDialog} component.
 *
 * @param {Object} state - The Redux state.
 * @private
 * @returns {Object}
 */
function _mapStateToProps(state) {
    const conference = state['features/base/conference'].conference;
    const enabled = state['features/vtrainer'].enabled;
    const exerciseType = state['features/vtrainer'].exercise;

    return {
        conference: conference,
        _enabled: enabled,
        exerciseType: exerciseType
    };
}

export default translate(connect(_mapStateToProps)(VTrainer));
