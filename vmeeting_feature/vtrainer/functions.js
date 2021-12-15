// @flow

import axios from 'axios';
import { getAuthUrl } from '../../api/url';


export function getVTrainer(state) {
    const { instance } = state['features/vtrainer'];
    return instance;
}