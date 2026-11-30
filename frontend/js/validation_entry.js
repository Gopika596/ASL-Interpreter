import {installValidation} from './validation.js';
import {setMode,resetValidationAttempt} from './translator.js';
import {liveCapture} from './live_capture.js';
installValidation({setMode,reset:resetValidationAttempt,capture:liveCapture});
