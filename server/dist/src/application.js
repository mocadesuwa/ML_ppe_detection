"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.ApplicationError = void 0;
/** Error whose HTTP status and message can be returned unchanged. */
class ApplicationError extends Error {
    status;
    code;
    constructor(status, message, code) {
        super(message);
        this.name = "ApplicationError";
        this.status = status;
        this.code = code;
    }
}
exports.ApplicationError = ApplicationError;
