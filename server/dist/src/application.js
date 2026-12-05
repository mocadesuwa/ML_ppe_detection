"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.ApplicationError = void 0;
/** Error whose HTTP status and message can be returned unchanged. */
class ApplicationError extends Error {
    status;
    constructor(status, message) {
        super(message);
        this.name = "ApplicationError";
        this.status = status;
    }
}
exports.ApplicationError = ApplicationError;
