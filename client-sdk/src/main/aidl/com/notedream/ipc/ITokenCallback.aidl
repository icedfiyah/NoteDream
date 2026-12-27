package com.notedream.ipc;

oneway interface ITokenCallback {
    void onToken(String requestId, String piece, boolean isFinal);
    void onError(String requestId, String message);
}