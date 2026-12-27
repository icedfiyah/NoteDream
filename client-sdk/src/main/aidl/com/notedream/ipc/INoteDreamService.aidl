package com.notedream.ipc;

import android.os.ParcelFileDescriptor;
import android.os.SharedMemory;
import com.notedream.ipc.ModelMetadataParcel;
import com.notedream.ipc.InferenceRequestParcel;
import com.notedream.ipc.EngineConfigParcel;
import com.notedream.ipc.TelemetryParcel;
import com.notedream.ipc.ITokenCallback;
import java.util.List;

interface INoteDreamService {
    TelemetryParcel getTelemetry();

    List<ModelMetadataParcel> listModels();

    boolean loadModel(String ggufPath, in EngineConfigParcel config);

    void unloadModel();

    void generate(in InferenceRequestParcel request, ITokenCallback callback);

    void generateSharedMemory(in InferenceRequestParcel request, in SharedMemory promptMemory, int promptByteLength, ITokenCallback callback);

    void cancelRequest(String requestId);

    float[] computeEmbeddings(String text);

    // Appended strictly at the end for Binder transaction backward compatibility.
    String getSidecarsJson();

    String loadSidecarJson(String role, String backend, String modelPath);

    boolean unloadSidecar(String role);

    String rerankJson(String query, String documentsJson, int topN);

    String encodeAudioSharedMemory(in SharedMemory audioMemory, int byteLength, int sampleRate, boolean isWav);

    String getSteeringStateJson();

    String applySteeringJson(String requestJson);

    String probeActivationsJson(String prompt, int topK, boolean applySteering);
}