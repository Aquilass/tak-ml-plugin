package com.atakmap.android.image_detection_plugin;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.net.Uri;
import android.os.Environment;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.SeekBar;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Size;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.core.app.ActivityCompat;

import com.atak.plugins.impl.PluginLayoutInflater;
import com.atakmap.android.dropdown.DropDown.OnStateListener;
import com.atakmap.android.dropdown.DropDownReceiver;
import com.atakmap.android.image_detection_plugin.plugin.R;
import com.atakmap.android.maps.MapGroup;
import com.atakmap.android.maps.MapItem;
import com.atakmap.android.maps.MapView;

import org.pytorch.IValue;
import org.pytorch.LiteModuleLoader;
import org.pytorch.Module;
import org.pytorch.Tensor;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

// TAK-ML Integration
import com.atakmap.android.takml_android.ModelTypeConstants;
import com.atakmap.android.takml_android.Takml;
import com.atakmap.android.takml_android.TakmlModel;

// CoT Marker Support
import com.atakmap.android.cot.CotMapComponent;
import com.atakmap.android.maps.Marker;
import com.atakmap.coremap.cot.event.CotDetail;
import com.atakmap.coremap.cot.event.CotEvent;
import com.atakmap.coremap.cot.event.CotPoint;
import com.atakmap.coremap.maps.coords.GeoPoint;
import com.atakmap.coremap.maps.time.CoordinatedTime;

// Sensor imports for compass/orientation
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

public class ImageDetectionDropDownReceiver extends DropDownReceiver implements OnStateListener, SensorEventListener {

    public static final String TAG = ImageDetectionDropDownReceiver.class.getSimpleName();
    public static final String SHOW_PLUGIN = "com.atakmap.android.image_detection_plugin.SHOW_PLUGIN";

    private final View templateView;
    private final Context pluginContext;

    // UI Elements
    private TextureView cameraPreview;
    private ImageView imageView;
    private TextView resultTextView;
    private TextView overlayText;
    private BoundingBoxOverlay boundingBoxOverlay;
    private Spinner modelSpinner;

    // Detection List UI
    private LinearLayout detectionListPanel;
    private LinearLayout detectionListHeader;
    private ListView detectionListView;
    private TextView detectionListTitle;
    private DetectionListAdapter detectionListAdapter;
    private List<DetectionListAdapter.DetectionItem> pendingDetections = new ArrayList<>();
    private boolean detectionListExpanded = false;

    // Track created markers for deletion
    private List<String> createdMarkerUids = new ArrayList<>();

    // Camera2 API
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private CaptureRequest.Builder previewRequestBuilder;
    private HandlerThread backgroundThread;
    private Handler backgroundHandler;
    private Size previewSize;

    // Model Selection
    private enum ModelType { VISDRONE, YOLOV8 }
    private ModelType currentModel = ModelType.VISDRONE;

    // PyTorch Model (VisDrone)
    private Module pytorchModule;
    private String[] visdroneLabels;

    // ONNX Model (YOLOv8)
    private OrtEnvironment ortEnv;
    private OrtSession ortSession;
    private String[] cocoLabels;

    // Model config
    private static final int INPUT_SIZE_NORMAL = 640;
    private static final int INPUT_SIZE_FAST = 320;
    private int currentInputSize = INPUT_SIZE_NORMAL;  // Can toggle between fast/normal mode
    private boolean fastMode = false;
    private float confidenceThreshold = 0.25f;  // Adjustable via UI
    private static final float IOU_THRESHOLD = 0.45f;

    // TAK-ML Integration
    private Takml TAKML;
    private static final String TAKML_MODEL_DIR = "atak/tools/takml/models";
    private boolean takmlInitialized = false;

    // CoT Marker Settings
    private boolean enableCotMarkers = false;
    private GeoPoint lastKnownLocation = null;

    // MiDaS Depth Estimation
    private OrtSession midasSession;
    private static final int MIDAS_INPUT_SIZE = 256;
    private boolean midasLoaded = false;

    // Sensor Manager for compass (azimuth)
    private SensorManager sensorManager;
    private Sensor accelerometer;
    private Sensor magnetometer;
    private float[] gravity;
    private float[] geomagnetic;
    private float currentAzimuth = 0f; // Device heading in degrees (0-360)

    // Camera parameters for distance estimation
    private static final float CAMERA_HORIZONTAL_FOV = 70f; // Typical phone camera FOV in degrees
    private static final float CAMERA_VERTICAL_FOV = 50f;

    // Known object sizes for distance calibration (in meters)
    private static final float PERSON_HEIGHT = 1.7f;
    private static final float CAR_WIDTH = 1.8f;
    private static final float TRUCK_WIDTH = 2.5f;

    // Detection state
    private AtomicBoolean isDetecting = new AtomicBoolean(false);
    private AtomicBoolean isProcessing = new AtomicBoolean(false);
    private long lastDetectionTime = 0;
    private static final long DETECTION_INTERVAL_MS = 300;
    private int frameCount = 0;
    private long fpsStartTime = 0;

    public ImageDetectionDropDownReceiver(final MapView mapView, final Context context) {
        super(mapView);
        this.pluginContext = context;
        templateView = PluginLayoutInflater.inflate(context, R.layout.image_detection_layout, null);

        // Initialize TAK-ML
        initTakml();

        // Initialize sensors for compass
        initSensors();

        // Initialize models
        initModelsAsync();
    }

    /**
     * Initialize sensors for compass/orientation
     */
    private void initSensors() {
        try {
            sensorManager = (SensorManager) pluginContext.getSystemService(Context.SENSOR_SERVICE);
            if (sensorManager != null) {
                accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
                magnetometer = sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD);

                if (accelerometer != null) {
                    sensorManager.registerListener(this, accelerometer, SensorManager.SENSOR_DELAY_UI);
                }
                if (magnetometer != null) {
                    sensorManager.registerListener(this, magnetometer, SensorManager.SENSOR_DELAY_UI);
                }
                Log.d(TAG, "Sensors initialized for compass");
            }
        } catch (Exception e) {
            Log.e(TAG, "Failed to initialize sensors", e);
        }
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (event.sensor.getType() == Sensor.TYPE_ACCELEROMETER) {
            gravity = event.values.clone();
        } else if (event.sensor.getType() == Sensor.TYPE_MAGNETIC_FIELD) {
            geomagnetic = event.values.clone();
        }

        if (gravity != null && geomagnetic != null) {
            float[] R = new float[9];
            float[] I = new float[9];

            if (SensorManager.getRotationMatrix(R, I, gravity, geomagnetic)) {
                float[] orientation = new float[3];
                SensorManager.getOrientation(R, orientation);

                // Convert from radians to degrees
                currentAzimuth = (float) Math.toDegrees(orientation[0]);
                if (currentAzimuth < 0) {
                    currentAzimuth += 360;
                }
            }
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
        // Not used
    }

    /**
     * Initialize TAK-ML framework and register models
     */
    private void initTakml() {
        try {
            TAKML = new Takml(pluginContext);
            Log.d(TAG, "TAK-ML initialized successfully");
            takmlInitialized = true;
        } catch (Exception e) {
            Log.e(TAG, "Failed to initialize TAK-ML", e);
            takmlInitialized = false;
        }
    }

    /**
     * Register a model with TAK-ML for model management
     */
    private void registerModelWithTakml(String modelName, String assetName, String extension) {
        if (!takmlInitialized || TAKML == null) {
            Log.w(TAG, "TAK-ML not initialized, skipping model registration");
            return;
        }

        try {
            // Copy model to TAK-ML models directory
            Uri modelUri = copyModelToTakmlDir(assetName);
            if (modelUri == null) {
                Log.e(TAG, "Failed to copy model to TAK-ML directory: " + assetName);
                return;
            }

            // Create TAK-ML model wrapper
            TakmlModel takmlModel = new TakmlModel.TakmlModelBuilder(
                    modelName,
                    modelUri,
                    extension,
                    ModelTypeConstants.OBJECT_DETECTION
            ).build();

            // Register with TAK-ML
            TAKML.addTakmlModel(takmlModel, true);
            Log.d(TAG, "Model registered with TAK-ML: " + modelName);

        } catch (Exception e) {
            Log.e(TAG, "Failed to register model with TAK-ML: " + modelName, e);
        }
    }

    /**
     * Copy model file to TAK-ML standard models directory
     */
    private Uri copyModelToTakmlDir(String assetName) {
        try {
            // TAK-ML models directory
            File takmlDir = new File(Environment.getExternalStorageDirectory(), TAKML_MODEL_DIR);
            if (!takmlDir.exists()) {
                boolean created = takmlDir.mkdirs();
                Log.d(TAG, "Created TAK-ML models directory: " + created);
            }

            File modelFile = new File(takmlDir, assetName);

            // Skip if already exists
            if (modelFile.exists()) {
                Log.d(TAG, "Model already exists in TAK-ML directory: " + modelFile.getAbsolutePath());
                return Uri.fromFile(modelFile);
            }

            // Copy from assets
            InputStream is = pluginContext.getAssets().open(assetName);
            FileOutputStream fos = new FileOutputStream(modelFile);
            byte[] buffer = new byte[8192];
            int read;
            while ((read = is.read(buffer)) != -1) {
                fos.write(buffer, 0, read);
            }
            fos.close();
            is.close();

            Log.d(TAG, "Model copied to TAK-ML directory: " + modelFile.getAbsolutePath());
            return Uri.fromFile(modelFile);

        } catch (IOException e) {
            Log.e(TAG, "Failed to copy model to TAK-ML directory: " + assetName, e);
            return null;
        }
    }

    private void initModelsAsync() {
        new Thread(() -> {
            try {
                // Initialize ONNX Runtime
                ortEnv = OrtEnvironment.getEnvironment();

                // Load VisDrone model (PyTorch)
                String visdroneModelPath = copyAssetToFile("visdrone.torchscript");
                if (visdroneModelPath != null) {
                    pytorchModule = LiteModuleLoader.load(visdroneModelPath);
                    Log.d(TAG, "VisDrone model loaded successfully");

                    // Register with TAK-ML
                    registerModelWithTakml("VisDrone Object Detection",
                            "visdrone.torchscript", ".torchscript");
                }
                visdroneLabels = loadLabels("visdrone_labels.txt");
                Log.d(TAG, "VisDrone labels: " + Arrays.toString(visdroneLabels));

                // Load YOLOv8 model (ONNX)
                String yoloModelPath = copyAssetToFile("yolov8s.onnx");
                if (yoloModelPath != null) {
                    OrtSession.SessionOptions options = new OrtSession.SessionOptions();
                    ortSession = ortEnv.createSession(yoloModelPath, options);
                    Log.d(TAG, "YOLOv8 model loaded successfully");

                    // Register with TAK-ML
                    registerModelWithTakml("YOLOv8s COCO Detection",
                            "yolov8s.onnx", ".onnx");
                }
                cocoLabels = loadLabels("coco_labels.txt");
                Log.d(TAG, "COCO labels: " + cocoLabels.length + " classes");

                // Load MiDaS depth estimation model (ONNX)
                String midasModelPath = copyAssetToFile("midas_small.onnx");
                if (midasModelPath != null) {
                    OrtSession.SessionOptions midasOptions = new OrtSession.SessionOptions();
                    midasSession = ortEnv.createSession(midasModelPath, midasOptions);
                    midasLoaded = true;
                    Log.d(TAG, "MiDaS depth model loaded successfully");

                    // Register with TAK-ML
                    registerModelWithTakml("MiDaS Depth Estimation",
                            "midas_small.onnx", ".onnx");
                }

                MapView.getMapView().post(() -> {
                    if (resultTextView != null) {
                        updateModelStatus();
                    }
                });
            } catch (Exception e) {
                Log.e(TAG, "Failed to load models", e);
                MapView.getMapView().post(() -> {
                    if (resultTextView != null) {
                        resultTextView.setText("Error loading models: " + e.getMessage());
                    }
                });
            }
        }).start();
    }

    private void updateModelStatus() {
        String status;
        if (currentModel == ModelType.VISDRONE) {
            status = "VisDrone: " + String.join(", ", visdroneLabels);
        } else {
            status = "YOLOv8 COCO: 80 classes (person, car, dog, cat, ...)";
        }
        resultTextView.setText(status + "\nTap START to begin");
    }

    private String copyAssetToFile(String assetName) {
        try {
            Context atakContext = MapView.getMapView().getContext();
            File cacheDir = atakContext.getCacheDir();
            File modelDir = new File(cacheDir, "imagedetection");
            if (!modelDir.exists()) {
                boolean created = modelDir.mkdirs();
                Log.d(TAG, "Created model directory: " + created + " at " + modelDir.getAbsolutePath());
            }

            File outFile = new File(modelDir, assetName);
            if (outFile.exists()) {
                Log.d(TAG, "Model file already exists: " + outFile.getAbsolutePath());
                return outFile.getAbsolutePath();
            }

            Log.d(TAG, "Copying asset to: " + outFile.getAbsolutePath());
            InputStream is = pluginContext.getAssets().open(assetName);
            FileOutputStream fos = new FileOutputStream(outFile);
            byte[] buffer = new byte[4096];
            int read;
            while ((read = is.read(buffer)) != -1) {
                fos.write(buffer, 0, read);
            }
            fos.close();
            is.close();
            Log.d(TAG, "Asset copied successfully: " + outFile.length() + " bytes");
            return outFile.getAbsolutePath();
        } catch (IOException e) {
            Log.e(TAG, "Failed to copy asset: " + assetName, e);
            return null;
        }
    }

    private String[] loadLabels(String assetName) {
        List<String> labelList = new ArrayList<>();
        try {
            BufferedReader reader = new BufferedReader(
                    new InputStreamReader(pluginContext.getAssets().open(assetName)));
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.trim().isEmpty()) {
                    labelList.add(line.trim());
                }
            }
            reader.close();
        } catch (IOException e) {
            Log.e(TAG, "Failed to load labels: " + assetName, e);
            if (assetName.contains("coco")) {
                return new String[]{"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"};
            }
            return new String[]{"pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"};
        }
        return labelList.toArray(new String[0]);
    }

    @Override
    public void onReceive(Context context, Intent intent) {
        final String action = intent.getAction();
        if (action == null) return;

        if (action.equals(SHOW_PLUGIN)) {
            showDropDown(templateView, HALF_WIDTH, FULL_HEIGHT, FULL_WIDTH, HALF_HEIGHT, false);
            setupUI();
        }
    }

    private void setupUI() {
        cameraPreview = templateView.findViewById(R.id.cameraPreview);
        imageView = templateView.findViewById(R.id.imageView);
        resultTextView = templateView.findViewById(R.id.resultTextView);
        overlayText = templateView.findViewById(R.id.overlayText);
        boundingBoxOverlay = templateView.findViewById(R.id.boundingBoxOverlay);
        modelSpinner = templateView.findViewById(R.id.modelSpinner);

        Button startBtn = templateView.findViewById(R.id.startCameraBtn);
        Button stopBtn = templateView.findViewById(R.id.stopCameraBtn);
        Button fileBtn = templateView.findViewById(R.id.selectImageBtn);

        // Setup model spinner - use ATAK context for proper popup display
        String[] modelNames = {"VisDrone (Drone/UAV)", "YOLOv8s COCO (80 classes)"};
        Context atakContext = MapView.getMapView().getContext();
        ArrayAdapter<String> adapter = new ArrayAdapter<>(atakContext,
                android.R.layout.simple_spinner_item, modelNames);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        modelSpinner.setAdapter(adapter);

        modelSpinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> parent, View view, int position, long id) {
                ModelType newModel = position == 0 ? ModelType.VISDRONE : ModelType.YOLOV8;
                if (newModel != currentModel) {
                    // Stop detection before switching models to prevent crash
                    boolean wasDetecting = isDetecting.get();
                    if (wasDetecting) {
                        stopLiveDetection();
                    }
                    currentModel = newModel;
                    updateModelStatus();
                    Log.d(TAG, "Model switched to: " + currentModel);
                    // Restart detection if it was running
                    if (wasDetecting) {
                        startLiveDetection();
                    }
                }
            }

            @Override
            public void onNothingSelected(AdapterView<?> parent) {}
        });

        startBtn.setOnClickListener(v -> startLiveDetection());
        stopBtn.setOnClickListener(v -> stopLiveDetection());
        fileBtn.setOnClickListener(v -> loadImageFromStorage());

        // Clear all markers button
        Button clearAllMarkersBtn = templateView.findViewById(R.id.clearAllMarkersBtn);
        clearAllMarkersBtn.setOnClickListener(v -> clearAllMarkers());

        // Fast mode checkbox - uses 320x320 input instead of 640x640
        CheckBox fastModeCheckbox = templateView.findViewById(R.id.fastModeCheckbox);
        fastModeCheckbox.setOnCheckedChangeListener((buttonView, isChecked) -> {
            fastMode = isChecked;
            currentInputSize = isChecked ? INPUT_SIZE_FAST : INPUT_SIZE_NORMAL;
            String msg = isChecked ? "Fast mode (320x320) - lower accuracy, higher FPS"
                                   : "Normal mode (640x640) - higher accuracy";
            Toast.makeText(MapView.getMapView().getContext(), msg, Toast.LENGTH_SHORT).show();
        });

        // CoT Marker checkbox - now shows/hides the detection list panel
        CheckBox cotCheckbox = templateView.findViewById(R.id.cotMarkerCheckbox);
        cotCheckbox.setOnCheckedChangeListener((buttonView, isChecked) -> {
            setEnableCotMarkers(isChecked);
            // Show/hide detection list panel
            if (detectionListPanel != null) {
                detectionListPanel.setVisibility(isChecked ? View.VISIBLE : View.GONE);
            }
            String msg = isChecked ? "CoT mode enabled - select detections to add to map"
                                   : "CoT mode disabled";
            Toast.makeText(MapView.getMapView().getContext(), msg, Toast.LENGTH_SHORT).show();
        });

        // TAK-ML Settings button
        Button takmlBtn = templateView.findViewById(R.id.takmlSettingsBtn);
        takmlBtn.setOnClickListener(v -> {
            if (TAKML != null && takmlInitialized) {
                showTakmlConfig();
            } else {
                Toast.makeText(MapView.getMapView().getContext(),
                        "TAK-ML not initialized", Toast.LENGTH_SHORT).show();
            }
        });

        // Confidence threshold slider
        SeekBar confidenceSeekBar = templateView.findViewById(R.id.confidenceSeekBar);
        TextView confidenceValueText = templateView.findViewById(R.id.confidenceValueText);
        confidenceSeekBar.setProgress((int)(confidenceThreshold * 100));
        confidenceValueText.setText(String.format("%d%%", (int)(confidenceThreshold * 100)));

        confidenceSeekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                confidenceThreshold = progress / 100f;
                confidenceValueText.setText(String.format("%d%%", progress));
            }
            @Override
            public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override
            public void onStopTrackingTouch(SeekBar seekBar) {
                Log.d(TAG, "Confidence threshold set to: " + confidenceThreshold);
            }
        });

        // Setup Detection List Panel
        setupDetectionListPanel();

        cameraPreview.setSurfaceTextureListener(surfaceTextureListener);

        updateModelStatus();
    }

    /**
     * Setup the detection list panel UI and button handlers
     */
    private void setupDetectionListPanel() {
        detectionListPanel = templateView.findViewById(R.id.detectionListPanel);
        detectionListHeader = templateView.findViewById(R.id.detectionListHeader);
        detectionListView = templateView.findViewById(R.id.detectionListView);
        detectionListTitle = templateView.findViewById(R.id.detectionListTitle);

        Button selectAllBtn = templateView.findViewById(R.id.selectAllBtn);
        Button clearSelectionBtn = templateView.findViewById(R.id.clearSelectionBtn);
        Button confirmMarkersBtn = templateView.findViewById(R.id.confirmMarkersBtn);

        // Initialize adapter - use plugin context for PluginLayoutInflater
        detectionListAdapter = new DetectionListAdapter(pluginContext);
        detectionListView.setAdapter(detectionListAdapter);

        // Header click to expand/collapse list
        detectionListHeader.setOnClickListener(v -> toggleDetectionListExpanded());
        detectionListTitle.setOnClickListener(v -> toggleDetectionListExpanded());

        // Select All button
        selectAllBtn.setOnClickListener(v -> {
            // Expand if collapsed
            if (!detectionListExpanded) {
                toggleDetectionListExpanded();
            }
            detectionListAdapter.selectAll();
            updateDetectionListTitle();
        });

        // Clear Selection button - deletes selected detections from list
        clearSelectionBtn.setOnClickListener(v -> {
            int deleted = detectionListAdapter.deleteSelected();
            if (deleted > 0) {
                Toast.makeText(MapView.getMapView().getContext(),
                        deleted + " detections removed", Toast.LENGTH_SHORT).show();
            } else {
                Toast.makeText(MapView.getMapView().getContext(),
                        "No detections selected", Toast.LENGTH_SHORT).show();
            }
            updateDetectionListTitle();
        });

        // Confirm / Add to Map button
        confirmMarkersBtn.setOnClickListener(v -> {
            List<DetectionListAdapter.DetectionItem> selectedItems = detectionListAdapter.getSelectedItems();
            if (selectedItems.isEmpty()) {
                Toast.makeText(MapView.getMapView().getContext(),
                        "No detections selected", Toast.LENGTH_SHORT).show();
                return;
            }

            // Create CoT markers for selected items
            int count = 0;
            for (DetectionListAdapter.DetectionItem item : selectedItems) {
                createCotMarkerForSelectedItem(item);
                count++;
            }

            Toast.makeText(MapView.getMapView().getContext(),
                    count + " markers added to map", Toast.LENGTH_SHORT).show();

            // Clear selection after adding
            detectionListAdapter.clearSelection();
            updateDetectionListTitle();
        });

        // Item click listener
        detectionListView.setOnItemClickListener((parent, view, position, id) -> {
            detectionListAdapter.toggleSelection(position);
            updateDetectionListTitle();
        });

        // Clear markers button
        Button clearMarkersBtn = templateView.findViewById(R.id.clearMarkersBtn);
        clearMarkersBtn.setOnClickListener(v -> clearAllMarkers());
    }

    /**
     * Toggle the detection list expanded/collapsed state
     */
    private void toggleDetectionListExpanded() {
        detectionListExpanded = !detectionListExpanded;
        if (detectionListView != null) {
            detectionListView.setVisibility(detectionListExpanded ? View.VISIBLE : View.GONE);
        }
        updateDetectionListTitle();
    }

    /**
     * Update the detection list title with count info and expand/collapse indicator
     */
    private void updateDetectionListTitle() {
        if (detectionListTitle != null && detectionListAdapter != null) {
            int total = detectionListAdapter.getCount();
            int selected = detectionListAdapter.getSelectedCount();
            String arrow = detectionListExpanded ? "▲" : "▼";
            detectionListTitle.setText(String.format("%s Detections (%d) - %d sel", arrow, total, selected));
        }
    }

    private final TextureView.SurfaceTextureListener surfaceTextureListener = new TextureView.SurfaceTextureListener() {
        @Override
        public void onSurfaceTextureAvailable(@NonNull SurfaceTexture surface, int width, int height) {
            Log.d(TAG, "Surface available: " + width + "x" + height);
            if (isDetecting.get() && cameraDevice == null && backgroundHandler != null) {
                openCamera();
            }
        }

        @Override
        public void onSurfaceTextureSizeChanged(@NonNull SurfaceTexture surface, int width, int height) {}

        @Override
        public boolean onSurfaceTextureDestroyed(@NonNull SurfaceTexture surface) {
            return true;
        }

        @Override
        public void onSurfaceTextureUpdated(@NonNull SurfaceTexture surface) {
            if (isDetecting.get() && !isProcessing.get()) {
                long now = System.currentTimeMillis();
                if (now - lastDetectionTime >= DETECTION_INTERVAL_MS) {
                    lastDetectionTime = now;
                    processFrame();
                }
            }
        }
    };

    private void startLiveDetection() {
        if (ActivityCompat.checkSelfPermission(pluginContext, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(MapView.getMapView().getContext(), "Camera permission required", Toast.LENGTH_SHORT).show();
            Activity activity = (Activity) getMapView().getContext();
            ActivityCompat.requestPermissions(activity, new String[]{Manifest.permission.CAMERA}, 100);
            return;
        }

        boolean modelReady = (currentModel == ModelType.VISDRONE && pytorchModule != null) ||
                            (currentModel == ModelType.YOLOV8 && ortSession != null);
        if (!modelReady) {
            resultTextView.setText("Model not loaded yet...");
            return;
        }

        imageView.setVisibility(View.GONE);
        cameraPreview.setVisibility(View.VISIBLE);
        boundingBoxOverlay.setVisibility(View.VISIBLE);

        isProcessing.set(false);
        lastDetectionTime = 0;
        frameCount = 0;
        fpsStartTime = System.currentTimeMillis();

        startBackgroundThread();

        if (cameraPreview.isAvailable()) {
            openCamera();
        }

        isDetecting.set(true);
        overlayText.setVisibility(View.VISIBLE);
        overlayText.setText("Starting...");
        resultTextView.setText("Live detection active: " + currentModel);
    }

    private void stopLiveDetection() {
        isDetecting.set(false);
        isProcessing.set(false);
        closeCamera();
        stopBackgroundThread();

        if (overlayText != null) overlayText.setVisibility(View.GONE);
        if (boundingBoxOverlay != null) boundingBoxOverlay.clearDetections();
        if (resultTextView != null) resultTextView.setText("Stopped. Tap START to resume.");
    }

    private void startBackgroundThread() {
        backgroundThread = new HandlerThread("CameraBackground");
        backgroundThread.start();
        backgroundHandler = new Handler(backgroundThread.getLooper());
    }

    private void stopBackgroundThread() {
        if (backgroundThread != null) {
            backgroundThread.quitSafely();
            try {
                backgroundThread.join();
            } catch (InterruptedException e) {
                Log.e(TAG, "Error stopping thread", e);
            }
            backgroundThread = null;
            backgroundHandler = null;
        }
    }

    @SuppressLint("MissingPermission")
    private void openCamera() {
        CameraManager manager = (CameraManager) pluginContext.getSystemService(Context.CAMERA_SERVICE);
        try {
            String cameraId = manager.getCameraIdList()[0];
            CameraCharacteristics chars = manager.getCameraCharacteristics(cameraId);
            StreamConfigurationMap map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);

            Integer sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION);
            Log.d(TAG, "Sensor orientation: " + sensorOrientation);

            if (map != null) {
                Size[] sizes = map.getOutputSizes(SurfaceTexture.class);
                previewSize = chooseOptimalSize(sizes, 1280, 720);
                Log.d(TAG, "Preview size: " + previewSize);

                configureTransform(cameraPreview.getWidth(), cameraPreview.getHeight(),
                        sensorOrientation != null ? sensorOrientation : 90);
            }

            manager.openCamera(cameraId, cameraStateCallback, backgroundHandler);
        } catch (CameraAccessException e) {
            Log.e(TAG, "Cannot open camera", e);
        }
    }

    private void configureTransform(int viewWidth, int viewHeight, int sensorOrientation) {
        if (previewSize == null || cameraPreview == null) return;

        Matrix matrix = new Matrix();
        RectF viewRect = new RectF(0, 0, viewWidth, viewHeight);
        RectF bufferRect = new RectF(0, 0, previewSize.getHeight(), previewSize.getWidth());
        float centerX = viewRect.centerX();
        float centerY = viewRect.centerY();

        bufferRect.offset(centerX - bufferRect.centerX(), centerY - bufferRect.centerY());
        matrix.setRectToRect(viewRect, bufferRect, Matrix.ScaleToFit.FILL);

        float scale = Math.max(
                (float) viewHeight / previewSize.getHeight(),
                (float) viewWidth / previewSize.getWidth());
        matrix.postScale(scale, scale, centerX, centerY);
        matrix.postRotate(270, centerX, centerY);

        cameraPreview.setTransform(matrix);

        // Bounding box uses full view
        if (boundingBoxOverlay != null) {
            boundingBoxOverlay.setTransformParams(0, 0, viewWidth, viewHeight);
        }

        Log.d(TAG, "Transform FILL: rotation=270, scale=" + scale + ", view=" + viewWidth + "x" + viewHeight);
    }

    private Size chooseOptimalSize(Size[] sizes, int targetW, int targetH) {
        Size best = sizes[0];
        int bestDiff = Integer.MAX_VALUE;
        for (Size s : sizes) {
            int diff = Math.abs(s.getWidth() - targetW) + Math.abs(s.getHeight() - targetH);
            if (diff < bestDiff) {
                bestDiff = diff;
                best = s;
            }
        }
        Log.d(TAG, "Selected camera size: " + best.getWidth() + "x" + best.getHeight());
        return best;
    }

    private final CameraDevice.StateCallback cameraStateCallback = new CameraDevice.StateCallback() {
        @Override
        public void onOpened(@NonNull CameraDevice camera) {
            cameraDevice = camera;
            createPreviewSession();
        }

        @Override
        public void onDisconnected(@NonNull CameraDevice camera) {
            camera.close();
            cameraDevice = null;
        }

        @Override
        public void onError(@NonNull CameraDevice camera, int error) {
            camera.close();
            cameraDevice = null;
        }
    };

    private void createPreviewSession() {
        try {
            SurfaceTexture texture = cameraPreview.getSurfaceTexture();
            if (texture == null) return;

            texture.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            Surface surface = new Surface(texture);

            previewRequestBuilder = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            previewRequestBuilder.addTarget(surface);

            cameraDevice.createCaptureSession(Arrays.asList(surface),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(@NonNull CameraCaptureSession session) {
                            if (cameraDevice == null) return;
                            captureSession = session;
                            try {
                                previewRequestBuilder.set(CaptureRequest.CONTROL_AF_MODE,
                                        CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                                captureSession.setRepeatingRequest(previewRequestBuilder.build(), null, backgroundHandler);
                            } catch (CameraAccessException e) {
                                Log.e(TAG, "Preview error", e);
                            }
                        }

                        @Override
                        public void onConfigureFailed(@NonNull CameraCaptureSession session) {}
                    }, backgroundHandler);
        } catch (CameraAccessException e) {
            Log.e(TAG, "Session error", e);
        }
    }

    private void processFrame() {
        boolean modelReady = (currentModel == ModelType.VISDRONE && pytorchModule != null) ||
                            (currentModel == ModelType.YOLOV8 && ortSession != null);
        if (!isDetecting.get() || isProcessing.get() || !modelReady) return;
        isProcessing.set(true);

        try {
            Bitmap frameBitmap = cameraPreview.getBitmap();
            if (frameBitmap == null) {
                isProcessing.set(false);
                return;
            }

            // Rotate bitmap to match display orientation (270 degrees)
            Matrix rotateMatrix = new Matrix();
            rotateMatrix.postRotate(270);
            Bitmap rotatedBitmap = Bitmap.createBitmap(frameBitmap, 0, 0,
                    frameBitmap.getWidth(), frameBitmap.getHeight(), rotateMatrix, true);
            frameBitmap.recycle();

            final Bitmap frame = rotatedBitmap;
            final int frameWidth = frame.getWidth();
            final int frameHeight = frame.getHeight();
            backgroundHandler.post(() -> {
                try {
                    List<BoundingBoxOverlay.Detection> detections;
                    if (currentModel == ModelType.VISDRONE) {
                        detections = runVisDroneDetection(frame, frameWidth, frameHeight);
                    } else {
                        detections = runYoloV8Detection(frame, frameWidth, frameHeight);
                    }

                    frameCount++;
                    long elapsed = System.currentTimeMillis() - fpsStartTime;
                    float fps = frameCount * 1000f / elapsed;

                    // Run depth estimation for CoT markers (if enabled and MiDaS loaded)
                    if (enableCotMarkers && midasLoaded && !detections.isEmpty()) {
                        // Create a copy for depth estimation (frame will be recycled)
                        Bitmap frameCopy = frame.copy(frame.getConfig(), false);
                        currentDepthMap = runDepthEstimation(frameCopy);
                        frameCopy.recycle();
                    }

                    // Create CoT markers for detected objects (if enabled)
                    final List<BoundingBoxOverlay.Detection> finalDetections = detections;

                    MapView.getMapView().post(() -> {
                        boundingBoxOverlay.setDetections(finalDetections);
                        overlayText.setText(String.format("%s | FPS: %.1f | Objects: %d | Azimuth: %.0f°",
                                currentModel, fps, finalDetections.size(), currentAzimuth));

                        // Create CoT markers on map
                        createCotMarkersForDetections(finalDetections);
                    });
                } catch (Exception e) {
                    Log.e(TAG, "Detection error", e);
                } finally {
                    frame.recycle();
                    isProcessing.set(false);
                }
            });

        } catch (Exception e) {
            Log.e(TAG, "Frame error", e);
            isProcessing.set(false);
        }
    }

    // Letterbox result holder
    private static class LetterboxResult {
        Bitmap bitmap;
        float scale;
        int padX, padY;
    }

    private LetterboxResult letterbox(Bitmap src, int targetSize) {
        LetterboxResult result = new LetterboxResult();
        int srcW = src.getWidth();
        int srcH = src.getHeight();

        // Calculate scale to fit within targetSize while maintaining aspect ratio
        float scale = Math.min((float) targetSize / srcW, (float) targetSize / srcH);
        int newW = Math.round(srcW * scale);
        int newH = Math.round(srcH * scale);

        // Calculate padding
        int padX = (targetSize - newW) / 2;
        int padY = (targetSize - newH) / 2;

        // Create letterboxed bitmap with gray background
        Bitmap letterboxed = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(letterboxed);
        canvas.drawColor(Color.rgb(114, 114, 114)); // Gray padding

        // Scale and draw source image centered
        Bitmap scaled = Bitmap.createScaledBitmap(src, newW, newH, true);
        canvas.drawBitmap(scaled, padX, padY, null);
        scaled.recycle();

        result.bitmap = letterboxed;
        result.scale = scale;
        result.padX = padX;
        result.padY = padY;
        return result;
    }

    private List<BoundingBoxOverlay.Detection> runVisDroneDetection(Bitmap bitmap, int origWidth, int origHeight) {
        List<BoundingBoxOverlay.Detection> results = new ArrayList<>();

        // Use letterbox to maintain aspect ratio
        LetterboxResult lb = letterbox(bitmap, currentInputSize);
        Bitmap resized = lb.bitmap;

        float[] inputData = new float[3 * currentInputSize * currentInputSize];
        int[] pixels = new int[currentInputSize * currentInputSize];
        resized.getPixels(pixels, 0, currentInputSize, 0, 0, currentInputSize, currentInputSize);

        for (int i = 0; i < pixels.length; i++) {
            int pixel = pixels[i];
            inputData[i] = ((pixel >> 16) & 0xFF) / 255.0f;
            inputData[currentInputSize * currentInputSize + i] = ((pixel >> 8) & 0xFF) / 255.0f;
            inputData[2 * currentInputSize * currentInputSize + i] = (pixel & 0xFF) / 255.0f;
        }

        Tensor inputTensor = Tensor.fromBlob(inputData, new long[]{1, 3, currentInputSize, currentInputSize});
        IValue output = pytorchModule.forward(IValue.from(inputTensor));

        // Handle both Tensor and Tuple outputs
        Tensor outputTensor;
        if (output.isTuple()) {
            // YOLOv5/VisDrone returns (detections, ...) tuple
            IValue[] tuple = output.toTuple();
            outputTensor = tuple[0].toTensor();
        } else {
            outputTensor = output.toTensor();
        }
        float[] outputData = outputTensor.getDataAsFloatArray();

        int numDetections = 25200;
        int numClasses = visdroneLabels.length;

        List<float[]> boxes = new ArrayList<>();

        for (int i = 0; i < numDetections; i++) {
            int offset = i * (5 + numClasses);

            float confidence = outputData[offset + 4];
            if (confidence < confidenceThreshold) continue;

            int bestClass = 0;
            float bestScore = 0;
            for (int c = 0; c < numClasses; c++) {
                float score = outputData[offset + 5 + c];
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }

            float finalScore = confidence * bestScore;
            if (finalScore < confidenceThreshold) continue;

            float cx = outputData[offset];
            float cy = outputData[offset + 1];
            float w = outputData[offset + 2];
            float h = outputData[offset + 3];

            // Convert from letterboxed coordinates back to original image coordinates
            float x1_lb = cx - w / 2;
            float y1_lb = cy - h / 2;
            float x2_lb = cx + w / 2;
            float y2_lb = cy + h / 2;

            // Remove padding and scale back to original
            float x1 = (x1_lb - lb.padX) / lb.scale / origWidth;
            float y1 = (y1_lb - lb.padY) / lb.scale / origHeight;
            float x2 = (x2_lb - lb.padX) / lb.scale / origWidth;
            float y2 = (y2_lb - lb.padY) / lb.scale / origHeight;

            // Clamp to [0, 1]
            x1 = Math.max(0, Math.min(1, x1));
            y1 = Math.max(0, Math.min(1, y1));
            x2 = Math.max(0, Math.min(1, x2));
            y2 = Math.max(0, Math.min(1, y2));

            boxes.add(new float[]{x1, y1, x2, y2, finalScore, bestClass});
        }

        results = applyNMS(boxes, visdroneLabels);
        resized.recycle();
        return results;
    }

    private List<BoundingBoxOverlay.Detection> runYoloV8Detection(Bitmap bitmap, int origWidth, int origHeight) {
        List<BoundingBoxOverlay.Detection> results = new ArrayList<>();

        try {
            // Use letterbox to maintain aspect ratio
            LetterboxResult lb = letterbox(bitmap, currentInputSize);
            Bitmap resized = lb.bitmap;

            // Prepare input tensor [1, 3, 640, 640]
            float[] inputData = new float[3 * currentInputSize * currentInputSize];
            int[] pixels = new int[currentInputSize * currentInputSize];
            resized.getPixels(pixels, 0, currentInputSize, 0, 0, currentInputSize, currentInputSize);

            for (int i = 0; i < pixels.length; i++) {
                int pixel = pixels[i];
                inputData[i] = ((pixel >> 16) & 0xFF) / 255.0f;
                inputData[currentInputSize * currentInputSize + i] = ((pixel >> 8) & 0xFF) / 255.0f;
                inputData[2 * currentInputSize * currentInputSize + i] = (pixel & 0xFF) / 255.0f;
            }

            long[] shape = {1, 3, currentInputSize, currentInputSize};
            OnnxTensor inputTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(inputData), shape);

            // Run inference
            OrtSession.Result output = ortSession.run(Collections.singletonMap("images", inputTensor));

            // YOLOv8 output shape: [1, 84, 8400] - transposed compared to YOLOv5
            // 84 = 4 (xywh) + 80 (class scores)
            float[][][] outputData = (float[][][]) output.get(0).getValue();

            int numDetections = 8400;
            int numClasses = 80;

            List<float[]> boxes = new ArrayList<>();

            for (int i = 0; i < numDetections; i++) {
                float cx = outputData[0][0][i];
                float cy = outputData[0][1][i];
                float w = outputData[0][2][i];
                float h = outputData[0][3][i];

                int bestClass = 0;
                float bestScore = 0;
                for (int c = 0; c < numClasses; c++) {
                    float score = outputData[0][4 + c][i];
                    if (score > bestScore) {
                        bestScore = score;
                        bestClass = c;
                    }
                }

                if (bestScore < confidenceThreshold) continue;

                // Convert from letterboxed coordinates back to original image coordinates
                float x1_lb = cx - w / 2;
                float y1_lb = cy - h / 2;
                float x2_lb = cx + w / 2;
                float y2_lb = cy + h / 2;

                // Remove padding and scale back to original
                float x1 = (x1_lb - lb.padX) / lb.scale / origWidth;
                float y1 = (y1_lb - lb.padY) / lb.scale / origHeight;
                float x2 = (x2_lb - lb.padX) / lb.scale / origWidth;
                float y2 = (y2_lb - lb.padY) / lb.scale / origHeight;

                // Clamp to [0, 1]
                x1 = Math.max(0, Math.min(1, x1));
                y1 = Math.max(0, Math.min(1, y1));
                x2 = Math.max(0, Math.min(1, x2));
                y2 = Math.max(0, Math.min(1, y2));

                boxes.add(new float[]{x1, y1, x2, y2, bestScore, bestClass});
            }

            results = applyNMS(boxes, cocoLabels);

            inputTensor.close();
            output.close();
            resized.recycle();

        } catch (Exception e) {
            Log.e(TAG, "YOLOv8 detection error", e);
        }

        return results;
    }

    private List<BoundingBoxOverlay.Detection> applyNMS(List<float[]> boxes, String[] labels) {
        List<BoundingBoxOverlay.Detection> results = new ArrayList<>();

        boxes.sort((a, b) -> Float.compare(b[4], a[4]));
        boolean[] suppressed = new boolean[boxes.size()];

        for (int i = 0; i < boxes.size() && results.size() < 20; i++) {
            if (suppressed[i]) continue;

            float[] box = boxes.get(i);
            int classId = (int) box[5];
            String label = classId < labels.length ? labels[classId] : "unknown";

            results.add(new BoundingBoxOverlay.Detection(
                    box[0], box[1], box[2], box[3],
                    label, box[4], classId
            ));

            for (int j = i + 1; j < boxes.size(); j++) {
                if (!suppressed[j] && iou(box, boxes.get(j)) > IOU_THRESHOLD) {
                    suppressed[j] = true;
                }
            }
        }

        return results;
    }

    private float iou(float[] a, float[] b) {
        float x1 = Math.max(a[0], b[0]);
        float y1 = Math.max(a[1], b[1]);
        float x2 = Math.min(a[2], b[2]);
        float y2 = Math.min(a[3], b[3]);

        float intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        float areaA = (a[2] - a[0]) * (a[3] - a[1]);
        float areaB = (b[2] - b[0]) * (b[3] - b[1]);

        return intersection / (areaA + areaB - intersection + 1e-6f);
    }

    // ==================== MiDaS Depth Estimation ====================

    /**
     * Run MiDaS depth estimation on a bitmap
     * Returns a depth map as float array (normalized 0-1)
     */
    private float[] runDepthEstimation(Bitmap bitmap) {
        if (!midasLoaded || midasSession == null) {
            Log.w(TAG, "MiDaS not loaded, using fallback distance estimation");
            return null;
        }

        try {
            // Resize to MiDaS input size (256x256)
            Bitmap resized = Bitmap.createScaledBitmap(bitmap, MIDAS_INPUT_SIZE, MIDAS_INPUT_SIZE, true);

            // Prepare input tensor [1, 3, 256, 256] - normalized to [0, 1]
            float[] inputData = new float[3 * MIDAS_INPUT_SIZE * MIDAS_INPUT_SIZE];
            int[] pixels = new int[MIDAS_INPUT_SIZE * MIDAS_INPUT_SIZE];
            resized.getPixels(pixels, 0, MIDAS_INPUT_SIZE, 0, 0, MIDAS_INPUT_SIZE, MIDAS_INPUT_SIZE);

            for (int i = 0; i < pixels.length; i++) {
                int pixel = pixels[i];
                // MiDaS expects input in [0, 1] range
                inputData[i] = ((pixel >> 16) & 0xFF) / 255.0f;
                inputData[MIDAS_INPUT_SIZE * MIDAS_INPUT_SIZE + i] = ((pixel >> 8) & 0xFF) / 255.0f;
                inputData[2 * MIDAS_INPUT_SIZE * MIDAS_INPUT_SIZE + i] = (pixel & 0xFF) / 255.0f;
            }

            long[] shape = {1, 3, MIDAS_INPUT_SIZE, MIDAS_INPUT_SIZE};
            OnnxTensor inputTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(inputData), shape);

            // Run inference
            OrtSession.Result output = midasSession.run(Collections.singletonMap("input_image", inputTensor));

            // Get depth map output [1, 256, 256]
            float[][] depthOutput = (float[][]) output.get(0).getValue();

            // Flatten and normalize depth map
            float[] depthMap = new float[MIDAS_INPUT_SIZE * MIDAS_INPUT_SIZE];
            float minDepth = Float.MAX_VALUE;
            float maxDepth = Float.MIN_VALUE;

            // First pass: find min/max
            for (int y = 0; y < MIDAS_INPUT_SIZE; y++) {
                for (int x = 0; x < MIDAS_INPUT_SIZE; x++) {
                    float d = depthOutput[y][x];
                    minDepth = Math.min(minDepth, d);
                    maxDepth = Math.max(maxDepth, d);
                }
            }

            // Second pass: normalize to [0, 1]
            float range = maxDepth - minDepth;
            if (range > 0) {
                for (int y = 0; y < MIDAS_INPUT_SIZE; y++) {
                    for (int x = 0; x < MIDAS_INPUT_SIZE; x++) {
                        depthMap[y * MIDAS_INPUT_SIZE + x] = (depthOutput[y][x] - minDepth) / range;
                    }
                }
            }

            inputTensor.close();
            output.close();
            resized.recycle();

            Log.d(TAG, "Depth estimation completed");
            return depthMap;

        } catch (Exception e) {
            Log.e(TAG, "Depth estimation failed", e);
            return null;
        }
    }

    /**
     * Get depth value at a specific detection bounding box center
     */
    private float getDepthAtDetection(float[] depthMap, BoundingBoxOverlay.Detection detection) {
        if (depthMap == null) return 0.5f; // Default middle depth

        // Calculate center of detection in normalized coordinates [0, 1]
        float centerX = (detection.x1 + detection.x2) / 2;
        float centerY = (detection.y1 + detection.y2) / 2;

        // Map to depth map coordinates
        int depthX = (int) (centerX * MIDAS_INPUT_SIZE);
        int depthY = (int) (centerY * MIDAS_INPUT_SIZE);

        // Clamp to valid range
        depthX = Math.max(0, Math.min(MIDAS_INPUT_SIZE - 1, depthX));
        depthY = Math.max(0, Math.min(MIDAS_INPUT_SIZE - 1, depthY));

        return depthMap[depthY * MIDAS_INPUT_SIZE + depthX];
    }

    /**
     * Estimate real-world distance using depth map and object size heuristics
     *
     * @param depthValue Normalized depth value from MiDaS (0=far, 1=close)
     * @param detection The detection with bounding box
     * @return Estimated distance in meters
     */
    private float estimateDistance(float depthValue, BoundingBoxOverlay.Detection detection) {
        // MiDaS gives relative depth (inverse depth), higher value = closer
        // We need to convert to actual distance

        // Method 1: Use known object sizes for calibration
        float objectSize = getKnownObjectSize(detection.label);
        float boxHeight = detection.y2 - detection.y1;
        float boxWidth = detection.x2 - detection.x1;

        // Use the larger dimension for distance calculation
        float apparentSize = Math.max(boxHeight, boxWidth);

        if (apparentSize > 0.01f && objectSize > 0) {
            // Distance = (Real Size * Focal Length) / Apparent Size
            // Simplified: use FOV-based calculation
            // tan(FOV/2) = (apparent_size / 2) / distance
            // For full frame: apparent_size = 1.0 when object fills the frame

            float fovRadians = (float) Math.toRadians(CAMERA_HORIZONTAL_FOV / 2);
            float distanceFromSize = objectSize / (2 * apparentSize * (float) Math.tan(fovRadians));

            // Combine with MiDaS depth (inverse relationship)
            // depthValue close to 1 = object is close, close to 0 = object is far
            float depthFactor = 1.0f / (depthValue + 0.1f); // Avoid division by zero

            // Weighted combination: 70% size-based, 30% depth-based
            float estimatedDistance = distanceFromSize * 0.7f + (depthFactor * 10f) * 0.3f;

            // Clamp to reasonable range (2m to 500m)
            return Math.max(2f, Math.min(500f, estimatedDistance));
        }

        // Fallback: pure depth-based estimation (less accurate)
        // Map depth 0-1 to distance 10-200m (inverse relationship)
        float fallbackDistance = 10f + (1f - depthValue) * 190f;
        return Math.max(5f, Math.min(200f, fallbackDistance));
    }

    /**
     * Generate a color based on class ID for visualization
     */
    private int getColorForClass(int classId) {
        // Predefined colors for different classes
        int[] colors = {
            Color.rgb(255, 0, 0),     // Red
            Color.rgb(0, 255, 0),     // Green
            Color.rgb(0, 0, 255),     // Blue
            Color.rgb(255, 255, 0),   // Yellow
            Color.rgb(255, 0, 255),   // Magenta
            Color.rgb(0, 255, 255),   // Cyan
            Color.rgb(255, 128, 0),   // Orange
            Color.rgb(128, 0, 255),   // Purple
            Color.rgb(0, 255, 128),   // Spring Green
            Color.rgb(255, 128, 128), // Light Red
            Color.rgb(128, 255, 128), // Light Green
            Color.rgb(128, 128, 255), // Light Blue
        };
        return colors[classId % colors.length];
    }

    /**
     * Get known real-world size for common objects (in meters)
     */
    private float getKnownObjectSize(String label) {
        switch (label.toLowerCase()) {
            case "person":
            case "pedestrian":
            case "people":
                return PERSON_HEIGHT; // 1.7m

            case "car":
                return CAR_WIDTH; // 1.8m width

            case "van":
                return 2.0f;

            case "truck":
            case "bus":
                return TRUCK_WIDTH; // 2.5m

            case "bicycle":
            case "motorcycle":
            case "motor":
                return 0.6f;

            case "dog":
                return 0.5f;

            case "cat":
                return 0.3f;

            default:
                return 1.0f; // Default 1 meter
        }
    }

    /**
     * Calculate real-world GPS coordinates for a detection
     *
     * @param detection The detection with bounding box
     * @param distance Estimated distance in meters
     * @param deviceLocation Current GPS location of device
     * @return Calculated GPS coordinates of the detected object
     */
    private GeoPoint calculateObjectLocation(BoundingBoxOverlay.Detection detection,
                                              float distance, GeoPoint deviceLocation) {
        // Calculate bearing from device heading + detection position in frame

        // Detection center X position (0=left, 1=right)
        float detectionCenterX = (detection.x1 + detection.x2) / 2;

        // Convert to angle offset from center (-FOV/2 to +FOV/2)
        // 0.5 = center, 0 = left edge, 1 = right edge
        float angleOffset = (detectionCenterX - 0.5f) * CAMERA_HORIZONTAL_FOV;

        // Total bearing = device heading (compass) + angle offset
        float bearing = currentAzimuth + angleOffset;

        // Normalize bearing to 0-360
        while (bearing < 0) bearing += 360;
        while (bearing >= 360) bearing -= 360;

        // Calculate new position using bearing and distance
        // Using spherical Earth approximation
        double lat1 = Math.toRadians(deviceLocation.getLatitude());
        double lon1 = Math.toRadians(deviceLocation.getLongitude());
        double bearingRad = Math.toRadians(bearing);

        // Earth's radius in meters
        double R = 6371000;

        // Calculate new latitude
        double lat2 = Math.asin(Math.sin(lat1) * Math.cos(distance / R) +
                Math.cos(lat1) * Math.sin(distance / R) * Math.cos(bearingRad));

        // Calculate new longitude
        double lon2 = lon1 + Math.atan2(
                Math.sin(bearingRad) * Math.sin(distance / R) * Math.cos(lat1),
                Math.cos(distance / R) - Math.sin(lat1) * Math.sin(lat2));

        return new GeoPoint(Math.toDegrees(lat2), Math.toDegrees(lon2), deviceLocation.getAltitude());
    }

    // ==================== CoT Marker Integration ====================

    // Store current frame for depth estimation
    private Bitmap currentFrameBitmap = null;
    private float[] currentDepthMap = null;

    /**
     * Set current frame for depth estimation (called before creating markers)
     */
    public void setCurrentFrameForDepth(Bitmap frame) {
        this.currentFrameBitmap = frame;
        // Run depth estimation in background
        if (midasLoaded && frame != null) {
            currentDepthMap = runDepthEstimation(frame);
        }
    }

    /**
     * Populate detection list with detected objects (instead of directly creating markers)
     * User can then select which detections to add to the map
     */
    private void createCotMarkersForDetections(List<BoundingBoxOverlay.Detection> detections) {
        if (!enableCotMarkers || detections.isEmpty()) return;

        // Get device's self marker location (more accurate than map center)
        GeoPoint deviceLocation = getDeviceLocation();
        if (deviceLocation == null) {
            // Fallback to map center
            deviceLocation = getMapView().getPoint().get();
        }
        if (deviceLocation == null) return;

        // Update last known location
        lastKnownLocation = deviceLocation;

        // Build detection items with geolocation info
        List<DetectionListAdapter.DetectionItem> items = new ArrayList<>();
        for (BoundingBoxOverlay.Detection detection : detections) {
            if (detection.confidence > 0.3f) { // Lower threshold for list display
                // Get depth and calculate distance
                float depthValue = getDepthAtDetection(currentDepthMap, detection);
                float distance = estimateDistance(depthValue, detection);

                // Calculate bearing for this detection
                float detectionCenterX = (detection.x1 + detection.x2) / 2;
                float angleOffset = (detectionCenterX - 0.5f) * CAMERA_HORIZONTAL_FOV;
                float bearing = currentAzimuth + angleOffset;
                while (bearing < 0) bearing += 360;
                while (bearing >= 360) bearing -= 360;

                // Calculate estimated location
                GeoPoint estimatedLocation = calculateObjectLocation(detection, distance, deviceLocation);

                // Generate color based on classId
                int color = getColorForClass(detection.classId);

                // Create detection item
                DetectionListAdapter.DetectionItem item = new DetectionListAdapter.DetectionItem(
                        detection, distance, bearing, depthValue, estimatedLocation, color
                );
                items.add(item);
            }
        }

        // Update list on UI thread - add to existing list (persist detections)
        final List<DetectionListAdapter.DetectionItem> finalItems = items;
        MapView.getMapView().post(() -> {
            if (detectionListAdapter != null) {
                detectionListAdapter.addDetections(finalItems);
                updateDetectionListTitle();
            }
        });
    }

    /**
     * Get device's current GPS location from ATAK's self marker
     */
    private GeoPoint getDeviceLocation() {
        try {
            // Try to get self marker's location
            Marker selfMarker = getMapView().getSelfMarker();
            if (selfMarker != null) {
                return selfMarker.getPoint();
            }
        } catch (Exception e) {
            Log.w(TAG, "Could not get self marker location", e);
        }
        return null;
    }

    /**
     * Create a CoT marker for a user-selected detection item
     * Called when user clicks "ADD TO MAP" button
     */
    private void createCotMarkerForSelectedItem(DetectionListAdapter.DetectionItem item) {
        try {
            // Generate unique UID for this detection
            String uid = "ml-" + item.detection.label.replace(" ", "-") + "-" + System.currentTimeMillis();

            // Format timestamp for display
            java.text.SimpleDateFormat sdf = new java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.getDefault());
            String timeStr = sdf.format(new java.util.Date());

            // Create CoT event
            CotEvent cotEvent = new CotEvent();
            cotEvent.setUID(uid);
            cotEvent.setType(getCotTypeForLabel(item.detection.label));
            cotEvent.setHow("m-g"); // machine-generated

            // Set time
            CoordinatedTime now = new CoordinatedTime();
            CoordinatedTime stale = new CoordinatedTime(now.getMilliseconds() + 30 * 60 * 1000); // Valid for 30 minutes
            cotEvent.setTime(now);
            cotEvent.setStart(now);
            cotEvent.setStale(stale);

            // Set point with circular error (CE) based on confidence
            float circularError = item.distance * 0.1f; // 10% of distance as error estimate
            CotPoint point = new CotPoint(
                    item.estimatedLocation.getLatitude(),
                    item.estimatedLocation.getLongitude(),
                    item.estimatedLocation.getAltitude(),
                    circularError, // CE90
                    CotPoint.UNKNOWN // LE90
            );
            cotEvent.setPoint(point);

            // Add detection details with timestamp
            CotDetail detail = new CotDetail("detail");
            CotDetail remarks = new CotDetail("remarks");
            remarks.setInnerText(String.format("[%s] ML Detection: %s (%.0f%%) - %.0fm away, bearing %.0f°",
                    timeStr, item.detection.label, item.detection.confidence * 100, item.distance, item.bearing));
            detail.addChild(remarks);

            // Add contact info for the marker name with timestamp
            CotDetail contact = new CotDetail("contact");
            contact.setAttribute("callsign", String.format("%s %.0fm [%s]",
                    item.detection.label.toUpperCase(), item.distance, timeStr));
            detail.addChild(contact);

            // Add TAK-ML specific details with geolocation info
            CotDetail takml = new CotDetail("takml");
            takml.setAttribute("model", currentModel.toString());
            takml.setAttribute("label", item.detection.label);
            takml.setAttribute("confidence", String.format("%.2f", item.detection.confidence));
            takml.setAttribute("distance", String.format("%.1f", item.distance));
            takml.setAttribute("bearing", String.format("%.1f", item.bearing));
            takml.setAttribute("depth", String.format("%.3f", item.depthValue));
            detail.addChild(takml);

            cotEvent.setDetail(detail);

            // Dispatch the CoT event
            CotMapComponent.getInternalDispatcher().dispatch(cotEvent);

            // Track the marker UID for later deletion
            createdMarkerUids.add(uid);

            Log.d(TAG, String.format("Created CoT marker: %s at %.6f,%.6f (%.0fm, bearing %.0f°) [%s]",
                    item.detection.label, item.estimatedLocation.getLatitude(),
                    item.estimatedLocation.getLongitude(), item.distance, item.bearing, timeStr));

        } catch (Exception e) {
            Log.e(TAG, "Failed to create CoT marker for selected item: " + item.detection.label, e);
        }
    }

    /**
     * Clear all markers created by this plugin
     */
    private void clearAllMarkers() {
        if (createdMarkerUids.isEmpty()) {
            Toast.makeText(MapView.getMapView().getContext(),
                    "No markers to clear", Toast.LENGTH_SHORT).show();
            return;
        }

        MapGroup rootGroup = getMapView().getRootGroup();
        int removedCount = 0;

        for (String uid : createdMarkerUids) {
            try {
                MapItem item = rootGroup.deepFindUID(uid);
                if (item != null) {
                    item.removeFromGroup();
                    removedCount++;
                }
            } catch (Exception e) {
                Log.w(TAG, "Failed to remove marker: " + uid, e);
            }
        }

        createdMarkerUids.clear();
        Toast.makeText(MapView.getMapView().getContext(),
                removedCount + " markers cleared", Toast.LENGTH_SHORT).show();
        Log.d(TAG, "Cleared " + removedCount + " markers");
    }

    /**
     * Create a single CoT marker for a detection using depth estimation
     */
    private void createCotMarkerForDetection(BoundingBoxOverlay.Detection detection,
                                              GeoPoint deviceLocation, float[] depthMap) {
        try {
            // Generate unique UID for this detection
            String uid = "detection-" + detection.label.replace(" ", "-") + "-" + System.currentTimeMillis();

            // Get depth value at detection location
            float depthValue = getDepthAtDetection(depthMap, detection);

            // Estimate distance using depth + object size
            float distance = estimateDistance(depthValue, detection);

            // Calculate real-world coordinates using GPS + compass + distance
            GeoPoint detectionPoint = calculateObjectLocation(detection, distance, deviceLocation);

            // Create CoT event
            CotEvent cotEvent = new CotEvent();
            cotEvent.setUID(uid);
            cotEvent.setType(getCotTypeForLabel(detection.label));
            cotEvent.setHow("m-g"); // machine-generated

            // Set time
            CoordinatedTime now = new CoordinatedTime();
            CoordinatedTime stale = new CoordinatedTime(now.getMilliseconds() + 5 * 60 * 1000); // Valid for 5 minutes
            cotEvent.setTime(now);
            cotEvent.setStart(now);
            cotEvent.setStale(stale);

            // Set point with circular error (CE) based on confidence
            float circularError = distance * 0.1f; // 10% of distance as error estimate
            CotPoint point = new CotPoint(
                    detectionPoint.getLatitude(),
                    detectionPoint.getLongitude(),
                    detectionPoint.getAltitude(),
                    circularError, // CE90
                    CotPoint.UNKNOWN // LE90
            );
            cotEvent.setPoint(point);

            // Add detection details
            CotDetail detail = new CotDetail("detail");
            CotDetail remarks = new CotDetail("remarks");
            remarks.setInnerText(String.format("ML Detection: %s (%.0f%%) - %.0fm away, bearing %.0f°",
                    detection.label, detection.confidence * 100, distance, currentAzimuth));
            detail.addChild(remarks);

            // Add TAK-ML specific details with geolocation info
            CotDetail takml = new CotDetail("takml");
            takml.setAttribute("model", currentModel.toString());
            takml.setAttribute("label", detection.label);
            takml.setAttribute("confidence", String.valueOf(detection.confidence));
            takml.setAttribute("distance", String.format("%.1f", distance));
            takml.setAttribute("bearing", String.format("%.1f", currentAzimuth));
            takml.setAttribute("depth", String.format("%.3f", depthValue));
            detail.addChild(takml);

            cotEvent.setDetail(detail);

            // Dispatch the CoT event
            CotMapComponent.getInternalDispatcher().dispatch(cotEvent);

            Log.d(TAG, String.format("Created CoT marker: %s at %.6f,%.6f (%.0fm, bearing %.0f°)",
                    detection.label, detectionPoint.getLatitude(), detectionPoint.getLongitude(),
                    distance, currentAzimuth));

        } catch (Exception e) {
            Log.e(TAG, "Failed to create CoT marker for detection: " + detection.label, e);
        }
    }

    /**
     * Map detection labels to appropriate CoT types
     */
    private String getCotTypeForLabel(String label) {
        // Map common detection labels to CoT types
        // Reference: MIL-STD-2525 and CoT type specifications
        switch (label.toLowerCase()) {
            case "person":
            case "pedestrian":
            case "people":
                return "a-h-G"; // Hostile Ground (generic person)

            case "car":
            case "van":
            case "truck":
            case "bus":
                return "a-f-G-E-V"; // Friendly Ground Equipment Vehicle

            case "bicycle":
            case "motorcycle":
            case "motor":
                return "a-f-G-E-V-C"; // Vehicle - Civilian

            case "airplane":
            case "aircraft":
                return "a-f-A"; // Friendly Air

            case "boat":
            case "ship":
                return "a-f-S"; // Friendly Sea

            case "dog":
            case "cat":
            case "bird":
            case "horse":
                return "a-n-G"; // Neutral Ground (animal)

            default:
                return "a-u-G"; // Unknown Ground
        }
    }

    /**
     * Toggle CoT marker creation
     */
    public void setEnableCotMarkers(boolean enable) {
        this.enableCotMarkers = enable;
        Log.d(TAG, "CoT markers " + (enable ? "enabled" : "disabled"));
    }

    /**
     * Get TAK-ML instance for external access
     */
    public Takml getTakml() {
        return TAKML;
    }

    /**
     * Show TAK-ML configuration UI
     */
    public void showTakmlConfig() {
        if (TAKML != null) {
            Intent intent = new Intent();
            intent.setAction(SHOW_PLUGIN);
            TAKML.showConfigUI(intent);
        }
    }

    // ==================== End CoT Marker Integration ====================

    private void closeCamera() {
        if (captureSession != null) {
            captureSession.close();
            captureSession = null;
        }
        if (cameraDevice != null) {
            cameraDevice.close();
            cameraDevice = null;
        }
    }

    private void loadImageFromStorage() {
        stopLiveDetection();
        File dcimDir = new File(Environment.getExternalStorageDirectory(), "DCIM/Camera");
        if (dcimDir.exists()) {
            File[] files = dcimDir.listFiles((d, n) -> n.toLowerCase().endsWith(".jpg") || n.toLowerCase().endsWith(".png"));
            if (files != null && files.length > 0) {
                File imgFile = files[files.length - 1];
                Bitmap bmp = BitmapFactory.decodeFile(imgFile.getAbsolutePath());
                if (bmp != null) {
                    imageView.setImageBitmap(bmp);
                    imageView.setVisibility(View.VISIBLE);
                    cameraPreview.setVisibility(View.GONE);
                    analyzeImage(bmp, imgFile.getName());
                    return;
                }
            }
        }
        resultTextView.setText("No images found");
    }

    private void analyzeImage(Bitmap bitmap, String fileName) {
        boolean modelReady = (currentModel == ModelType.VISDRONE && pytorchModule != null) ||
                            (currentModel == ModelType.YOLOV8 && ortSession != null);
        if (!modelReady) {
            resultTextView.setText("Model not ready");
            return;
        }

        resultTextView.setText("Analyzing: " + fileName + " with " + currentModel);

        final int bmpWidth = bitmap.getWidth();
        final int bmpHeight = bitmap.getHeight();

        new Thread(() -> {
            List<BoundingBoxOverlay.Detection> detections;
            if (currentModel == ModelType.VISDRONE) {
                detections = runVisDroneDetection(bitmap, bmpWidth, bmpHeight);
            } else {
                detections = runYoloV8Detection(bitmap, bmpWidth, bmpHeight);
            }

            StringBuilder sb = new StringBuilder();
            sb.append("File: ").append(fileName).append("\n");
            sb.append("Model: ").append(currentModel).append("\n");
            sb.append("Found ").append(detections.size()).append(" objects:\n");
            for (BoundingBoxOverlay.Detection d : detections) {
                sb.append(String.format("• %s (%.0f%%)\n", d.label, d.confidence * 100));
            }

            final List<BoundingBoxOverlay.Detection> finalDetections = detections;
            MapView.getMapView().post(() -> {
                boundingBoxOverlay.setDetections(finalDetections);
                boundingBoxOverlay.setVisibility(View.VISIBLE);
                resultTextView.setText(sb.toString());

                // Create CoT markers on map
                createCotMarkersForDetections(finalDetections);
            });
        }).start();
    }

    @Override
    public void disposeImpl() {
        stopLiveDetection();

        // Unregister sensor listeners
        if (sensorManager != null) {
            sensorManager.unregisterListener(this);
        }

        // Close ONNX sessions
        if (ortSession != null) {
            try {
                ortSession.close();
            } catch (Exception e) {
                Log.e(TAG, "Error closing ONNX session", e);
            }
        }
        if (midasSession != null) {
            try {
                midasSession.close();
            } catch (Exception e) {
                Log.e(TAG, "Error closing MiDaS session", e);
            }
        }
        if (ortEnv != null) {
            try {
                ortEnv.close();
            } catch (Exception e) {
                Log.e(TAG, "Error closing ONNX environment", e);
            }
        }
    }

    @Override
    public void onDropDownSelectionRemoved() {}

    @Override
    public void onDropDownVisible(boolean v) {
        if (!v) stopLiveDetection();
    }

    @Override
    public void onDropDownSizeChanged(double w, double h) {}

    @Override
    public void onDropDownClose() {
        stopLiveDetection();
    }
}
