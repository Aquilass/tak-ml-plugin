package com.atakmap.android.image_detection_plugin;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import java.util.ArrayList;
import java.util.List;

public class BoundingBoxOverlay extends View {

    private List<Detection> detections = new ArrayList<>();
    private Paint boxPaint;
    private Paint textPaint;
    private Paint textBackgroundPaint;

    // Transform parameters for aligning with camera preview
    private float offsetX = 0f;
    private float offsetY = 0f;
    private float contentWidth = -1f;  // -1 means use view width
    private float contentHeight = -1f; // -1 means use view height

    // Colors for different classes
    private static final int[] COLORS = {
            Color.rgb(255, 0, 0),     // Red - pedestrian
            Color.rgb(0, 255, 0),     // Green - people
            Color.rgb(0, 0, 255),     // Blue - bicycle
            Color.rgb(255, 255, 0),   // Yellow - car
            Color.rgb(255, 0, 255),   // Magenta - van
            Color.rgb(0, 255, 255),   // Cyan - truck
            Color.rgb(255, 128, 0),   // Orange - tricycle
            Color.rgb(128, 0, 255),   // Purple - awning-tricycle
            Color.rgb(0, 255, 128),   // Spring green - bus
            Color.rgb(255, 128, 128), // Light red - motor
    };

    public static class Detection {
        public float x1, y1, x2, y2; // Normalized coordinates (0-1)
        public String label;
        public float confidence;
        public int classId;

        public Detection(float x1, float y1, float x2, float y2, String label, float confidence, int classId) {
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
            this.label = label;
            this.confidence = confidence;
            this.classId = classId;
        }
    }

    public BoundingBoxOverlay(Context context) {
        super(context);
        init();
    }

    public BoundingBoxOverlay(Context context, AttributeSet attrs) {
        super(context, attrs);
        init();
    }

    public BoundingBoxOverlay(Context context, AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        init();
    }

    private void init() {
        boxPaint = new Paint();
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(4f);
        boxPaint.setAntiAlias(true);

        textPaint = new Paint();
        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(32f);
        textPaint.setAntiAlias(true);

        textBackgroundPaint = new Paint();
        textBackgroundPaint.setStyle(Paint.Style.FILL);
    }

    public void setDetections(List<Detection> detections) {
        this.detections = detections != null ? detections : new ArrayList<>();
        invalidate(); // Redraw
    }

    public void clearDetections() {
        this.detections.clear();
        invalidate();
    }

    /**
     * Set the transform parameters to align bounding boxes with camera preview
     * @param offsetX X offset where the camera content starts
     * @param offsetY Y offset where the camera content starts
     * @param contentWidth Width of the actual camera content
     * @param contentHeight Height of the actual camera content
     */
    public void setTransformParams(float offsetX, float offsetY, float contentWidth, float contentHeight) {
        this.offsetX = offsetX;
        this.offsetY = offsetY;
        this.contentWidth = contentWidth;
        this.contentHeight = contentHeight;
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);

        int viewWidth = getWidth();
        int viewHeight = getHeight();

        // Use content dimensions if set, otherwise use view dimensions
        float drawWidth = contentWidth > 0 ? contentWidth : viewWidth;
        float drawHeight = contentHeight > 0 ? contentHeight : viewHeight;

        for (Detection det : detections) {
            // Convert normalized coordinates to pixel coordinates within content area
            float left = offsetX + det.x1 * drawWidth;
            float top = offsetY + det.y1 * drawHeight;
            float right = offsetX + det.x2 * drawWidth;
            float bottom = offsetY + det.y2 * drawHeight;

            // Get color for this class
            int color = COLORS[det.classId % COLORS.length];
            boxPaint.setColor(color);
            textBackgroundPaint.setColor(color);

            // Draw bounding box
            canvas.drawRect(left, top, right, bottom, boxPaint);

            // Draw label background
            String labelText = String.format("%s %.0f%%", det.label, det.confidence * 100);
            float textWidth = textPaint.measureText(labelText);
            float textHeight = textPaint.getTextSize();

            RectF labelRect = new RectF(left, top - textHeight - 8, left + textWidth + 16, top);
            canvas.drawRect(labelRect, textBackgroundPaint);

            // Draw label text
            canvas.drawText(labelText, left + 8, top - 8, textPaint);
        }
    }
}
