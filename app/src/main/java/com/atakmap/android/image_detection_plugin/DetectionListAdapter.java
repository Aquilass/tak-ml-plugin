package com.atakmap.android.image_detection_plugin;

import android.content.Context;
import android.graphics.Color;
import android.view.View;
import android.view.ViewGroup;
import android.widget.BaseAdapter;
import android.widget.CheckBox;
import android.widget.TextView;

import com.atak.plugins.impl.PluginLayoutInflater;
import com.atakmap.android.image_detection_plugin.plugin.R;
import com.atakmap.coremap.maps.coords.GeoPoint;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Adapter for displaying detection results in a selectable list
 */
public class DetectionListAdapter extends BaseAdapter {

    /**
     * Extended detection info with geolocation data
     */
    public static class DetectionItem {
        public BoundingBoxOverlay.Detection detection;
        public float distance;          // Estimated distance in meters
        public float bearing;           // Bearing from device in degrees
        public float depthValue;        // MiDaS depth value
        public GeoPoint estimatedLocation;  // Calculated GPS coordinates
        public int color;               // Color for visualization
        public long timestamp;          // Time of detection
        public String timeString;       // Formatted time string

        public DetectionItem(BoundingBoxOverlay.Detection detection, float distance,
                           float bearing, float depthValue, GeoPoint location, int color) {
            this.detection = detection;
            this.distance = distance;
            this.bearing = bearing;
            this.depthValue = depthValue;
            this.estimatedLocation = location;
            this.color = color;
            this.timestamp = System.currentTimeMillis();
            // Format time as HH:mm:ss
            java.text.SimpleDateFormat sdf = new java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.getDefault());
            this.timeString = sdf.format(new java.util.Date(this.timestamp));
        }
    }

    private final Context pluginContext;
    private List<DetectionItem> items = new ArrayList<>();
    private Set<Integer> selectedPositions = new HashSet<>();

    public DetectionListAdapter(Context pluginContext) {
        this.pluginContext = pluginContext;
    }

    public void setDetections(List<DetectionItem> detections) {
        this.items = new ArrayList<>(detections);
        this.selectedPositions.clear();
        notifyDataSetChanged();
    }

    /**
     * Add new detections to the existing list (for persistence)
     * Avoids duplicates based on label similarity and proximity
     */
    public void addDetections(List<DetectionItem> newDetections) {
        for (DetectionItem newItem : newDetections) {
            boolean isDuplicate = false;
            // Check if similar detection exists within last 5 seconds
            for (DetectionItem existing : items) {
                if (existing.detection.label.equals(newItem.detection.label) &&
                    Math.abs(existing.bearing - newItem.bearing) < 15 &&  // Within 15 degrees
                    Math.abs(existing.distance - newItem.distance) < existing.distance * 0.3 && // Within 30%
                    (newItem.timestamp - existing.timestamp) < 5000) { // Within 5 seconds
                    isDuplicate = true;
                    break;
                }
            }
            if (!isDuplicate) {
                items.add(0, newItem); // Add to top of list
            }
        }
        // Limit list size to 50 items
        while (items.size() > 50) {
            items.remove(items.size() - 1);
        }
        notifyDataSetChanged();
    }

    public void clearDetections() {
        this.items.clear();
        this.selectedPositions.clear();
        notifyDataSetChanged();
    }

    public void selectAll() {
        selectedPositions.clear();
        for (int i = 0; i < items.size(); i++) {
            selectedPositions.add(i);
        }
        notifyDataSetChanged();
    }

    public void clearSelection() {
        selectedPositions.clear();
        notifyDataSetChanged();
    }

    /**
     * Delete all selected items from the list
     * @return number of items deleted
     */
    public int deleteSelected() {
        if (selectedPositions.isEmpty()) {
            return 0;
        }
        // Sort positions in descending order to remove from end first
        List<Integer> sortedPositions = new ArrayList<>(selectedPositions);
        java.util.Collections.sort(sortedPositions, java.util.Collections.reverseOrder());

        int deletedCount = 0;
        for (int pos : sortedPositions) {
            if (pos < items.size()) {
                items.remove(pos);
                deletedCount++;
            }
        }
        selectedPositions.clear();
        notifyDataSetChanged();
        return deletedCount;
    }

    public void toggleSelection(int position) {
        if (selectedPositions.contains(position)) {
            selectedPositions.remove(position);
        } else {
            selectedPositions.add(position);
        }
        notifyDataSetChanged();
    }

    public List<DetectionItem> getSelectedItems() {
        List<DetectionItem> selected = new ArrayList<>();
        for (int pos : selectedPositions) {
            if (pos < items.size()) {
                selected.add(items.get(pos));
            }
        }
        return selected;
    }

    public int getSelectedCount() {
        return selectedPositions.size();
    }

    @Override
    public int getCount() {
        return items.size();
    }

    @Override
    public DetectionItem getItem(int position) {
        return items.get(position);
    }

    @Override
    public long getItemId(int position) {
        return position;
    }

    @Override
    public View getView(int position, View convertView, ViewGroup parent) {
        ViewHolder holder;

        if (convertView == null) {
            // Use PluginLayoutInflater to inflate plugin resources
            convertView = PluginLayoutInflater.inflate(pluginContext, R.layout.detection_list_item, parent, false);
            holder = new ViewHolder();
            holder.checkbox = convertView.findViewById(R.id.detectionCheckbox);
            holder.colorIndicator = convertView.findViewById(R.id.colorIndicator);
            holder.labelText = convertView.findViewById(R.id.detectionLabel);
            holder.infoText = convertView.findViewById(R.id.detectionInfo);
            holder.distanceText = convertView.findViewById(R.id.detectionDistance);
            convertView.setTag(holder);
        } else {
            holder = (ViewHolder) convertView.getTag();
        }

        DetectionItem item = items.get(position);
        boolean isSelected = selectedPositions.contains(position);

        // Set checkbox state
        holder.checkbox.setChecked(isSelected);
        holder.checkbox.setOnClickListener(v -> toggleSelection(position));

        // Set color indicator
        holder.colorIndicator.setBackgroundColor(item.color);

        // Set label
        holder.labelText.setText(item.detection.label);

        // Set info (time, confidence, distance, bearing)
        String info = String.format("%s | %.0f%% | %.0fm | %.0f°",
                item.timeString, item.detection.confidence * 100, item.distance, item.bearing);
        holder.infoText.setText(info);

        // Set distance prominently
        holder.distanceText.setText(String.format("%.0fm", item.distance));
        holder.distanceText.setTextColor(item.color);

        // Highlight selected items
        if (isSelected) {
            convertView.setBackgroundColor(Color.parseColor("#33FFFFFF"));
        } else {
            convertView.setBackgroundColor(Color.TRANSPARENT);
        }

        // Click on row toggles selection
        convertView.setOnClickListener(v -> toggleSelection(position));

        return convertView;
    }

    private static class ViewHolder {
        CheckBox checkbox;
        View colorIndicator;
        TextView labelText;
        TextView infoText;
        TextView distanceText;
    }
}
