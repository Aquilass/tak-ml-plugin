package com.atakmap.android.image_detection_plugin.plugin;

import android.content.Context;

import com.atak.plugins.impl.AbstractPluginTool;
import com.atakmap.android.image_detection_plugin.ImageDetectionDropDownReceiver;

import gov.tak.api.util.Disposable;

public class ImageDetectionPluginTool extends AbstractPluginTool implements Disposable {

    public ImageDetectionPluginTool(Context context) {
        super(context,
                context.getString(R.string.app_name),
                context.getString(R.string.app_name),
                context.getResources().getDrawable(R.drawable.ic_launcher),
                ImageDetectionDropDownReceiver.SHOW_PLUGIN);
    }

    @Override
    public void dispose() {
    }
}
