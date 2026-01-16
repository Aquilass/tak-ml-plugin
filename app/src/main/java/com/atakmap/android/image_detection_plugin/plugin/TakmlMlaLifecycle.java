package com.atakmap.android.image_detection_plugin.plugin;

import com.atak.plugins.impl.AbstractPlugin;
import com.atak.plugins.impl.PluginContextProvider;
import com.atakmap.android.image_detection_plugin.ImageDetectionMapComponent;

import gov.tak.api.plugin.IServiceController;

public class TakmlMlaLifecycle extends AbstractPlugin {

    public TakmlMlaLifecycle(IServiceController serviceController) {
        super(serviceController, new ImageDetectionPluginTool(serviceController.getService
                (PluginContextProvider.class).getPluginContext()), new ImageDetectionMapComponent());
    }
}
