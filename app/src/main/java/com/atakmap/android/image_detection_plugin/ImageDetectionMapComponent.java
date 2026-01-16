package com.atakmap.android.image_detection_plugin;

import android.content.Context;
import android.content.Intent;

import com.atakmap.android.dropdown.DropDownMapComponent;
import com.atakmap.android.ipc.AtakBroadcast.DocumentedIntentFilter;
import com.atakmap.android.maps.MapView;
import com.atakmap.android.image_detection_plugin.plugin.R;
import com.atakmap.coremap.log.Log;

public class ImageDetectionMapComponent extends DropDownMapComponent {

    private static final String TAG = "ImageDetectionMapComponent";
    private Context pluginContext;
    private ImageDetectionDropDownReceiver dropDownReceiver;

    @Override
    public void onCreate(Context context, Intent intent, MapView view) {
        context.setTheme(R.style.ATAKPluginTheme);
        super.onCreate(context, intent, view);
        pluginContext = context;

        dropDownReceiver = new ImageDetectionDropDownReceiver(view, context);

        Log.d(TAG, "Registering image detection plugin filter");
        DocumentedIntentFilter filter = new DocumentedIntentFilter();
        filter.addAction(ImageDetectionDropDownReceiver.SHOW_PLUGIN);
        registerDropDownReceiver(dropDownReceiver, filter);
    }

    @Override
    protected void onDestroyImpl(Context context, MapView view) {
        if (dropDownReceiver != null) {
            dropDownReceiver.disposeImpl();
        }
        super.onDestroyImpl(context, view);
    }
}
