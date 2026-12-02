package com.burrosmx.andesguard;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(SarFilesPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
