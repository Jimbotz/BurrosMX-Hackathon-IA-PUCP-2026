package com.burrosmx.andesguard;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.net.Uri;
import androidx.activity.result.ActivityResult;
import androidx.core.content.FileProvider;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.ActivityCallback;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.UUID;

@CapacitorPlugin(name = "SarFiles")
public class SarFilesPlugin extends Plugin {
    private static final String REPORT = "informe-sar.json";
    private static final String SECTORS = "sectores-sar.geojson";
    private static final long CACHE_LIFETIME_MS = 24 * 60 * 60 * 1000L;

    private static String mimeType(String name) {
        if (REPORT.equals(name)) return "application/json";
        if (SECTORS.equals(name)) return "application/geo+json";
        if (name == null || !name.matches("recorrido-[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{4}[.](gpx|geojson)")) return null;
        return name.endsWith(".gpx") ? "application/gpx+xml" : "application/geo+json";
    }

    @PluginMethod
    public void exportFile(PluginCall call) {
        String name = call.getString("filename");
        String action = call.getString("action");
        String contents = call.getString("contents");
        String mime = mimeType(name);
        if (mime == null ||
            (!"save".equals(action) && !"share".equals(action)) ||
            contents == null || contents.isEmpty() || contents.length() > 2_000_000) {
            call.reject("Archivo inválido.");
            return;
        }
        File file = null;
        try {
            file = stageFile(name, contents);
            // Capacitor saves call options in Android activity state while the picker is open.
            call.getData().remove("contents");
            call.getData().put("sarCacheId", file.getParentFile().getName());
            if ("save".equals(action)) {
                Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE)
                    .setType(mime)
                    .putExtra(Intent.EXTRA_TITLE, name);
                startActivityForResult(call, intent, "saved");
            } else {
                Uri uri = FileProvider.getUriForFile(getContext(), getContext().getPackageName() + ".fileprovider", file);
                Intent intent = new Intent(Intent.ACTION_SEND)
                    .setType(mime)
                    .putExtra(Intent.EXTRA_STREAM, uri)
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                intent.setClipData(ClipData.newRawUri(name, uri));
                startActivityForResult(call, Intent.createChooser(intent, null), "shareClosed");
            }
        } catch (IOException | RuntimeException error) {
            if (file != null) removeStaged(file);
            call.reject("No se pudo abrir la exportación de Android.", error);
        }
    }

    private File cacheDirectory() {
        return new File(getContext().getCacheDir(), "sar-exports");
    }

    private File stageFile(String name, String contents) throws IOException {
        File cache = cacheDirectory();
        File[] entries = cache.listFiles();
        long cutoff = System.currentTimeMillis() - CACHE_LIFETIME_MS;
        if (entries != null) {
            for (File entry : entries) {
                if (entry.lastModified() >= cutoff) continue;
                File[] files = entry.listFiles();
                if (files != null) {
                    for (File file : files) {
                        if (mimeType(file.getName()) != null) file.delete();
                    }
                }
                entry.delete();
            }
        }
        File folder = new File(cache, UUID.randomUUID().toString());
        if (!folder.mkdirs()) throw new IOException("No se pudo preparar la caché.");
        File file = new File(folder, name);
        try (OutputStream output = new FileOutputStream(file)) {
            output.write(contents.getBytes(StandardCharsets.UTF_8));
        } catch (IOException error) {
            removeStaged(file);
            throw error;
        }
        return file;
    }

    private void removeStaged(File file) {
        file.delete();
        file.getParentFile().delete();
    }

    @ActivityCallback
    private void saved(PluginCall call, ActivityResult result) {
        if (call == null) return;
        String cacheId = call.getString("sarCacheId");
        String name = call.getString("filename");
        if (cacheId == null || !cacheId.matches("[0-9a-f-]{36}") || mimeType(name) == null) {
            call.reject("El archivo temporal no está disponible.");
            return;
        }
        File file = new File(new File(cacheDirectory(), cacheId), name);
        if (result.getResultCode() == Activity.RESULT_CANCELED) {
            removeStaged(file);
            complete(call, "cancelled");
            return;
        }
        Intent data = result.getData();
        Uri uri = data == null ? null : data.getData();
        if (result.getResultCode() != Activity.RESULT_OK || uri == null) {
            removeStaged(file);
            call.reject("Android no devolvió un destino de guardado.");
            return;
        }
        bridge.execute(() -> {
            try (FileInputStream input = new FileInputStream(file);
                 OutputStream output = getContext().getContentResolver().openOutputStream(uri, "wt")) {
                if (output == null) throw new IOException("Destino no disponible.");
                byte[] chunk = new byte[8192];
                int size;
                while ((size = input.read(chunk)) != -1) output.write(chunk, 0, size);
            } catch (IOException | RuntimeException error) {
                call.reject("No se pudo escribir el archivo en el destino elegido.", error);
                return;
            } finally {
                removeStaged(file);
            }
            complete(call, "saved");
        });
    }

    @ActivityCallback
    private void shareClosed(PluginCall call, ActivityResult result) {
        if (call != null) complete(call, "dismissed"); // The chooser cannot confirm delivery.
    }

    private void complete(PluginCall call, String status) {
        JSObject value = new JSObject();
        value.put("status", status);
        call.resolve(value);
    }
}
