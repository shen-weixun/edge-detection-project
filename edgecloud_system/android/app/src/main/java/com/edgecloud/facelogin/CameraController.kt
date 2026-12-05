package com.edgecloud.facelogin

import android.content.Context
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.coroutines.resume

class CameraController {
    private var imageCapture: ImageCapture? = null
    private var executor: ExecutorService? = null

    fun bind(
        context: Context,
        lifecycleOwner: LifecycleOwner,
        previewView: PreviewView,
        onQuality: (FaceQuality) -> Unit,
    ) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val capture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            val analysis = ImageAnalysis.Builder()
                // The preview remains camera-native; only the analysis stream is reduced.
                .setTargetResolution(Size(320, 320))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            val worker = Executors.newSingleThreadExecutor()
            executor = worker
            analysis.setAnalyzer(worker, FaceQualityAnalyzer(onQuality))
            provider.unbindAll()
            provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_FRONT_CAMERA,
                preview,
                capture,
                analysis,
            )
            imageCapture = capture
        }, ContextCompat.getMainExecutor(context))
    }

    suspend fun captureJpeg(context: Context): ByteArray? = suspendCancellableCoroutine { continuation ->
        val capture = imageCapture
        if (capture == null) {
            continuation.resume(null)
            return@suspendCancellableCoroutine
        }
        val file = File.createTempFile("face_capture_", ".jpg", context.cacheDir)
        val options = ImageCapture.OutputFileOptions.Builder(file).build()
        capture.takePicture(
            options,
            ContextCompat.getMainExecutor(context),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    val value = file.takeIf { it.exists() }?.readBytes()
                    file.delete()
                    continuation.resume(value)
                }

                override fun onError(exception: ImageCaptureException) {
                    file.delete()
                    continuation.resume(null)
                }
            },
        )
    }

    fun close() {
        executor?.shutdownNow()
        executor = null
    }
}
