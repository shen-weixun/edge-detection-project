package com.edgecloud.facelogin

import android.graphics.Rect
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Low-cost live face quality pipeline.
 *
 * Preview remains smooth while this analyzer wakes ML Kit only when needed. It
 * uses a tiny luma signature for motion, keeps the latest face box briefly
 * between detector runs, and computes quality inside the face ROI. Identity
 * embedding is intentionally deferred until LOGIN or REGISTER is pressed.
 */
class FaceQualityAnalyzer(
    private val onResult: (FaceQuality) -> Unit,
) : ImageAnalysis.Analyzer {
    private enum class Mode { IDLE, SEARCHING, TRACKING, STABLE }

    private val detector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setMinFaceSize(.12f)
            .enableTracking()
            .build(),
    )

    private var lastLuma: IntArray? = null
    private var lastAnalysisAt = 0L
    private var lastPublishedAt = 0L
    private var lastFaceAt = 0L
    private var stableSince = 0L
    @Volatile private var detectorInFlight = false
    private var lastQuality = FaceQuality()
    private var lastBox: FaceBox? = null
    private var boxVelocity = FaceBox(0f, 0f, 0f, 0f)
    private var lastBoxAt = 0L
    private var mode = Mode.IDLE
    private var skippedFrames = 0
    private var detectorRuns = 0
    private var detectorRunsWindow = 0
    private var fpsWindowStart = 0L
    private var detectorFps = 0

    override fun analyze(image: ImageProxy) {
        val now = System.currentTimeMillis()
        val motion = motionScore(image)
        val interval = targetIntervalMs(motion, now)

        if (detectorInFlight || now - lastAnalysisAt < interval) {
            skippedFrames++
            publishCached(now, force = false)
            image.close()
            return
        }

        val mediaImage = image.image
        if (mediaImage == null) {
            image.close()
            return
        }
        lastAnalysisAt = now
        detectorInFlight = true
        detectorRuns++
        detectorRunsWindow++
        updateDetectorFps(now)
        mode = if (lastQuality.detected) Mode.TRACKING else Mode.SEARCHING

        val input = InputImage.fromMediaImage(mediaImage, image.imageInfo.rotationDegrees)
        detector.process(input)
            .addOnSuccessListener { faces ->
                val completedAt = System.currentTimeMillis()
                val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                if (face == null) {
                    if (completedAt - lastFaceAt > FACE_STALE_MS) {
                        lastBox = null
                        boxVelocity = FaceBox(0f, 0f, 0f, 0f)
                        lastBoxAt = 0L
                        lastQuality = emptyQuality(Mode.SEARCHING)
                        mode = Mode.SEARCHING
                    }
                } else {
                    val quality = score(face, image)
                    val previousBox = lastBox
                    val box = smooth(previousBox, quality.faceBox)
                    val moved = movement(previousBox, box)
                    if (previousBox != null && box != null) {
                        val elapsed = (completedAt - lastBoxAt).coerceAtLeast(1L).toFloat()
                        val measured = FaceBox(
                            (box.left - previousBox.left) / elapsed,
                            (box.top - previousBox.top) / elapsed,
                            (box.right - previousBox.right) / elapsed,
                            (box.bottom - previousBox.bottom) / elapsed,
                        )
                        boxVelocity = blendVelocity(boxVelocity, measured)
                    }
                    lastBox = box
                    lastBoxAt = completedAt
                    lastFaceAt = completedAt
                    if (moved < STABLE_MOVEMENT && stableSince == 0L) stableSince = completedAt
                    if (moved >= STABLE_MOVEMENT) stableSince = completedAt
                    mode = if (stableSince != 0L && completedAt - stableSince >= STABLE_AFTER_MS) Mode.STABLE else Mode.TRACKING
                    lastQuality = quality.copy(
                        faceBox = box,
                        analysisFps = detectorFps,
                        detectorRuns = detectorRuns,
                        skippedFrames = skippedFrames,
                        detectionMode = mode.name,
                    )
                }
                publishCached(completedAt, force = true)
            }
            .addOnFailureListener {
                mode = Mode.SEARCHING
                publishCached(System.currentTimeMillis(), force = true)
            }
            .addOnCompleteListener {
                detectorInFlight = false
                image.close()
            }
    }

    private fun targetIntervalMs(motion: Int, now: Long): Long {
        if (lastQuality.detected && now - lastFaceAt > FACE_STALE_MS) {
            mode = Mode.SEARCHING
            lastQuality = emptyQuality(Mode.SEARCHING)
        }
        return when {
            motion >= MOTION_HIGH -> 80L        // moving face: up to 12.5 detector runs/sec
            lastQuality.detected && mode == Mode.TRACKING -> 100L // up to 10/sec
            lastQuality.detected && mode == Mode.STABLE -> 180L // about 5.5/sec
            else -> 1_000L                       // idle search: about 1/sec
        }
    }

    private fun emptyQuality(nextMode: Mode) = FaceQuality(
        analysisFps = detectorFps,
        detectorRuns = detectorRuns,
        skippedFrames = skippedFrames,
        detectionMode = nextMode.name,
    )

    private fun publishCached(now: Long, force: Boolean) {
        if (force || now - lastPublishedAt >= UI_PUBLISH_INTERVAL_MS) {
            lastPublishedAt = now
            onResult(lastQuality.copy(
                faceBox = predictBox(now),
                analysisFps = detectorFps,
                detectorRuns = detectorRuns,
                skippedFrames = skippedFrames,
                detectionMode = mode.name,
            ))
        }
    }

    /** Refresh the overlay every camera frame while ML Kit runs less often. */
    private fun predictBox(now: Long): FaceBox? {
        val box = lastBox ?: return null
        if (lastBoxAt == 0L) return box
        val horizon = (now - lastBoxAt).coerceIn(0L, 180L).toFloat()
        val gain = if (mode == Mode.TRACKING) .9f else .55f
        return FaceBox(
            box.left + boxVelocity.left * horizon * gain,
            box.top + boxVelocity.top * horizon * gain,
            box.right + boxVelocity.right * horizon * gain,
            box.bottom + boxVelocity.bottom * horizon * gain,
        )
    }

    private fun blendVelocity(previous: FaceBox, measured: FaceBox): FaceBox {
        val oldWeight = .25f
        val newWeight = 1f - oldWeight
        fun blend(old: Float, next: Float) = old * oldWeight + next * newWeight
        return FaceBox(
            blend(previous.left, measured.left),
            blend(previous.top, measured.top),
            blend(previous.right, measured.right),
            blend(previous.bottom, measured.bottom),
        )
    }

    private fun updateDetectorFps(now: Long) {
        if (fpsWindowStart == 0L) fpsWindowStart = now
        val elapsed = now - fpsWindowStart
        if (elapsed >= 1_000L) {
            detectorFps = ((detectorRunsWindow.toFloat() * 1_000f) / elapsed).toInt()
            detectorRunsWindow = 0
            fpsWindowStart = now
        }
    }

    private fun movement(previous: FaceBox?, current: FaceBox?): Float {
        if (previous == null || current == null) return 1f
        return (abs(previous.left - current.left) + abs(previous.top - current.top) +
            abs(previous.right - current.right) + abs(previous.bottom - current.bottom)) / 4f
    }

    private fun smooth(previous: FaceBox?, current: FaceBox?): FaceBox? {
        if (previous == null || current == null) return current
        val weight = .82f
        fun blend(a: Float, b: Float) = a * (1f - weight) + b * weight
        return FaceBox(
            blend(previous.left, current.left),
            blend(previous.top, current.top),
            blend(previous.right, current.right),
            blend(previous.bottom, current.bottom),
        )
    }

    /** A 16x12 luma signature is far cheaper than waking the face detector. */
    private fun motionScore(image: ImageProxy): Int {
        val plane = image.planes.firstOrNull() ?: return 0
        val buffer = plane.buffer
        val signature = IntArray(MOTION_GRID_W * MOTION_GRID_H)
        var index = 0
        for (row in 0 until MOTION_GRID_H) {
            val y = (row * image.height / MOTION_GRID_H).coerceAtMost(image.height - 1)
            for (column in 0 until MOTION_GRID_W) {
                val x = (column * image.width / MOTION_GRID_W).coerceAtMost(image.width - 1)
                val offset = y * plane.rowStride + x * plane.pixelStride
                signature[index++] = if (offset < buffer.limit()) buffer.get(offset).toInt() and 0xff else 0
            }
        }
        val previous = lastLuma
        lastLuma = signature
        if (previous == null) return 0
        var difference = 0
        for (i in signature.indices) difference += abs(signature[i] - previous[i])
        return difference / signature.size
    }

    private fun score(face: Face, image: ImageProxy): FaceQuality {
        val rect = face.boundingBox
        val brightness = brightness(image, rect)
        val sharpness = sharpness(image, rect)
        val brightnessScore = (100f - abs(brightness - 128f) * .78f).coerceIn(0f, 100f)
        val sharpnessScore = min(100f, sqrt(sharpness.toFloat()) * 4.5f)
        val poseScore = (100f - abs(face.headEulerAngleY) * 2.5f - abs(face.headEulerAngleZ) * 2.5f).coerceIn(0f, 100f)
        val imageArea = (image.width * image.height).coerceAtLeast(1)
        val faceArea = rect.width().toFloat() * rect.height().toFloat() / imageArea
        val sizeScore = when {
            faceArea < .05f -> (faceArea / .05f * 100f).coerceIn(0f, 100f)
            faceArea > .58f -> ((.72f - faceArea) / .14f * 100f).coerceIn(0f, 100f)
            else -> 100f
        }
        val visibilityScore = if (
            face.getLandmark(FaceLandmark.LEFT_EYE) != null &&
            face.getLandmark(FaceLandmark.RIGHT_EYE) != null &&
            face.getLandmark(FaceLandmark.NOSE_BASE) != null
        ) 100f else 50f
        val confidence = (sharpnessScore * .25f + brightnessScore * .20f + poseScore * .25f + sizeScore * .15f + visibilityScore * .15f)
            .toInt()
            .coerceIn(0, 100)
        return FaceQuality(
            detected = true,
            confidence = confidence,
            brightness = brightness.toInt().coerceIn(0, 255),
            sharpness = sharpnessScore.toInt(),
            pose = poseScore.toInt(),
            faceSize = sizeScore.toInt(),
            faceBox = FaceBox(
                left = rect.left.toFloat() / image.width.coerceAtLeast(1),
                top = rect.top.toFloat() / image.height.coerceAtLeast(1),
                right = rect.right.toFloat() / image.width.coerceAtLeast(1),
                bottom = rect.bottom.toFloat() / image.height.coerceAtLeast(1),
            ),
        )
    }

    private fun brightness(image: ImageProxy, rect: Rect): Float {
        val plane = image.planes.firstOrNull() ?: return 0f
        val buffer = plane.buffer
        val left = rect.left.coerceIn(0, image.width - 1)
        val top = rect.top.coerceIn(0, image.height - 1)
        val right = rect.right.coerceIn(left + 1, image.width)
        val bottom = rect.bottom.coerceIn(top + 1, image.height)
        val stepX = ((right - left) / 12).coerceAtLeast(1)
        val stepY = ((bottom - top) / 9).coerceAtLeast(1)
        var total = 0L
        var count = 0
        for (y in top until bottom step stepY) {
            for (x in left until right step stepX) {
                val index = y * plane.rowStride + x * plane.pixelStride
                if (index < buffer.limit()) {
                    total += buffer.get(index).toInt() and 0xff
                    count++
                }
            }
        }
        return if (count == 0) 0f else total.toFloat() / count
    }

    private fun sharpness(image: ImageProxy, rect: Rect): Double {
        val plane = image.planes.firstOrNull() ?: return 0.0
        val buffer = plane.buffer
        val left = rect.left.coerceIn(2, image.width - 3)
        val top = rect.top.coerceIn(2, image.height - 3)
        val right = rect.right.coerceIn(left + 1, image.width - 2)
        val bottom = rect.bottom.coerceIn(top + 1, image.height - 2)
        val step = 4
        var sum = 0.0
        var count = 0
        fun sample(px: Int, py: Int): Int {
            val safeX = px.coerceIn(0, image.width - 1)
            val safeY = py.coerceIn(0, image.height - 1)
            val index = safeY * plane.rowStride + safeX * plane.pixelStride
            return if (index < buffer.limit()) buffer.get(index).toInt() and 0xff else 0
        }
        for (y in top until bottom step step) {
            for (x in left until right step step) {
                val laplacian = 4 * sample(x, y) - sample(x - step, y) - sample(x + step, y) - sample(x, y - step) - sample(x, y + step)
                sum += laplacian.toDouble() * laplacian
                count++
            }
        }
        return if (count == 0) 0.0 else sum / count
    }

    companion object {
        private const val MOTION_GRID_W = 16
        private const val MOTION_GRID_H = 12
        private const val MOTION_HIGH = 12
        private const val FACE_STALE_MS = 900L
        private const val STABLE_AFTER_MS = 1_000L
        private const val STABLE_MOVEMENT = .018f
        private const val UI_PUBLISH_INTERVAL_MS = 33L
    }
}
