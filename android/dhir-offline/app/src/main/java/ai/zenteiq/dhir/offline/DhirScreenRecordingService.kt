package ai.zenteiq.dhir.offline

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ContentValues
import android.content.Intent
import android.content.pm.ServiceInfo
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.MediaRecorder
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.IBinder
import android.provider.MediaStore
import android.util.DisplayMetrics
import android.view.WindowManager
import androidx.core.app.NotificationCompat

/**
 * User-consented screen recorder. Android's MediaProjection confirmation is required
 * for every recording session. Video is saved to Movies/Dhir without audio capture.
 */
class DhirScreenRecordingService : Service() {
    private var projection: MediaProjection? = null
    private var recorder: MediaRecorder? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var outputUri: android.net.Uri? = null
    private var outputFd: android.os.ParcelFileDescriptor? = null
    private var started = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopRecording()
            stopSelf()
            return START_NOT_STICKY
        }
        startForegroundCompat()
        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, 0) ?: 0
        val resultData = intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        if (resultCode == 0 || resultData == null) {
            stopSelf()
            return START_NOT_STICKY
        }
        try {
            beginRecording(resultCode, resultData)
        } catch (error: Exception) {
            stopRecording()
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun startForegroundCompat() {
        val manager = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= 26) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "Dhīr screen recording", NotificationManager.IMPORTANCE_LOW)
            )
        }
        val stopIntent = Intent(this, DhirScreenRecordingService::class.java).setAction(ACTION_STOP)
        val stopPending = PendingIntent.getService(
            this, 501, stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification: Notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.presence_video_online)
            .setContentTitle("Dhīr screen recording")
            .setContentText("Recording is active. Tap Stop to finish and save.")
            .setOngoing(true)
            .addAction(android.R.drawable.ic_media_pause, "Stop", stopPending)
            .build()
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun beginRecording(resultCode: Int, data: Intent) {
        val manager = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projection = manager.getMediaProjection(resultCode, data)
            ?: throw IllegalStateException("MediaProjection was not granted")
        projection?.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                stopRecording()
                stopSelf()
            }
        }, android.os.Handler(mainLooper))

        val display = if (Build.VERSION.SDK_INT >= 30) {
            val bounds = (getSystemService(WINDOW_SERVICE) as WindowManager).currentWindowMetrics.bounds
            intArrayOf(bounds.width(), bounds.height())
        } else {
            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            (getSystemService(WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(metrics)
            intArrayOf(metrics.widthPixels, metrics.heightPixels)
        }
        val width = (display[0] - (display[0] % 2)).coerceAtLeast(2)
        val height = (display[1] - (display[1] % 2)).coerceAtLeast(2)
        val density = resources.displayMetrics.densityDpi

        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "Dhir-screen-" + System.currentTimeMillis() + ".mp4")
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/Dhir")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        outputUri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("Unable to create video file")
        outputFd = contentResolver.openFileDescriptor(outputUri!!, "w")
            ?: throw IllegalStateException("Unable to open video output")

        val video = if (Build.VERSION.SDK_INT >= 31) MediaRecorder(this) else @Suppress("DEPRECATION") MediaRecorder()
        recorder = video
        video.setVideoSource(MediaRecorder.VideoSource.SURFACE)
        video.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
        video.setVideoEncoder(MediaRecorder.VideoEncoder.H264)
        video.setVideoSize(width, height)
        video.setVideoFrameRate(30)
        video.setVideoEncodingBitRate(5_000_000)
        video.setOutputFile(outputFd!!.fileDescriptor)
        video.prepare()
        virtualDisplay = projection!!.createVirtualDisplay(
            "DhirScreenRecording", width, height, density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            video.surface, null, null
        )
        video.start()
        started = true
    }

    private fun stopRecording() {
        runCatching { if (started) recorder?.stop() }
        started = false
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { recorder?.reset(); recorder?.release() }
        recorder = null
        runCatching { projection?.stop() }
        projection = null
        runCatching { outputFd?.close() }
        outputFd = null
        outputUri?.let { uri ->
            runCatching {
                val values = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
                contentResolver.update(uri, values, null, null)
            }
        }
        outputUri = null
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    override fun onDestroy() {
        stopRecording()
        super.onDestroy()
    }

    companion object {
        const val EXTRA_RESULT_CODE = "projection_result_code"
        const val EXTRA_RESULT_DATA = "projection_result_data"
        const val ACTION_STOP = "ai.zenteiq.dhir.offline.STOP_RECORDING"
        private const val CHANNEL_ID = "dhir_screen_recording"
        private const val NOTIFICATION_ID = 501
    }
}
