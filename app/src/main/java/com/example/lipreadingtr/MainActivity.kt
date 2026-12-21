package com.example.lipreadingtr

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.example.lipreadingtr.databinding.ActivityMainBinding
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    companion object {
        private val WORDS = listOf("evet", "hayır", "tamam", "su", "merhaba")
        private const val MESSAGE_HOLD_MS = 2500L
    }

    private enum class Mode { RECORD, PREDICT }

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var recorder: DataRecorder
    private var lipHelper: LipLandmarkerHelper? = null
    private var classifier: LipClassifier? = null

    private val handler = Handler(Looper.getMainLooper())
    private var countingDown = false

    private var predicting = false
    private val predictFrames = mutableListOf<FloatArray>()

    private var holdMessageUntil = 0L

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            Toast.makeText(this, "Kamera izni gerekli", Toast.LENGTH_LONG).show()
            binding.statusText.text = "Kamera izni verilmedi"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()
        recorder = DataRecorder(this)

        binding.wordSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, WORDS
        )
        binding.recordButton.setOnClickListener { startCountdown(Mode.RECORD) }
        binding.predictButton.setOnClickListener { startCountdown(Mode.PREDICT) }

        try {
            classifier = LipClassifier(this)
        } catch (e: Throwable) {
            binding.predictButton.isEnabled = false
            binding.statusText.text = "Model yüklenemedi: ${e.message}"
        }

        lipHelper = LipLandmarkerHelper(
            context = this,
            onResult = { result -> runOnUiThread { showResult(result) } },
            onError = { message -> runOnUiThread { binding.statusText.text = message } }
        )

        if (hasCameraPermission()) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(
            this, Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

    private fun selectedWord(): String = binding.wordSpinner.selectedItem as String

    private fun holdMessage(text: String) {
        binding.statusText.text = text
        holdMessageUntil = SystemClock.uptimeMillis() + MESSAGE_HOLD_MS
    }

    private fun isMessageHeld(): Boolean = SystemClock.uptimeMillis() < holdMessageUntil

    private fun setButtonsEnabled(enabled: Boolean) {
        binding.recordButton.isEnabled = enabled
        binding.predictButton.isEnabled = enabled && classifier != null
    }

    private fun isBusy(): Boolean = countingDown || recorder.isRecording || predicting

    private fun startCountdown(mode: Mode) {
        if (isBusy()) return
        countingDown = true
        holdMessageUntil = 0L
        binding.resultText.visibility = View.GONE
        setButtonsEnabled(false)

        var remaining = 3
        val tick = object : Runnable {
            override fun run() {
                if (remaining > 0) {
                    binding.statusText.text = "Hazırlan: $remaining"
                    remaining--
                    handler.postDelayed(this, 1000)
                } else {
                    countingDown = false
                    when (mode) {
                        Mode.RECORD -> {
                            recorder.start(selectedWord())
                            binding.statusText.text = "Söyle: ${recorder.currentLabel}"
                        }
                        Mode.PREDICT -> {
                            predictFrames.clear()
                            predicting = true
                            binding.statusText.text = "Bir kelime söyle..."
                        }
                    }
                }
            }
        }
        handler.post(tick)
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { imageProxy ->
                        val helper = lipHelper
                        if (helper != null) {
                            helper.detectAsync(imageProxy, isFrontCamera = true)
                        } else {
                            imageProxy.close()
                        }
                    }
                }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis
                )
            } catch (e: Exception) {
                binding.statusText.text = "Kamera başlatılamadı: ${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun showResult(result: LipResult?) {
        binding.overlayView.setResult(result)

        if (result == null) {
            if (recorder.isRecording) {
                recorder.cancel()
                setButtonsEnabled(true)
                holdMessage("Yüz kayboldu, kayıt iptal. Tekrar dene.")
            } else if (predicting) {
                predicting = false
                predictFrames.clear()
                setButtonsEnabled(true)
                holdMessage("Yüz kayboldu, tahmin iptal. Tekrar dene.")
            } else if (!countingDown && !isMessageHeld()) {
                binding.statusText.text = "Yüz bulunamadı"
            }
            return
        }

        if (recorder.isRecording) {
            val label = recorder.currentLabel
            val done = recorder.addFrame(result)
            if (done) {
                setButtonsEnabled(true)
                holdMessage("Kaydedildi: $label (toplam ${recorder.sampleCount(label)} örnek)")
            } else {
                binding.statusText.text =
                    "Kaydediliyor: ${recorder.frameCount}/${DataRecorder.FRAMES}"
            }
        } else if (predicting) {
            predictFrames.add(DataRecorder.normalize(result))
            if (predictFrames.size >= DataRecorder.FRAMES) {
                predicting = false
                finishPrediction()
            } else {
                binding.statusText.text =
                    "Dinleniyor: ${predictFrames.size}/${DataRecorder.FRAMES}"
            }
        } else if (!countingDown && !isMessageHeld()) {
            binding.statusText.text =
                "Hazır. Ağız açıklığı: ${"%.2f".format(result.openness)}"
        }
    }

    private fun finishPrediction() {
        val model = classifier
        val frames = predictFrames.toList()
        predictFrames.clear()
        setButtonsEnabled(true)

        if (model == null) {
            holdMessage("Model yüklü değil")
            return
        }

        try {
            val prediction = model.classify(frames)
            val top3 = prediction.ranking.take(3).joinToString("\n") { (label, score) ->
                "$label  %${(score * 100).toInt()}"
            }
            binding.resultText.text = top3
            binding.resultText.visibility = View.VISIBLE
            holdMessage("Tahmin: ${prediction.label}")
        } catch (e: Throwable) {
            holdMessage("Tahmin hatası: ${e.message}")
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacksAndMessages(null)
        lipHelper?.close()
        classifier?.close()
        cameraExecutor.shutdown()
    }
}