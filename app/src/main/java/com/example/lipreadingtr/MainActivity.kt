package com.example.lipreadingtr

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.text.InputType
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.example.lipreadingtr.databinding.ActivityMainBinding
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener, SensorEventListener {

    companion object {
        private val WORDS = listOf(
            "evet", "hayır", "tamam", "su", "merhaba",
            "yardım", "ağrı", "doktor", "ilaç", "nefes", "üşüdüm",
            "dur", "kapat"
        )
        private const val MESSAGE_HOLD_MS = 2600L
        private const val BURST_COUNT = 5
    }

    private enum class TabMode { LIVE, SINGLE, TEACH, COLLECT }
    private enum class CaptureMode { RECORD, PREDICT, TEACH }

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var inferenceExecutor: ExecutorService
    private lateinit var recorder: DataRecorder
    private lateinit var calibrator: PersonalCalibrator
    private lateinit var commandExecutor: SilentCommandExecutor
    private lateinit var caregiverLog: CaregiverLog
    private lateinit var emergencyContactStore: EmergencyContactStore
    private val activityDetector = LipActivityDetector()
    private val visemeEngine = TurkishVisemeEngine()
    private val emergencyMotionDetector = EmergencyMotionDetector()
    private val blinkDetector = BlinkCommandDetector()
    private val emergencyFlashHandler = Handler(Looper.getMainLooper())
    private val emergencyCountdownHandler = Handler(Looper.getMainLooper())
    private var sensorManager: SensorManager? = null
    private var accelerometer: Sensor? = null
    private var emergencyFlashActive = false
    private var emergencyFlashBright = false
    private var emergencyCountdownActive = false
    private var nightLightEnabled = false
    private var painDialogShowing = false
    private var boundCamera: Camera? = null
    private var currentZoomRatio = 1.0f
    private var lipHelper: LipLandmarkerHelper? = null
    private var classifier: LipClassifier? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var ttsEnabled = true
    private var commandModeEnabled = true
    private var patientModeEnabled = false
    private val handler = Handler(Looper.getMainLooper())
    private var currentTab = TabMode.LIVE
    private var isFrontCamera = true
    private var liveActive = false
    private var countingDown = false
    private var capturingPredict = false
    private var capturingTeach = false
    private var captureStartMs = 0L
    private val timedCaptureFrames = mutableListOf<Pair<Long, FloatArray>>()
    private val inferenceRunning = AtomicBoolean(false)
    private var burstRemaining = 0
    private var teachRemaining = 0
    private var teachTargetWord = ""
    private val sentenceWords = mutableListOf<String>()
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
        inferenceExecutor = Executors.newSingleThreadExecutor()
        recorder = DataRecorder(this)
        calibrator = PersonalCalibrator(this)
        commandExecutor = SilentCommandExecutor(this)
        caregiverLog = CaregiverLog(this)
        emergencyContactStore = EmergencyContactStore(this)
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        accelerometer = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        tts = TextToSpeech(this, this)

        try {
            classifier = LipClassifier(this)
        } catch (e: Throwable) {
            binding.statusText.text = "Model yüklenemedi: ${e.message}"
        }

        setupUi()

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

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val res = tts?.setLanguage(Locale.forLanguageTag("tr-TR"))
            ttsReady = res != TextToSpeech.LANG_MISSING_DATA &&
                res != TextToSpeech.LANG_NOT_SUPPORTED
            if (!ttsReady) {
                tts?.language = Locale.getDefault()
                ttsReady = true
            }
            tts?.setSpeechRate(1.0f)
        }
    }

    private fun setupUi() {
        refreshWordSpinner()
        updateVocabSummary()
        updateTaughtSummary()
        updateCaregiverLogBadge()

        // 4 Mode tabs
        binding.modeToggleGroup.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            stopAllActiveWork()
            currentTab = when (checkedId) {
                R.id.tabLive -> TabMode.LIVE
                R.id.tabSingle -> TabMode.SINGLE
                R.id.tabTeach -> TabMode.TEACH
                else -> TabMode.COLLECT
            }
            binding.liveControls.visibility = if (currentTab == TabMode.LIVE) View.VISIBLE else View.GONE
            binding.singleControls.visibility = if (currentTab == TabMode.SINGLE) View.VISIBLE else View.GONE
            binding.teachControls.visibility = if (currentTab == TabMode.TEACH) View.VISIBLE else View.GONE
            binding.collectControls.visibility = if (currentTab == TabMode.COLLECT) View.VISIBLE else View.GONE
            if (currentTab == TabMode.COLLECT || currentTab == TabMode.TEACH) {
                binding.predictionCard.visibility = View.GONE
            }
            if (currentTab == TabMode.COLLECT) refreshWordSpinner()
            if (currentTab == TabMode.TEACH) updateTaughtSummary()
        }

        // Top HUD buttons
        binding.commandButton.setOnClickListener {
            commandModeEnabled = !commandModeEnabled
            val strokeColor = ContextCompat.getColor(
                this,
                if (commandModeEnabled) R.color.accent_emerald else R.color.text_muted
            )
            binding.commandButton.strokeColor = ColorStateList.valueOf(strokeColor)
            binding.commandButton.alpha = if (commandModeEnabled) 1f else 0.55f
            if (!commandModeEnabled) {
                stopEmergencyAlerts()
            }
            holdMessage(if (commandModeEnabled) "Sessiz komutlar açık (uzun bas: Acil Alarm Testi)" else "Sessiz komutlar kapalı")
        }
        binding.commandButton.setOnLongClickListener {
            commandModeEnabled = true
            binding.commandButton.alpha = 1f
            val cmd = commandExecutor.execute("yardım")
            caregiverLog.record("yardım", 100)
            updateCaregiverLogBadge()
            binding.commandBannerText.text = cmd.bannerMessage ?: "ACİL YARDIM TESTİ AKTİF"
            binding.commandBanner.setBackgroundColor(0xE6B91C1C.toInt())
            binding.commandBanner.visibility = View.VISIBLE
            updateEmergencyCallButtonVisibility(true)
            startEmergencyScreenFlash()
            if (ttsEnabled && cmd.speakOverride != null) speakTurkish(cmd.speakOverride)
            holdMessage("Acil alarm testi başlatıldı — susturmak için kırmızı banda dokun")
            true
        }

        binding.ttsButton.setOnClickListener {
            ttsEnabled = !ttsEnabled
            val strokeColor = ContextCompat.getColor(
                this,
                if (ttsEnabled) R.color.accent_cyan else R.color.text_muted
            )
            binding.ttsButton.strokeColor = ColorStateList.valueOf(strokeColor)
            binding.ttsButton.alpha = if (ttsEnabled) 1f else 0.55f
            if (!ttsEnabled) tts?.stop()
        }

        binding.flipCameraButton.setOnClickListener {
            isFrontCamera = !isFrontCamera
            binding.flipCameraButton.text = if (isFrontCamera) "Ön" else "Arka"
            currentZoomRatio = 1.0f
            binding.zoomSeekBar.progress = 0
            binding.zoomValueText.text = "1.0x"
            activityDetector.reset()
            visemeEngine.reset()
            blinkDetector.reset()
            startCamera()
        }

        binding.nightLightButton.setOnClickListener {
            toggleNightLight()
        }

        binding.callEmergencyButton.setOnClickListener {
            dialEmergencyContact()
        }
        binding.callEmergencyButton.setOnLongClickListener {
            sendEmergencySms()
            true
        }

        binding.zoomSeekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                val cam = boundCamera ?: return
                val zs = cam.cameraInfo.zoomState.value ?: return
                val minZ = zs.minZoomRatio
                val maxZ = zs.maxZoomRatio.coerceAtMost(8.0f)
                val ratio = minZ + (maxZ - minZ) * (progress / 100f)
                cam.cameraControl.setZoomRatio(ratio)
                currentZoomRatio = ratio
                binding.zoomValueText.text = String.format(Locale.US, "%.1fx", ratio)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        val scaleDetector = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val cam = boundCamera ?: return false
                val zs = cam.cameraInfo.zoomState.value ?: return false
                val maxZ = zs.maxZoomRatio.coerceAtMost(8.0f)
                val target = (currentZoomRatio * detector.scaleFactor).coerceIn(zs.minZoomRatio, maxZ)
                cam.cameraControl.setZoomRatio(target)
                currentZoomRatio = target
                val pct = if (maxZ > zs.minZoomRatio) ((target - zs.minZoomRatio) / (maxZ - zs.minZoomRatio) * 100f).toInt() else 0
                binding.zoomSeekBar.progress = pct.coerceIn(0, 100)
                binding.zoomValueText.text = String.format(Locale.US, "%.1fx", target)
                return true
            }
        })
        binding.previewView.setOnTouchListener { view, event ->
            scaleDetector.onTouchEvent(event)
            if (event.action == MotionEvent.ACTION_UP && !scaleDetector.isInProgress) {
                val cam = boundCamera
                if (cam != null) {
                    val factory = binding.previewView.meteringPointFactory
                    val pt = factory.createPoint(event.x, event.y)
                    val action = FocusMeteringAction.Builder(pt).build()
                    cam.cameraControl.startFocusAndMetering(action)
                    holdMessage("Hedef odaklandı")
                }
                view.performClick()
            }
            true
        }

        binding.patientModeButton.setOnClickListener {
            patientModeEnabled = !patientModeEnabled
            applyPatientModeUi()
        }

        binding.caregiverLogButton.setOnClickListener {
            showCaregiverLogDialog()
        }

        val teachPresets = listOf(
            binding.chipYardim to "yardım",
            binding.chipAgri to "ağrı",
            binding.chipDoktor to "doktor",
            binding.chipIlac to "ilaç",
            binding.chipNefes to "nefes",
            binding.chipUsudum to "üşüdüm"
        )
        for ((chip, presetWord) in teachPresets) {
            chip.setOnClickListener {
                binding.customWordInput.setText(presetWord)
                binding.customWordInput.setSelection(presetWord.length)
                holdMessage("Seçildi: '$presetWord' — '3x Öğret' düğmesine bas")
            }
        }

        binding.stopCommandButton.setOnClickListener {
            stopEmergencyAlerts()
            tts?.stop()
            holdMessage("Alarm ve uyarılar durduruldu")
        }
        binding.commandBanner.setOnClickListener {
            stopEmergencyAlerts()
            tts?.stop()
            holdMessage("Alarm ve uyarılar durduruldu")
        }

        binding.liveToggleButton.setOnClickListener {
            if (classifier == null) {
                Toast.makeText(this, "Model yüklü değil", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            liveActive = !liveActive
            activityDetector.reset()
            updateLiveButtonUi()
            if (liveActive) {
                performConfirmHaptic()
                holdMessage("Canlı mod aktif — sessizce söyle")
            } else {
                binding.overlayView.setVisualState(LipOverlayView.VisualState.IDLE)
                binding.energyProgressBar.progress = 0
                holdMessage("Canlı mod durduruldu")
            }
        }

        binding.quickPredictButton.setOnClickListener { startCountdown(CaptureMode.PREDICT, 1) }
        binding.predictButton.setOnClickListener { startCountdown(CaptureMode.PREDICT, 3) }
        binding.teachWordButton.setOnClickListener {
            val model = classifier
            if (model == null || !model.supportsEmbedding) {
                Toast.makeText(this, "Bu model cihaz içi öğretmeyi desteklemiyor", Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            val word = binding.customWordInput.text.toString().trim().lowercase(Locale.forLanguageTag("tr-TR"))
            if (word.isEmpty()) {
                Toast.makeText(this, "Önce öğretmek istediğin kelimeyi yaz", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            teachTargetWord = word
            teachRemaining = PersonalCalibrator.RECOMMENDED_SHOTS - 1
            startCountdown(CaptureMode.TEACH, 2)
        }

        binding.clearTaughtButton.setOnClickListener {
            calibrator.clearAll()
            updateTaughtSummary()
            updateVocabSummary()
            holdMessage("Kişisel kelimeler sıfırlandı")
        }

        binding.recordButton.setOnClickListener {
            burstRemaining = 0
            startCountdown(CaptureMode.RECORD, 3)
        }
        binding.burstButton.setOnClickListener {
            burstRemaining = BURST_COUNT - 1
            startCountdown(CaptureMode.RECORD, 2)
        }
        binding.undoSampleButton.setOnClickListener {
            val removed = recorder.deleteLastSample()
            if (removed != null) {
                refreshWordSpinner()
                holdMessage("Son '$removed' kaydı silindi")
            } else {
                Toast.makeText(this, "Silinecek kayıt yok", Toast.LENGTH_SHORT).show()
            }
        }
        binding.exportButton.setOnClickListener { shareCsvFile() }
        binding.speakSentenceButton.setOnClickListener {
            if (sentenceWords.isNotEmpty()) speakTurkish(sentenceWords.joinToString(" "))
        }
        binding.undoWordButton.setOnClickListener {
            if (sentenceWords.isNotEmpty()) {
                sentenceWords.removeAt(sentenceWords.lastIndex)
                updateSentenceBar()
            }
        }
        binding.clearSentenceButton.setOnClickListener {
            sentenceWords.clear()
            updateSentenceBar()
        }

        val hasModel = classifier != null
        binding.liveToggleButton.isEnabled = hasModel
        binding.quickPredictButton.isEnabled = hasModel
        binding.predictButton.isEnabled = hasModel
        binding.teachWordButton.isEnabled = hasModel && (classifier?.supportsEmbedding == true)
    }

    private fun applyPatientModeUi() {
        if (patientModeEnabled) {
            binding.patientModeButton.text = "Hasta ✓"
            binding.patientModeButton.setTextColor(ContextCompat.getColor(this, R.color.accent_emerald))
            binding.visemeStrip.visibility = View.GONE
            binding.predictedWordText.textSize = 40f
            binding.sentenceText.textSize = 18f
            binding.rankRow2.visibility = View.GONE
            binding.rankRow3.visibility = View.GONE
            ttsEnabled = true
            commandModeEnabled = true
            binding.ttsButton.alpha = 1f
            binding.commandButton.alpha = 1f
            holdMessage("Hasta modu açık: Büyük yazı · Sesli okuma · SOS aktif")
        } else {
            binding.patientModeButton.text = "Hasta"
            binding.patientModeButton.setTextColor(ContextCompat.getColor(this, R.color.text_secondary))
            binding.visemeStrip.visibility = View.VISIBLE
            binding.predictedWordText.textSize = 24f
            binding.sentenceText.textSize = 13f
            holdMessage("Standart mod (tam telemetri açık)")
        }
    }

    private fun updateVocabSummary() {
        val base = (classifier?.labels ?: emptyList()).filterNot { it.equals("sessiz", ignoreCase = true) }
        val custom = calibrator.wordCounts().keys.filter { it !in base && !it.equals("sessiz", ignoreCase = true) }
        val all = base + custom.map { "$it★" }
        val text = if (all.isNotEmpty()) {
            "Aktif (${all.size}): ${all.joinToString(" · ")}"
        } else {
            "Model yüklü değil"
        }
        binding.vocabInfoText.text = text
        binding.singleVocabText.text = text
    }

    private fun updateTaughtSummary() {
        val counts = calibrator.wordCounts()
        binding.taughtSummaryText.text = if (counts.isEmpty()) {
            "Henüz kişisel kelime öğretilmedi (örn: yardım, okul, kahve)"
        } else {
            "Öğretilen: " + counts.entries.joinToString(" · ") { "${it.key}(${it.value})" }
        }
    }

    private fun updateLiveButtonUi() {
        if (liveActive) {
            binding.liveToggleButton.text = "Canlı Okumayı Durdur"
            binding.liveToggleButton.backgroundTintList = ColorStateList.valueOf(
                ContextCompat.getColor(this, R.color.accent_coral)
            )
            binding.liveToggleButton.setTextColor(ContextCompat.getColor(this, R.color.white))
        } else {
            binding.liveToggleButton.text = "Canlı Okumayı Başlat"
            binding.liveToggleButton.backgroundTintList = ColorStateList.valueOf(
                ContextCompat.getColor(this, R.color.accent_emerald)
            )
            binding.liveToggleButton.setTextColor(ContextCompat.getColor(this, R.color.bg_dark))
        }
    }

    private fun refreshWordSpinner() {
        val selectedPos = binding.wordSpinner.selectedItemPosition.coerceAtLeast(0)
        val counts = recorder.allSampleCounts()
        val trainedSet = classifier?.labels?.toSet() ?: emptySet()
        val displayItems = WORDS.map { w ->
            val cnt = counts[w] ?: 0
            val badge = if (w in trainedSet) "★" else "•"
            "$badge $w  ($cnt örnek)"
        }
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, displayItems)
        binding.wordSpinner.adapter = adapter
        if (selectedPos < WORDS.size) binding.wordSpinner.setSelection(selectedPos)
    }

    private fun selectedWord(): String {
        val idx = binding.wordSpinner.selectedItemPosition.coerceIn(0, WORDS.lastIndex)
        return WORDS[idx]
    }

    private fun shareCsvFile() {
        val file = recorder.getCsvFile()
        if (!file.exists() || file.length() == 0L) {
            Toast.makeText(this, "Henüz kayıtlı veri yok", Toast.LENGTH_SHORT).show()
            return
        }
        try {
            val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", file)
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "text/csv"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "LipReadingTR Veri Seti (${recorder.totalSampleCount()} örnek)")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(intent, "lip_data.csv Paylaş"))
        } catch (e: Exception) {
            Toast.makeText(this, "Paylaşım hatası: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun speakTurkish(text: String) {
        if (ttsReady && text.isNotBlank()) {
            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "lip_${SystemClock.uptimeMillis()}")
        }
    }

    private fun updateSentenceBar() {
        if (sentenceWords.isEmpty()) {
            binding.sentenceBar.visibility = View.GONE
        } else {
            binding.sentenceBar.visibility = View.VISIBLE
            binding.sentenceText.text = sentenceWords.joinToString(" · ")
        }
    }

    private fun performConfirmHaptic() {
        val code = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            HapticFeedbackConstants.CONFIRM
        } else {
            HapticFeedbackConstants.LONG_PRESS
        }
        binding.root.performHapticFeedback(code)
    }

    private fun setStatusDotColor(colorRes: Int) {
        binding.statusDot.backgroundTintList = ColorStateList.valueOf(
            ContextCompat.getColor(this, colorRes)
        )
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun holdMessage(text: String) {
        binding.statusText.text = text
        holdMessageUntil = SystemClock.uptimeMillis() + MESSAGE_HOLD_MS
    }

    private fun isMessageHeld(): Boolean = SystemClock.uptimeMillis() < holdMessageUntil

    private fun setActionButtonsEnabled(enabled: Boolean) {
        binding.recordButton.isEnabled = enabled
        binding.burstButton.isEnabled = enabled
        binding.predictButton.isEnabled = enabled && classifier != null
        binding.quickPredictButton.isEnabled = enabled && classifier != null
        binding.teachWordButton.isEnabled = enabled && (classifier?.supportsEmbedding == true)
    }

    private fun isBusy(): Boolean = countingDown || recorder.isRecording || capturingPredict || capturingTeach

    private fun stopAllActiveWork() {
        handler.removeCallbacksAndMessages(null)
        liveActive = false
        updateLiveButtonUi()
        countingDown = false
        capturingPredict = false
        capturingTeach = false
        burstRemaining = 0
        teachRemaining = 0
        timedCaptureFrames.clear()
        recorder.cancel()
        activityDetector.reset()
        binding.overlayView.setCountdown(0)
        binding.overlayView.setVisualState(LipOverlayView.VisualState.IDLE)
        binding.energyProgressBar.progress = 0
        setActionButtonsEnabled(true)
    }

    private fun startCountdown(mode: CaptureMode, seconds: Int) {
        if (isBusy()) return
        countingDown = true
        holdMessageUntil = 0L
        setActionButtonsEnabled(false)
        setStatusDotColor(R.color.accent_amber)

        var remaining = seconds
        val tick = object : Runnable {
            override fun run() {
                if (!countingDown) return
                if (remaining > 0) {
                    binding.statusText.text = "Hazırlan: $remaining"
                    binding.overlayView.setCountdown(remaining)
                    binding.root.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    remaining--
                    handler.postDelayed(this, 850)
                } else {
                    countingDown = false
                    binding.overlayView.setCountdown(0)
                    when (mode) {
                        CaptureMode.RECORD -> {
                            recorder.start(selectedWord())
                            setStatusDotColor(R.color.accent_coral)
                            binding.overlayView.setVisualState(LipOverlayView.VisualState.RECORDING, 0f)
                            binding.statusText.text = "Söyle: ${recorder.currentLabel}"
                        }
                        CaptureMode.PREDICT -> {
                            timedCaptureFrames.clear()
                            captureStartMs = 0L
                            capturingPredict = true
                            setStatusDotColor(R.color.accent_emerald)
                            binding.overlayView.setVisualState(LipOverlayView.VisualState.LISTENING, 0f)
                            binding.statusText.text = "Kelime söyle..."
                        }
                        CaptureMode.TEACH -> {
                            timedCaptureFrames.clear()
                            captureStartMs = 0L
                            capturingTeach = true
                            setStatusDotColor(R.color.accent_amber)
                            binding.overlayView.setVisualState(LipOverlayView.VisualState.RECORDING, 0f)
                            binding.statusText.text = "Öğretiliyor: $teachTargetWord"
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
                            helper.detectAsync(imageProxy, isFrontCamera = isFrontCamera)
                        } else {
                            imageProxy.close()
                        }
                    }
                }
            val selector = if (isFrontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }
            try {
                cameraProvider.unbindAll()
                boundCamera = cameraProvider.bindToLifecycle(this, selector, preview, analysis)
            } catch (e: Exception) {
                binding.statusText.text = "Kamera başlatılamadı: ${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun showResult(result: LipResult?) {
        binding.overlayView.setResult(result)

        if (result == null) {
            emergencyMotionDetector.resetFaceTracking()
            blinkDetector.reset()
            if (recorder.isRecording || capturingPredict || capturingTeach) {
                recorder.cancel()
                capturingPredict = false
                capturingTeach = false
                burstRemaining = 0
                teachRemaining = 0
                timedCaptureFrames.clear()
                setActionButtonsEnabled(true)
                binding.overlayView.setVisualState(LipOverlayView.VisualState.IDLE)
                setStatusDotColor(R.color.accent_coral)
                holdMessage("Yüz kayboldu, işlem iptal.")
            } else {
                if (liveActive) {
                    activityDetector.reset()
                    binding.energyProgressBar.progress = 0
                }
                if (!countingDown && !isMessageHeld()) {
                    setStatusDotColor(R.color.text_muted)
                    binding.statusText.text = "Yüz aranıyor..."
                }
            }
            return
        }

        val visSnap = visemeEngine.analyze(result.openness, result.blendshapes)
        binding.visemeBadge.text = "VİZEM: ${visSnap.current.code}"
        binding.visemeTrailText.text = visSnap.recentTrail
        binding.blendshapeText.text = "Çene %${visSnap.jawPct} · Büz %${visSnap.puckerPct} · Bas %${visSnap.pressPct}"

        val px = result.mouthWidthPx.toInt()
        if (commandModeEnabled && !emergencyCountdownActive && !emergencyFlashActive && result.points.isNotEmpty()) {
            var sumX = 0f
            var sumY = 0f
            for ((nx, ny) in result.points) {
                sumX += nx * result.imageWidth
                sumY += ny * result.imageHeight
            }
            val cx = sumX / result.points.size
            val cy = sumY / result.points.size
            val tremorTrigger = emergencyMotionDetector.processFaceCenter(
                cx,
                cy,
                result.mouthWidthPx,
                result.timestampMs
            )
            if (tremorTrigger != null) {
                startEmergencyCountdown(tremorTrigger)
            }
        }
        if ((patientModeEnabled || (liveActive && commandModeEnabled)) && !isBusy() && !emergencyCountdownActive) {
            val blinkAction = blinkDetector.processBlink(
                result.blendshapes.eyeBlinkLeft,
                result.blendshapes.eyeBlinkRight,
                result.timestampMs
            )
            if (blinkAction != null) {
                handleBlinkAction(blinkAction)
            }
        }
        val (qLabel, qColor) = when {
            px >= 42 -> "Ağız ${px}px · İYİ" to R.color.accent_emerald
            px >= 24 -> "Ağız ${px}px · ORTA" to R.color.accent_amber
            else -> "Ağız ${px}px · YAKLAŞTIR" to R.color.accent_coral
        }
        binding.mouthQualityText.text = qLabel
        binding.mouthQualityText.setTextColor(ContextCompat.getColor(this, qColor))

        if (recorder.isRecording) {
            val label = recorder.currentLabel
            val done = recorder.addFrame(result)
            val progress = recorder.progress(result.timestampMs)
            binding.overlayView.setVisualState(LipOverlayView.VisualState.RECORDING, progress)
            if (done) {
                performConfirmHaptic()
                refreshWordSpinner()
                val total = recorder.sampleCount(label)
                if (burstRemaining > 0) {
                    burstRemaining--
                    holdMessage("Kaydedildi ($total) — kalan seri: ${burstRemaining + 1}")
                    binding.overlayView.setVisualState(LipOverlayView.VisualState.DETECTED)
                    handler.postDelayed({
                        if (currentTab == TabMode.COLLECT && !isBusy()) {
                            startCountdown(CaptureMode.RECORD, 2)
                        }
                    }, 850)
                } else {
                    setActionButtonsEnabled(true)
                    binding.overlayView.setVisualState(LipOverlayView.VisualState.IDLE)
                    setStatusDotColor(R.color.accent_emerald)
                    holdMessage("Kaydedildi: $label ($total örnek)")
                }
            } else {
                binding.statusText.text = "Kayıt %${(progress * 100).toInt()} (${recorder.frameCount} kare)"
            }
            return
        }

        if (capturingPredict || capturingTeach) {
            val ts = result.timestampMs
            if (captureStartMs == 0L) captureStartMs = ts
            timedCaptureFrames.add(ts to DataRecorder.normalize(result))
            val elapsed = ts - captureStartMs
            val progress = (elapsed.toFloat() / DataRecorder.CAPTURE_WINDOW_MS.toFloat()).coerceIn(0f, 1f)
            binding.overlayView.setVisualState(
                if (capturingTeach) LipOverlayView.VisualState.RECORDING else LipOverlayView.VisualState.LISTENING,
                progress
            )
            if (elapsed >= DataRecorder.CAPTURE_WINDOW_MS && timedCaptureFrames.size >= 10) {
                val resampled = DataRecorder.resampleByTimestamps(timedCaptureFrames, DataRecorder.FRAMES)
                timedCaptureFrames.clear()
                captureStartMs = 0L
                val isTeach = capturingTeach
                capturingPredict = false
                capturingTeach = false
                if (isTeach) {
                    processTeachSampleAsync(teachTargetWord, resampled)
                } else {
                    setActionButtonsEnabled(true)
                    runClassificationAsync(resampled, fromLiveMode = false)
                }
            } else {
                val prefix = if (capturingTeach) "Öğreniliyor ($teachTargetWord)" else "Okunuyor"
                binding.statusText.text = "$prefix %${(progress * 100).toInt()}"
            }
            return
        }

        if (liveActive && currentTab == TabMode.LIVE) {
            val norm = DataRecorder.normalize(result)
            val update = activityDetector.processFrame(
                normalizedFrame = norm,
                openness = result.openness,
                nowMs = result.timestampMs,
                blendshapes = result.blendshapes,
                isPureSmile = visSnap.isPureSmile
            )
            binding.energyProgressBar.progress = (update.normalizedEnergy * 100f).toInt()

            if (update.state == LipActivityDetector.State.SPEAKING) {
                val p = (update.capturedCount.toFloat() / DataRecorder.FRAMES.toFloat()).coerceIn(0f, 1f)
                binding.overlayView.setVisualState(LipOverlayView.VisualState.LISTENING, p)
                setStatusDotColor(R.color.accent_emerald)
                binding.liveHintText.text = "Konuşma algılandı (${visSnap.current.label})..."
                binding.statusText.text = "Dudak okunuyor..."
            } else if (!isMessageHeld()) {
                binding.overlayView.setVisualState(LipOverlayView.VisualState.IDLE)
                setStatusDotColor(R.color.accent_cyan)
                binding.liveHintText.text = if (visSnap.isPureSmile) {
                    "Gülümseme filtrelendi (konuşma bekleniyor)"
                } else {
                    "Hazır — sessizce kelime söyle"
                }
                binding.statusText.text = "Canlı mod dinliyor"
            }

            if (update.completedUtterance != null) {
                runClassificationAsync(update.completedUtterance, fromLiveMode = true)
            }
            return
        }

        if (!countingDown && !isMessageHeld()) {
            setStatusDotColor(R.color.accent_cyan)
            binding.overlayView.setVisualState(LipOverlayView.VisualState.IDLE)
            binding.statusText.text = "Yüz kilitlendi · ${visSnap.current.label}"
        }
    }

    private fun processTeachSampleAsync(word: String, frames: List<FloatArray>) {
        val model = classifier ?: return
        inferenceExecutor.execute {
            try {
                val emb = model.extractEmbedding(frames)
                runOnUiThread {
                    if (emb == null) {
                        setActionButtonsEnabled(true)
                        holdMessage("Embedding çıkarılamadı")
                        return@runOnUiThread
                    }
                    val count = calibrator.addExample(word, emb)
                    updateTaughtSummary()
                    updateVocabSummary()
                    performConfirmHaptic()
                    if (teachRemaining > 0) {
                        teachRemaining--
                        holdMessage("'$word' öğrenildi ($count) — kalan tekrar: ${teachRemaining + 1}")
                        binding.overlayView.setVisualState(LipOverlayView.VisualState.DETECTED)
                        handler.postDelayed({
                            if (currentTab == TabMode.TEACH && !isBusy()) {
                                startCountdown(CaptureMode.TEACH, 2)
                            }
                        }, 850)
                    } else {
                        setActionButtonsEnabled(true)
                        binding.overlayView.setVisualState(LipOverlayView.VisualState.DETECTED)
                        setStatusDotColor(R.color.accent_emerald)
                        holdMessage("Hazır! '$word' artık Canlı/Tekli modda tanınır ($count örnek)")
                        if (ttsEnabled) speakTurkish("$word öğrenildi")
                    }
                }
            } catch (e: Throwable) {
                runOnUiThread {
                    setActionButtonsEnabled(true)
                    holdMessage("Öğretme hatası: ${e.message}")
                }
            }
        }
    }

    private fun runClassificationAsync(frames: List<FloatArray>, fromLiveMode: Boolean) {
        val model = classifier ?: return
        if (!inferenceRunning.compareAndSet(false, true)) return

        inferenceExecutor.execute {
            try {
                val minConf = if (fromLiveMode) 0.50f else 0.40f
                val minMargin = if (fromLiveMode) 0.14f else 0.08f
                val prediction = model.classify(frames, minConf, minMargin, calibrator)
                runOnUiThread { displayPrediction(prediction, fromLiveMode) }
            } catch (e: Throwable) {
                runOnUiThread { holdMessage("Tahmin hatası: ${e.message}") }
            } finally {
                inferenceRunning.set(false)
            }
        }
    }

    private fun displayPrediction(prediction: Prediction, fromLiveMode: Boolean) {
        binding.latencyText.text = "${prediction.inferenceTimeMs} ms"
        binding.predictionCard.visibility = View.VISIBLE

        // Suppress explicit 'sessiz' (non-speech) predictions cleanly in Live Mode
        if (prediction.label.equals("sessiz", ignoreCase = true)) {
            if (fromLiveMode) {
                setStatusDotColor(R.color.accent_cyan)
                holdMessage("Konuşma yok (sessiz)")
                return
            }
        }

        val topPct = (prediction.confidence * 100f).toInt()
        val personalTag = if (prediction.usedPersonalization) " ★" else ""
        if (prediction.isConfident) {
            binding.predictedWordText.text =
                prediction.label.uppercase(Locale.forLanguageTag("tr-TR")) + personalTag
            binding.predictedWordText.setTextColor(ContextCompat.getColor(this, R.color.text_primary))
            binding.confidenceBadge.text = "%$topPct"
            binding.confidenceBadge.setTextColor(ContextCompat.getColor(this, R.color.accent_emerald))

            binding.overlayView.setVisualState(LipOverlayView.VisualState.DETECTED)
            setStatusDotColor(R.color.accent_emerald)
            performConfirmHaptic()
            holdMessage("Tahmin: ${prediction.label} (%$topPct)")

            sentenceWords.add(prediction.label)
            if (sentenceWords.size > 16) sentenceWords.removeAt(0)
            updateSentenceBar()

            caregiverLog.record(prediction.label, topPct)
            updateCaregiverLogBadge()

            var spokenText = prediction.label
            if (commandModeEnabled) {
                val cmd = commandExecutor.execute(prediction.label)
                if (cmd.handled) {
                    if (cmd.bannerMessage != null) {
                        binding.commandBannerText.text = cmd.bannerMessage
                        val bannerColor = when (cmd.alertLevel) {
                            SilentCommandExecutor.AlertLevel.CRITICAL -> 0xE6B91C1C.toInt()
                            SilentCommandExecutor.AlertLevel.URGENT -> 0xE6D97706.toInt()
                            else -> 0xE60F766E.toInt()
                        }
                        binding.commandBanner.setBackgroundColor(bannerColor)
                        binding.commandBanner.visibility = View.VISIBLE
                        updateEmergencyCallButtonVisibility(cmd.alertLevel == SilentCommandExecutor.AlertLevel.CRITICAL)
                    }
                    if (cmd.alertLevel == SilentCommandExecutor.AlertLevel.CRITICAL) {
                        startEmergencyScreenFlash()
                    } else if (cmd.alertLevel == SilentCommandExecutor.AlertLevel.INFO) {
                        stopEmergencyScreenFlash()
                    }
                    if (cmd.speakOverride != null) spokenText = cmd.speakOverride
                    if (cmd.shouldStopLive && liveActive) {
                        liveActive = false
                        updateLiveButtonUi()
                    }
                }
            }

            if (ttsEnabled) speakTurkish(spokenText)

            val normLabel = prediction.label.trim().lowercase(Locale.forLanguageTag("tr-TR"))
            if ((normLabel == "ağrı" || normLabel == "agri") && !painDialogShowing) {
                showPainDetailDialog()
            }
        } else {
            binding.predictedWordText.text = "${prediction.label}?"
            binding.predictedWordText.setTextColor(ContextCompat.getColor(this, R.color.accent_amber))
            binding.confidenceBadge.text = "Düşük %$topPct"
            binding.confidenceBadge.setTextColor(ContextCompat.getColor(this, R.color.accent_amber))
            setStatusDotColor(R.color.accent_amber)
            holdMessage(if (fromLiveMode) "Emin değilim (%$topPct)" else "Düşük güven: ${prediction.label} (%$topPct)")
        }

        val top3 = prediction.ranking.take(3)
        bindRankRow(top3.getOrNull(0), binding.rankRow1, binding.bar1Label, binding.bar1Progress, binding.bar1Pct)
        if (patientModeEnabled) {
            binding.rankRow2.visibility = View.GONE
            binding.rankRow3.visibility = View.GONE
        } else {
            bindRankRow(top3.getOrNull(1), binding.rankRow2, binding.bar2Label, binding.bar2Progress, binding.bar2Pct)
            bindRankRow(top3.getOrNull(2), binding.rankRow3, binding.bar3Label, binding.bar3Progress, binding.bar3Pct)
        }
    }

    private fun bindRankRow(
        item: Pair<String, Float>?,
        row: View,
        labelView: android.widget.TextView,
        progressBar: android.widget.ProgressBar,
        pctView: android.widget.TextView
    ) {
        if (item == null) {
            row.visibility = View.GONE
            return
        }
        row.visibility = View.VISIBLE
        val pct = (item.second * 100f).toInt().coerceIn(0, 100)
        labelView.text = item.first
        progressBar.progress = pct
        pctView.text = "%$pct"
    }

    private fun updateCaregiverLogBadge() {
        val n = caregiverLog.count()
        binding.caregiverLogButton.text = if (n > 0) "Günlük ($n)" else "Günlük"
    }

    private fun showCaregiverLogDialog() {
        val contact = emergencyContactStore.get()
        val contactLine = if (contact != null) {
            "Acil Kişi: ${contact.name} (${contact.phone})"
        } else {
            "Acil Kişi: Kayıtlı değil"
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(42, 24, 42, 12)
        }
        val contactView = TextView(this).apply {
            text = contactLine
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.accent_cyan))
            setPadding(0, 0, 0, 16)
        }
        val logText = TextView(this).apply {
            text = caregiverLog.formatShiftReport()
            textSize = 14f
        }
        val scroll = ScrollView(this).apply {
            addView(logText)
        }
        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, 16, 0, 0)
        }
        val speakBtn = com.google.android.material.button.MaterialButton(this).apply {
            text = "Sesli Oku"
            textSize = 12f
            setOnClickListener { speakTurkish(caregiverLog.formatForSpeech()) }
        }
        val contactBtn = com.google.android.material.button.MaterialButton(this).apply {
            text = "Acil Kişi"
            textSize = 12f
            setOnClickListener { showEmergencyContactDialog() }
        }
        actionRow.addView(speakBtn)
        actionRow.addView(contactBtn)
        container.addView(contactView)
        container.addView(scroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 520))
        container.addView(actionRow)

        AlertDialog.Builder(this)
            .setTitle("Refakatçi Talep Günlüğü (${caregiverLog.count()})")
            .setView(container)
            .setPositiveButton("Raporu Paylaş") { _, _ -> shareShiftReport() }
            .setNeutralButton("Kapat", null)
            .setNegativeButton("Temizle") { _, _ ->
                caregiverLog.clear()
                updateCaregiverLogBadge()
                holdMessage("Refakatçi günlüğü temizlendi")
            }
            .show()
    }

    private fun shareShiftReport() {
        val report = caregiverLog.formatShiftReport()
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "LipReading TR Refakatçi Vardiya Raporu")
            putExtra(Intent.EXTRA_TEXT, report)
        }
        startActivity(Intent.createChooser(intent, "Vardiya Raporunu Paylaş"))
    }

    private fun showEmergencyContactDialog() {
        val existing = emergencyContactStore.get()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 24, 48, 12)
        }
        val nameInput = EditText(this).apply {
            hint = "Refakatçi Adı (örn: Ayşe)"
            setText(existing?.name.orEmpty())
        }
        val phoneInput = EditText(this).apply {
            hint = "Telefon Numarası (örn: 05XX...)"
            inputType = InputType.TYPE_CLASS_PHONE
            setText(existing?.phone.orEmpty())
        }
        box.addView(nameInput)
        box.addView(phoneInput)

        AlertDialog.Builder(this)
            .setTitle("Acil Refakatçi Numarası")
            .setMessage("Acil alarmda tek dokunuşla arama, uzun basışla hazır SMS açılır.")
            .setView(box)
            .setPositiveButton("Kaydet") { _, _ ->
                val p = phoneInput.text.toString().trim()
                if (p.isNotEmpty()) {
                    emergencyContactStore.save(nameInput.text.toString(), p)
                    holdMessage("Acil kişi kaydedildi: $p")
                }
            }
            .setNegativeButton("Sil") { _, _ ->
                emergencyContactStore.clear()
                updateEmergencyCallButtonVisibility(false)
                holdMessage("Acil kişi silindi")
            }
            .setNeutralButton("İptal", null)
            .show()
    }

    private fun updateEmergencyCallButtonVisibility(showForEmergency: Boolean) {
        val hasContact = emergencyContactStore.get() != null
        binding.callEmergencyButton.visibility = if (showForEmergency && hasContact) View.VISIBLE else View.GONE
    }

    private fun dialEmergencyContact() {
        val contact = emergencyContactStore.get() ?: return
        try {
            startActivity(Intent(Intent.ACTION_DIAL, Uri.parse("tel:${contact.phone}")))
        } catch (e: Exception) {
            Toast.makeText(this, "Arama açılamadı: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun sendEmergencySms() {
        val contact = emergencyContactStore.get() ?: return
        val timeStr = SimpleDateFormat("HH:mm", Locale.forLanguageTag("tr-TR")).format(Date())
        try {
            val intent = Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:${contact.phone}")).apply {
                putExtra("sms_body", "ACİL: Hasta yardım istedi ($timeStr) — LipReading TR")
            }
            startActivity(intent)
        } catch (e: Exception) {
            Toast.makeText(this, "SMS açılamadı: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun toggleNightLight() {
        nightLightEnabled = !nightLightEnabled
        binding.nightLightOverlay.visibility = if (nightLightEnabled) View.VISIBLE else View.GONE
        val stroke = ContextCompat.getColor(
            this,
            if (nightLightEnabled) R.color.accent_amber else R.color.surface_card_stroke
        )
        binding.nightLightButton.strokeColor = ColorStateList.valueOf(stroke)
        binding.nightLightButton.text = if (nightLightEnabled) "Işık ✓" else "Işık"
        val lp = window.attributes
        lp.screenBrightness = if (nightLightEnabled) 0.95f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = lp
        holdMessage(if (nightLightEnabled) "Gece dolgu ışığı açık" else "Gece dolgu ışığı kapalı")
    }

    private fun showPainDetailDialog() {
        painDialogShowing = true
        val regions = arrayOf("Baş", "Göğüs", "Karın", "Sırt", "Bacak")
        val severities = arrayOf("Hafif", "Orta", "Şiddetli")
        var selectedRegion = regions[0]

        AlertDialog.Builder(this)
            .setTitle("Ağrı Nerede?")
            .setItems(regions) { _, which ->
                selectedRegion = regions[which]
                AlertDialog.Builder(this)
                    .setTitle("$selectedRegion Ağrısı — Şiddeti?")
                    .setItems(severities) { _, sIdx ->
                        painDialogShowing = false
                        val sev = severities[sIdx]
                        val detail = "ağrı (${selectedRegion.lowercase(Locale.forLanguageTag("tr-TR"))} · ${sev.lowercase(Locale.forLanguageTag("tr-TR"))})"
                        caregiverLog.record(detail, 100)
                        updateCaregiverLogBadge()
                        val spoken = "$selectedRegion bölgemde $sev ağrı var"
                        if (ttsEnabled) speakTurkish(spoken)
                        holdMessage(spoken)
                        if (sev == "Şiddetli") {
                            commandExecutor.startCriticalEmergency()
                            binding.commandBannerText.text = "ŞİDDETLİ $selectedRegion AĞRISI — ACİL UYARI"
                            binding.commandBanner.setBackgroundColor(0xE6B91C1C.toInt())
                            binding.commandBanner.visibility = View.VISIBLE
                            updateEmergencyCallButtonVisibility(true)
                            startEmergencyScreenFlash()
                        }
                    }
                    .setOnCancelListener { painDialogShowing = false }
                    .setNegativeButton("Kapat") { _, _ -> painDialogShowing = false }
                    .show()
            }
            .setOnCancelListener { painDialogShowing = false }
            .setNegativeButton("Kapat") { _, _ -> painDialogShowing = false }
            .show()
    }

    private fun handleBlinkAction(action: BlinkCommandDetector.Action) {
        performConfirmHaptic()
        binding.predictionCard.visibility = View.VISIBLE
        if (action == BlinkCommandDetector.Action.YES) {
            binding.predictedWordText.text = "EVET (GÖZ)"
            binding.predictedWordText.setTextColor(ContextCompat.getColor(this, R.color.accent_emerald))
            binding.confidenceBadge.text = "2x Göz"
            sentenceWords.add("evet")
            if (sentenceWords.size > 16) sentenceWords.removeAt(0)
            updateSentenceBar()
            caregiverLog.record("evet (göz)", 100)
            updateCaregiverLogBadge()
            holdMessage("Göz kırpma algılandı: EVET")
            if (ttsEnabled) speakTurkish("evet")
        } else {
            binding.predictedWordText.text = "YARDIM (GÖZ)"
            binding.predictedWordText.setTextColor(ContextCompat.getColor(this, R.color.accent_coral))
            binding.confidenceBadge.text = "3x Göz"
            caregiverLog.record("yardım", 100)
            updateCaregiverLogBadge()
            val cmd = commandExecutor.execute("yardım")
            binding.commandBannerText.text = cmd.bannerMessage ?: "ACİL YARDIM (GÖZ KIRPMA)"
            binding.commandBanner.setBackgroundColor(0xE6B91C1C.toInt())
            binding.commandBanner.visibility = View.VISIBLE
            updateEmergencyCallButtonVisibility(true)
            startEmergencyScreenFlash()
            holdMessage("3x uzun göz kırpma: ACİL YARDIM!")
            if (ttsEnabled) speakTurkish("Acil yardım gerekiyor!")
        }
    }

    private fun startEmergencyScreenFlash() {
        if (emergencyFlashActive) return
        emergencyFlashActive = true
        emergencyFlashBright = true
        binding.emergencyFlashOverlay.visibility = View.VISIBLE
        val flashTick = object : Runnable {
            override fun run() {
                if (!emergencyFlashActive) return
                binding.emergencyFlashOverlay.alpha = if (emergencyFlashBright) 0.9f else 0.15f
                emergencyFlashBright = !emergencyFlashBright
                emergencyFlashHandler.postDelayed(this, 450L)
            }
        }
        emergencyFlashHandler.post(flashTick)
    }

    private fun stopEmergencyScreenFlash() {
        emergencyFlashActive = false
        emergencyFlashHandler.removeCallbacksAndMessages(null)
        binding.emergencyFlashOverlay.visibility = View.GONE
    }

    private fun startEmergencyCountdown(trigger: EmergencyMotionDetector.Trigger) {
        if (emergencyCountdownActive || emergencyFlashActive) return
        emergencyCountdownActive = true
        var remaining = 5
        binding.stopCommandButton.text = "İptal"
        binding.commandBanner.setBackgroundColor(0xE6D97706.toInt())
        binding.commandBanner.visibility = View.VISIBLE

        val tick = object : Runnable {
            override fun run() {
                if (!emergencyCountdownActive) return
                if (remaining > 0) {
                    binding.commandBannerText.text =
                        "${trigger.countdownTitle} — Alarm $remaining sn içinde başlıyor"
                    commandExecutor.playCountdownTick()
                    remaining--
                    emergencyCountdownHandler.postDelayed(this, 1000L)
                } else {
                    emergencyCountdownActive = false
                    binding.stopCommandButton.text = "Durdur"
                    binding.commandBanner.setBackgroundColor(0xE6B91C1C.toInt())
                    binding.commandBannerText.text =
                        "${trigger.countdownTitle} — Alarm, Titreşim & SOS Aktif"
                    commandExecutor.startCriticalEmergency()
                    updateEmergencyCallButtonVisibility(true)
                    startEmergencyScreenFlash()
                    caregiverLog.record(trigger.logWord, 100)
                    updateCaregiverLogBadge()
                    if (ttsEnabled) speakTurkish(trigger.spokenAlert)
                }
            }
        }
        emergencyCountdownHandler.post(tick)
    }

    private fun cancelEmergencyCountdown() {
        emergencyCountdownActive = false
        emergencyCountdownHandler.removeCallbacksAndMessages(null)
        binding.stopCommandButton.text = "Durdur"
    }

    private fun stopEmergencyAlerts() {
        cancelEmergencyCountdown()
        commandExecutor.stopAllAlerts()
        stopEmergencyScreenFlash()
        emergencyMotionDetector.reset()
        updateEmergencyCallButtonVisibility(false)
        binding.commandBanner.visibility = View.GONE
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event?.sensor?.type != Sensor.TYPE_ACCELEROMETER) return
        if (!commandModeEnabled || emergencyCountdownActive || emergencyFlashActive) return
        val trigger = emergencyMotionDetector.processAccelSample(
            event.values[0],
            event.values[1],
            event.values[2],
            SystemClock.uptimeMillis()
        )
        if (trigger != null) {
            runOnUiThread { startEmergencyCountdown(trigger) }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
    }

    override fun onResume() {
        super.onResume()
        accelerometer?.let {
            sensorManager?.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    override fun onPause() {
        super.onPause()
        sensorManager?.unregisterListener(this)
        if (nightLightEnabled) {
            val lp = window.attributes
            lp.screenBrightness = WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
            window.attributes = lp
        }
        stopAllActiveWork()
        stopEmergencyAlerts()
        tts?.stop()
    }

    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacksAndMessages(null)
        cancelEmergencyCountdown()
        stopEmergencyScreenFlash()
        commandExecutor.release()
        tts?.stop()
        tts?.shutdown()
        lipHelper?.close()
        classifier?.close()
        cameraExecutor.shutdown()
        inferenceExecutor.shutdown()
    }
}
