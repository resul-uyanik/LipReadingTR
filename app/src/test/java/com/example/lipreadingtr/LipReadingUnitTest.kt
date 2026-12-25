package com.example.lipreadingtr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class LipReadingUnitTest {

    private fun makeLipResult(scale: Float = 100f, shiftX: Float = 0.5f, shiftY: Float = 0.5f): LipResult {
        val pts = List(40) { i ->
            val angle = (i % 20) * (2.0 * Math.PI / 20.0)
            val rx = if (i < 20) 0.5f else 0.35f
            val ry = if (i < 20) 0.2f else 0.1f
            val x = shiftX + (rx * kotlin.math.cos(angle).toFloat()) * (scale / 1000f)
            val y = shiftY + (ry * kotlin.math.sin(angle).toFloat()) * (scale / 1000f)
            x to y
        }
        return LipResult(points = pts, openness = 0.1f, imageWidth = 1000, imageHeight = 1000)
    }

    @Test
    fun normalize_isScaleAndTranslationInvariant() {
        val r1 = makeLipResult(scale = 100f, shiftX = 0.3f, shiftY = 0.4f)
        val r2 = makeLipResult(scale = 240f, shiftX = 0.7f, shiftY = 0.6f)

        val n1 = DataRecorder.normalize(r1)
        val n2 = DataRecorder.normalize(r2)

        assertEquals(80, n1.size)
        for (i in n1.indices) {
            assertTrue("Mismatch at $i: ${n1[i]} vs ${n2[i]}", abs(n1[i] - n2[i]) < 1e-3f)
        }
    }

    @Test
    fun resampleByTimestamps_normalizesUnevenFps() {
        // Uneven timestamps from 0ms to 1000ms where value == t / 1000f
        val timed = listOf(
            0L to FloatArray(80) { 0.0f },
            100L to FloatArray(80) { 0.1f },
            500L to FloatArray(80) { 0.5f },
            1000L to FloatArray(80) { 1.0f }
        )
        val resampled = DataRecorder.resampleByTimestamps(timed, 11)
        assertEquals(11, resampled.size)
        assertEquals(0.0f, resampled[0][0], 1e-4f)
        assertEquals(0.5f, resampled[5][0], 1e-4f)
        assertEquals(1.0f, resampled[10][0], 1e-4f)
    }

    @Test
    fun activityDetector_detectsUtteranceAndSuppressesSmile() {
        val detector = LipActivityDetector()
        val rest = FloatArray(80) { 0f }
        var t = 1000L

        // Pure smile frames must NOT trigger utterance
        val smileBs = MouthBlendshapes(mouthSmileLeft = 0.7f, mouthSmileRight = 0.7f, jawOpen = 0.04f)
        repeat(10) {
            val u = detector.processFrame(rest, 0.03f, t, smileBs, isPureSmile = true)
            assertEquals(LipActivityDetector.State.WAITING, u.state)
            assertNull(u.completedUtterance)
            t += 50L
        }

        // Active speaking motion over ~550ms
        var captured: List<FloatArray>? = null
        val speakBs = MouthBlendshapes(jawOpen = 0.38f, mouthFunnel = 0.25f)
        for (k in 0 until 12) {
            val active = FloatArray(80) { idx ->
                if (idx % 2 == 1) kotlin.math.sin(k * 0.7).toFloat() * 0.12f else 0f
            }
            val u = detector.processFrame(active, 0.24f, t, speakBs, isPureSmile = false)
            if (u.completedUtterance != null) captured = u.completedUtterance
            t += 50L
        }

        // Trailing silence > 260ms (including EMA settle)
        for (k in 0 until 12) {
            val u = detector.processFrame(rest, 0.02f, t, MouthBlendshapes(), isPureSmile = false)
            if (u.completedUtterance != null) captured = u.completedUtterance
            t += 50L
        }

        assertNotNull("Expected completed utterance after speech + silence", captured)
        assertEquals(DataRecorder.FRAMES, captured!!.size)
    }

    @Test
    fun visemeEngine_detectsTurkishArticulatorsAndSmile() {
        val engine = TurkishVisemeEngine()
        val roundBs = MouthBlendshapes(mouthPucker = 0.65f)
        engine.analyze(0.08f, roundBs)
        val snapRound = engine.analyze(0.08f, roundBs)
        assertEquals(TurkishVisemeEngine.Viseme.ROUNDED, snapRound.current)
        assertFalse(snapRound.isPureSmile)

        val smileBs = MouthBlendshapes(mouthSmileLeft = 0.75f, mouthSmileRight = 0.72f, jawOpen = 0.05f)
        val snapSmile = engine.analyze(0.04f, smileBs)
        assertTrue(snapSmile.isPureSmile)
    }

    @Test
    fun personalCalibrator_learnsNewCustomWordAndPersists() {
        val tmpFile = File.createTempFile("personal_proto_test", ".json")
        tmpFile.delete()
        try {
            val cal = PersonalCalibrator(tmpFile)
            val kahveVec = FloatArray(PersonalCalibrator.EMBEDDING_DIM) { if (it == 3) 1f else 0.02f }
            val okulVec = FloatArray(PersonalCalibrator.EMBEDDING_DIM) { if (it == 17) 1f else 0.02f }

            assertEquals(1, cal.addExample("kahve", kahveVec))
            assertEquals(2, cal.addExample("kahve", kahveVec))
            assertEquals(1, cal.addExample("okul", okulVec))

            // Reload from disk to verify persistence
            val reloaded = PersonalCalibrator(tmpFile)
            assertEquals(2, reloaded.wordCounts()["kahve"])
            assertEquals(1, reloaded.wordCounts()["okul"])

            // Fuse base ranking with an embedding matching "kahve"
            val baseRanking = listOf("evet" to 0.35f, "su" to 0.25f, "tamam" to 0.20f, "hayır" to 0.10f, "merhaba" to 0.10f)
            val fused = reloaded.fusePredictions(baseRanking, kahveVec)
            assertEquals("kahve", fused[0].first)

            // Unrelated base word embedding must NOT be hijacked by taught custom words
            val unrelatedVec = FloatArray(PersonalCalibrator.EMBEDDING_DIM) { if (it == 42) 1f else 0f }
            val baseWin = listOf("su" to 0.88f, "evet" to 0.05f, "tamam" to 0.03f, "hayır" to 0.02f, "merhaba" to 0.02f)
            val fusedBase = reloaded.fusePredictions(baseWin, unrelatedVec)
            assertEquals("su", fusedBase[0].first)
        } finally {
            tmpFile.delete()
        }
    }

    @Test
    fun personalCalibrator_handlesTurkishUppercaseProperly() {
        val tmpFile = File.createTempFile("personal_tr_test", ".txt")
        tmpFile.delete()
        try {
            val cal = PersonalCalibrator(tmpFile)
            val v = FloatArray(PersonalCalibrator.EMBEDDING_DIM) { if (it == 5) 1f else 0f }
            cal.addExample("YARDIM", v)
            assertTrue(cal.wordCounts().containsKey("yardım"))
            assertFalse(cal.wordCounts().containsKey("yardim"))
        } finally {
            tmpFile.delete()
        }
    }

    @Test
    fun mouthBlendshapes_computesAveragesAndArrayDimension() {
        val bs = MouthBlendshapes.fromMap(
            mapOf(
                "jawOpen" to 0.42f,
                "mouthSmileLeft" to 0.6f,
                "mouthSmileRight" to 0.8f,
                "mouthPressLeft" to 0.2f,
                "mouthPressRight" to 0.4f
            )
        )
        assertEquals(MouthBlendshapes.DIM, bs.toFloatArray().size)
        assertEquals(0.42f, bs.jawOpen, 1e-4f)
        assertEquals(0.7f, bs.smileAvg, 1e-4f)
        assertEquals(0.3f, bs.pressAvg, 1e-4f)
    }

    @Test
    fun caregiverLog_persistsEntriesAndPriorities() {
        val tmpFile = File.createTempFile("caregiver_log_test", ".txt")
        tmpFile.delete()
        try {
            val log = CaregiverLog(tmpFile)
            log.record("su", 95, 1_700_000_000_000L)
            log.record("ağrı", 91, 1_700_000_060_000L)
            log.record("yardım", 98, 1_700_000_120_000L)

            assertEquals(3, log.count())
            val entries = log.getEntries()
            assertEquals("yardım", entries[0].word)
            assertEquals(CaregiverLog.Priority.CRITICAL, entries[0].priority)
            assertEquals("ağrı", entries[1].word)
            assertEquals(CaregiverLog.Priority.URGENT, entries[1].priority)

            val reloaded = CaregiverLog(tmpFile)
            assertEquals(3, reloaded.count())
            assertTrue(reloaded.formatForDisplay().contains("YARDIM"))
            assertTrue(reloaded.formatForDisplay().contains("AĞRI"))

            reloaded.clear()
            assertEquals(0, reloaded.count())
        } finally {
            tmpFile.delete()
        }
    }

    @Test
    fun personalCalibrator_singleCalibratedBaseWordDoesNotHijackUnrelatedWord() {
        val tmpFile = File.createTempFile("personal_single_base_test", ".txt")
        tmpFile.delete()
        try {
            val cal = PersonalCalibrator(tmpFile)
            val yardimVec = FloatArray(PersonalCalibrator.EMBEDDING_DIM) { if (it == 1) 1f else 0f }
            cal.addExample("yardım", yardimVec)

            // User speaks "su" (orthogonal embedding): "yardım" must NOT get a false boost
            val suVec = FloatArray(PersonalCalibrator.EMBEDDING_DIM) { if (it == 9) 1f else 0f }
            val baseRanking = listOf("su" to 0.72f, "evet" to 0.15f, "yardım" to 0.05f, "tamam" to 0.08f)
            val fused = cal.fusePredictions(baseRanking, suVec)
            assertEquals("su", fused[0].first)
            val yardimScore = fused.first { it.first == "yardım" }.second
            assertTrue("Expected yardım score to remain low (<0.10), was $yardimScore", yardimScore < 0.10f)
        } finally {
            tmpFile.delete()
        }
    }

    @Test
    fun emergencyMotion_triggersOnThreeRapidShakes() {
        val det = EmergencyMotionDetector()
        assertNull(det.processAccelSample(0f, 9.8f, 0f, 100L))
        assertNull(det.processAccelSample(26f, 0f, 0f, 300L))
        assertNull(det.processAccelSample(-26f, 0f, 0f, 600L))
        val trig = det.processAccelSample(27f, 0f, 0f, 900L)
        assertEquals(EmergencyMotionDetector.Trigger.SHAKE, trig)
    }

    @Test
    fun emergencyMotion_triggersOnFreeFallAndImpact() {
        val det = EmergencyMotionDetector()
        assertNull(det.processAccelSample(0.2f, 0.2f, 0.2f, 1000L))
        val trig = det.processAccelSample(0f, 30f, 0f, 1250L)
        assertEquals(EmergencyMotionDetector.Trigger.FALL, trig)
    }

    @Test
    fun emergencyMotion_triggersOnSustainedTremorAndIgnoresSlowPan() {
        val det = EmergencyMotionDetector()
        var t = 100L
        var panTrigger: EmergencyMotionDetector.Trigger? = null
        for (i in 0 until 25) {
            panTrigger = det.processFaceCenter(100f + i * 3f, 200f, 50f, t)
            t += 60L
        }
        assertNull(panTrigger)

        det.reset()
        t = 1000L
        var tremorTrigger: EmergencyMotionDetector.Trigger? = null
        for (i in 0 until 20) {
            val offset = if (i % 2 == 0) 6f else -6f
            val res = det.processFaceCenter(200f + offset, 200f, 50f, t)
            if (res != null) tremorTrigger = res
            t += 70L
        }
        assertEquals(EmergencyMotionDetector.Trigger.TREMOR, tremorTrigger)
    }

    @Test
    fun blinkDetector_detectsDoubleYesAndTripleEmergencyAndIgnoresFastBlink() {
        val det = BlinkCommandDetector()
        assertNull(det.processBlink(0.85f, 0.85f, 100L))
        assertNull(det.processBlink(0.10f, 0.10f, 200L))
        assertNull(det.processBlink(0.10f, 0.10f, 1500L))

        assertNull(det.processBlink(0.80f, 0.80f, 2000L))
        assertNull(det.processBlink(0.10f, 0.10f, 2350L))
        assertNull(det.processBlink(0.80f, 0.80f, 2700L))
        assertNull(det.processBlink(0.10f, 0.10f, 3050L))
        assertEquals(BlinkCommandDetector.Action.YES, det.processBlink(0.10f, 0.10f, 4200L))

        assertNull(det.processBlink(0.85f, 0.85f, 8000L))
        assertNull(det.processBlink(0.10f, 0.10f, 8350L))
        assertNull(det.processBlink(0.85f, 0.85f, 8700L))
        assertNull(det.processBlink(0.10f, 0.10f, 9050L))
        assertNull(det.processBlink(0.85f, 0.85f, 9400L))
        assertEquals(BlinkCommandDetector.Action.EMERGENCY, det.processBlink(0.10f, 0.10f, 9750L))
    }

    @Test
    fun caregiverLog_formatsShiftReportAndSeverePainPriority() {
        val tmpFile = File.createTempFile("caregiver_shift_test", ".txt")
        tmpFile.delete()
        try {
            val log = CaregiverLog(tmpFile)
            log.record("su", 95, 1_700_000_000_000L)
            log.record("su", 97, 1_700_000_060_000L)
            log.record("ağrı (göğüs · şiddetli)", 100, 1_700_000_120_000L)

            assertEquals(CaregiverLog.Priority.CRITICAL, log.getEntries()[0].priority)
            val report = log.formatShiftReport()
            assertTrue(report.contains("Toplam Talep: 3"))
            assertTrue(report.contains("SU: 2x"))
            assertTrue(report.contains("AĞRI: 1x"))
        } finally {
            tmpFile.delete()
        }
    }
}
