package com.example.lipreadingtr

/**
 * Real-time Turkish Viseme (visual phoneme) analyzer powered by MediaPipe Face Blendshapes
 * and lip aperture geometry. Also detects pure smiles to prevent false live triggers.
 */
class TurkishVisemeEngine {

    enum class Viseme(val code: String, val label: String) {
        NEUTRAL("—", "Nötr"),
        BILABIAL("P/B/M", "Dudak Kapalı"),
        LABIODENTAL("F/V", "Diş-Dudak"),
        ROUNDED("O/Ö/U/Ü", "Yuvarlak"),
        OPEN("A/E", "Geniş Açık"),
        SPREAD("I/İ/S", "Yayvan")
    }

    data class Snapshot(
        val current: Viseme,
        val recentTrail: String,
        val isPureSmile: Boolean,
        val jawPct: Int,
        val puckerPct: Int,
        val pressPct: Int
    )

    private val trail = ArrayDeque<String>()
    private var lastCommitted: Viseme = Viseme.NEUTRAL
    private var candidate: Viseme = Viseme.NEUTRAL
    private var candidateStreak: Int = 0

    fun reset() {
        trail.clear()
        lastCommitted = Viseme.NEUTRAL
        candidate = Viseme.NEUTRAL
        candidateStreak = 0
    }

    fun analyze(openness: Float, bs: MouthBlendshapes): Snapshot {
        val isPureSmile = bs.smileAvg > 0.45f && bs.jawOpen < 0.14f && bs.mouthPucker < 0.15f

        val raw = when {
            bs.mouthPucker > 0.32f || bs.mouthFunnel > 0.28f -> Viseme.ROUNDED
            bs.mouthRollLower > 0.25f && bs.jawOpen < 0.25f -> Viseme.LABIODENTAL
            bs.jawOpen > 0.22f || openness > 0.19f -> Viseme.OPEN
            bs.pressAvg > 0.28f || (bs.mouthClose > 0.25f && openness < 0.03f) -> Viseme.BILABIAL
            bs.smileAvg > 0.26f && openness in 0.03f..0.18f -> Viseme.SPREAD
            else -> Viseme.NEUTRAL
        }

        if (raw == candidate) {
            candidateStreak++
        } else {
            candidate = raw
            candidateStreak = 1
        }

        if (candidateStreak >= 2 && candidate != lastCommitted) {
            lastCommitted = candidate
            if (candidate != Viseme.NEUTRAL) {
                trail.addLast(candidate.code)
                while (trail.size > 5) {
                    trail.removeFirst()
                }
            }
        }

        return Snapshot(
            current = lastCommitted,
            recentTrail = if (trail.isEmpty()) "Bekleniyor..." else trail.joinToString(" → "),
            isPureSmile = isPureSmile,
            jawPct = (bs.jawOpen * 100f).toInt().coerceIn(0, 100),
            puckerPct = (maxOf(bs.mouthPucker, bs.mouthFunnel) * 100f).toInt().coerceIn(0, 100),
            pressPct = (bs.pressAvg * 100f).toInt().coerceIn(0, 100)
        )
    }
}
