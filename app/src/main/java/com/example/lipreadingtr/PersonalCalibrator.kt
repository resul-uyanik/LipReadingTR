package com.example.lipreadingtr

import android.content.Context
import java.io.File
import java.util.Locale
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * On-device Few-Shot Personalization & Custom Word Teaching engine.
 * Stores L2-normalized 64-dim lip embedding prototypes per word on disk (JSON),
 * enabling users to:
 *   1. Calibrate existing base words to their own face/speed in 2-3 repetitions.
 *   2. Teach BRAND-NEW Turkish words live on the phone without retraining on a PC!
 */
class PersonalCalibrator(private val storageFile: File) {

    constructor(context: Context) : this(File(context.filesDir, "personal_prototypes.txt"))

    companion object {
        const val EMBEDDING_DIM = 64
        const val RECOMMENDED_SHOTS = 3
        private const val TEMPERATURE = 12.0f
        private const val CUSTOM_MIN_COSINE = 0.64f
        private const val BASE_FUSION_WEIGHT = 0.45f
        private val TR_LOCALE: Locale = Locale.forLanguageTag("tr-TR")

        fun l2Normalize(vec: FloatArray): FloatArray {
            var sumSq = 0.0
            for (v in vec) sumSq += v * v
            val norm = sqrt(sumSq + 1e-12).toFloat()
            return FloatArray(vec.size) { i -> vec[i] / norm }
        }

        fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            if (a.size != b.size) return 0f
            var dot = 0f
            for (i in a.indices) dot += a[i] * b[i]
            return dot
        }
    }

    private val examplesByWord = linkedMapOf<String, MutableList<FloatArray>>()
    private val prototypes = linkedMapOf<String, FloatArray>()

    init {
        load()
    }

    @Synchronized
    fun addExample(word: String, rawEmbedding: FloatArray): Int {
        val key = word.trim().lowercase(TR_LOCALE)
        require(key.isNotEmpty()) { "Kelime boş olamaz" }
        require(rawEmbedding.size == EMBEDDING_DIM) { "Beklenen embedding boyutu $EMBEDDING_DIM" }

        val unit = l2Normalize(rawEmbedding)
        val list = examplesByWord.getOrPut(key) { mutableListOf() }
        list.add(unit)
        if (list.size > 12) {
            list.removeAt(0) // keep most recent 12 examples per word
        }
        recomputePrototype(key)
        save()
        return list.size
    }

    @Synchronized
    fun removeWord(word: String): Boolean {
        val key = word.trim().lowercase(TR_LOCALE)
        val existed = examplesByWord.remove(key) != null
        prototypes.remove(key)
        if (existed) save()
        return existed
    }

    @Synchronized
    fun clearAll() {
        examplesByWord.clear()
        prototypes.clear()
        if (storageFile.exists()) storageFile.delete()
    }

    @Synchronized
    fun wordCounts(): Map<String, Int> = examplesByWord.mapValues { it.value.size }

    @Synchronized
    fun hasPrototypes(): Boolean = prototypes.isNotEmpty()

    /**
     * Fuses base classifier probabilities with cosine similarity to user-taught prototypes.
     * Supports BOTH calibrating existing base words AND recognizing brand-new custom words!
     */
    @Synchronized
    fun fusePredictions(
        baseRanking: List<Pair<String, Float>>,
        rawEmbedding: FloatArray?
    ): List<Pair<String, Float>> {
        if (rawEmbedding == null || rawEmbedding.size != EMBEDDING_DIM || prototypes.isEmpty()) {
            return baseRanking
        }

        val emb = l2Normalize(rawEmbedding)
        val baseMap = linkedMapOf<String, Float>()
        for ((lbl, p) in baseRanking) {
            baseMap[lbl.lowercase(TR_LOCALE)] = p
        }

        // Compute cosine similarity for every user-calibrated word
        val sims = linkedMapOf<String, Float>()
        for ((word, proto) in prototypes) {
            sims[word] = cosineSimilarity(emb, proto)
        }

        // Softmax over calibrated words if multiple exist
        val maxSim = sims.values.maxOrNull() ?: 0f
        val expMap = sims.mapValues { exp(((it.value - maxSim) * TEMPERATURE).toDouble()).toFloat() }
        val expSum = expMap.values.sum().coerceAtLeast(1e-6f)
        val protoProbs = expMap.mapValues { it.value / expSum }

        // Separate custom words (not in base labels) vs calibrated base words
        val fused = linkedMapOf<String, Float>()
        for ((lbl, baseP) in baseMap) {
            val personalP = protoProbs[lbl]
            val sim = sims[lbl]
            if (personalP != null && sim != null) {
                // Gate calibration boost by actual cosine match so calibrating a single base word
                // never adds a spurious +0.45 boost when the user speaks an unrelated word.
                val simGate = ((sim - 0.55f) / 0.35f).coerceIn(0f, 1f)
                val effWeight = BASE_FUSION_WEIGHT * simGate
                fused[lbl] = (1f - effWeight) * baseP + effWeight * personalP
            } else {
                fused[lbl] = baseP
            }
        }

        // Inject brand-new custom words scaled by their cosine match strength
        for ((word, sim) in sims) {
            if (word !in baseMap && sim >= CUSTOM_MIN_COSINE) {
                // Convert strong cosine match [0.64 .. 0.96] into competitive probability mass
                val strength = ((sim - CUSTOM_MIN_COSINE) / (0.94f - CUSTOM_MIN_COSINE)).coerceIn(0f, 1f)
                val customScore = (0.25f + 1.35f * strength) * (protoProbs[word] ?: 0.5f)
                fused[word] = customScore
            }
        }

        val total = fused.values.sum().coerceAtLeast(1e-6f)
        return fused.entries
            .map { it.key to (it.value / total) }
            .sortedByDescending { it.second }
    }

    private fun recomputePrototype(key: String) {
        val list = examplesByWord[key] ?: return
        val avg = FloatArray(EMBEDDING_DIM)
        for (v in list) {
            for (i in 0 until EMBEDDING_DIM) avg[i] += v[i]
        }
        prototypes[key] = l2Normalize(avg)
    }

    private fun save() {
        try {
            val sb = StringBuilder()
            for ((word, list) in examplesByWord) {
                for (vec in list) {
                    sb.append(word).append('|')
                    for (i in vec.indices) {
                        if (i > 0) sb.append(',')
                        sb.append(String.format(Locale.US, "%.5f", vec[i]))
                    }
                    sb.append('\n')
                }
            }
            storageFile.writeText(sb.toString())
        } catch (_: Exception) {
            // Best-effort local persistence
        }
    }

    private fun load() {
        if (!storageFile.exists()) return
        try {
            storageFile.forEachLine { line ->
                val sep = line.indexOf('|')
                if (sep > 0) {
                    val word = line.substring(0, sep).trim()
                    val parts = line.substring(sep + 1).split(',')
                    if (word.isNotEmpty() && parts.size == EMBEDDING_DIM) {
                        val vec = FloatArray(EMBEDDING_DIM) { i -> parts[i].toFloat() }
                        examplesByWord.getOrPut(word) { mutableListOf() }.add(l2Normalize(vec))
                    }
                }
            }
            for (word in examplesByWord.keys) {
                recomputePrototype(word)
            }
        } catch (_: Exception) {
            examplesByWord.clear()
            prototypes.clear()
        }
    }
}
