package com.example.lipreadingtr

import android.content.Context
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale


class CaregiverLog(private val logFile: File) {

    enum class Priority { NORMAL, URGENT, CRITICAL }

    data class Entry(
        val timeLabel: String,
        val word: String,
        val confidencePct: Int,
        val priority: Priority
    )

    companion object {
        private const val FILE_NAME = "caregiver_log.txt"
        private const val MAX_ENTRIES = 60

        private val CRITICAL_WORDS = setOf(
            "yardım", "yardim", "nefes",
            "acil sarsıntı", "acil düşme", "ani titreme"
        )
        private val URGENT_WORDS = setOf("ağrı", "agri", "doktor", "ilaç", "ilac", "su")

        fun priorityFor(word: String): Priority {
            val w = word.trim().lowercase(Locale.forLanguageTag("tr-TR"))
            return when {
                w in CRITICAL_WORDS || w.contains("şiddetli") -> Priority.CRITICAL
                w in URGENT_WORDS || w.startsWith("ağrı") -> Priority.URGENT
                else -> Priority.NORMAL
            }
        }
    }

    constructor(context: Context) : this(File(context.filesDir, FILE_NAME))

    private val entries = mutableListOf<Entry>()

    init {
        load()
    }

    @Synchronized
    fun record(
        word: String,
        confidencePct: Int,
        timestampMs: Long = System.currentTimeMillis()
    ): Entry {
        val cleanWord = word.trim().lowercase(Locale.forLanguageTag("tr-TR"))
        val timeFmt = SimpleDateFormat("HH:mm", Locale.forLanguageTag("tr-TR"))
        val entry = Entry(
            timeLabel = timeFmt.format(Date(timestampMs)),
            word = cleanWord,
            confidencePct = confidencePct.coerceIn(0, 100),
            priority = priorityFor(cleanWord)
        )
        entries.add(0, entry)
        while (entries.size > MAX_ENTRIES) {
            entries.removeAt(entries.lastIndex)
        }
        save()
        return entry
    }

    @Synchronized
    fun getEntries(): List<Entry> = entries.toList()

    @Synchronized
    fun count(): Int = entries.size

    @Synchronized
    fun formatForDisplay(): String {
        if (entries.isEmpty()) {
            return "Henüz kaydedilmiş hasta talebi yok.\n\nCanlı veya Tekli modda okunan kelimeler burada saatleriyle listelenir."
        }
        val tr = Locale.forLanguageTag("tr-TR")
        return entries.joinToString("\n") { e ->
            val icon = when (e.priority) {
                Priority.CRITICAL -> "🚨"
                Priority.URGENT -> "⚠️"
                Priority.NORMAL -> "•"
            }
            "$icon ${e.timeLabel}  ·  ${e.word.uppercase(tr)}  (%${e.confidencePct})"
        }
    }

    @Synchronized
    fun formatForSpeech(): String {
        if (entries.isEmpty()) return "Henüz kayıtlı talep yok"
        val recent = entries.take(5)
        return "Son talepler: " + recent.joinToString(", ") { "${it.timeLabel} ${it.word}" }
    }

    @Synchronized
    fun formatShiftReport(): String {
        if (entries.isEmpty()) {
            return "LipReading TR — Refakatçi Raporu\nHenüz kayıtlı hasta talebi yok."
        }
        val tr = Locale.forLanguageTag("tr-TR")
        val counts = linkedMapOf<String, Int>()
        for (e in entries) {
            val key = e.word.substringBefore(" (").uppercase(tr)
            counts[key] = (counts[key] ?: 0) + 1
        }
        val summary = counts.entries
            .sortedByDescending { it.value }
            .joinToString(" · ") { "${it.key}: ${it.value}x" }
        return buildString {
            appendLine("LipReading TR — Refakatçi Vardiya Raporu")
            appendLine("Toplam Talep: ${entries.size}")
            appendLine("Özet: $summary")
            appendLine()
            append(formatForDisplay())
        }
    }

    @Synchronized
    fun clear() {
        entries.clear()
        if (logFile.exists()) logFile.delete()
    }

    private fun save() {
        try {
            logFile.parentFile?.mkdirs()
            val text = entries.joinToString("\n") { e ->
                "${e.timeLabel}\t${e.word}\t${e.confidencePct}\t${e.priority.name}"
            }
            logFile.writeText(text)
        } catch (_: Exception) {
            // Keep in-memory log even if disk write fails
        }
    }

    private fun load() {
        if (!logFile.exists()) return
        try {
            entries.clear()
            for (line in logFile.readLines()) {
                val parts = line.split('\t')
                if (parts.size < 4) continue
                val pct = parts[2].toIntOrNull() ?: continue
                val prio = runCatching { Priority.valueOf(parts[3]) }.getOrDefault(Priority.NORMAL)
                entries.add(Entry(parts[0], parts[1], pct, prio))
                if (entries.size >= MAX_ENTRIES) break
            }
        } catch (_: Exception) {
            entries.clear()
        }
    }
}
