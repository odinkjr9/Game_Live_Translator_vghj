package com.falah.gametranslator

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AutomaticGainControl
import android.media.audiofx.NoiseSuppressor
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.sqrt

class MicStandbyRecognizer(
    private val context: Context,
    private val onStatusChanged: (statusText: String) -> Unit,
    private val onMicLevelChanged: (levelBars: Int) -> Unit,
    private val onPartialStream: (srcText: String, dstText: String, dirLabel: String) -> Unit,
    private val onTranslated: (srcText: String, dstText: String, dirLabel: String, latencyMs: Long) -> Unit
) {
    companion object {
        private const val SAMPLE_RATE = 16000
        private const val CHUNK_SAMPLES = 320 // 20ms
        private const val PARTIAL_TRANSLATE_INTERVAL_MS = 120L
        private const val SHORT_PHRASE_PAUSE_MS = 560L
        private const val NORMAL_CLAUSE_PAUSE_MS = 440L
        private const val MIN_UTTERANCE_HOLD_MS = 350L
        private const val MAX_UTTERANCE_DURATION_MS = 4200L
        private val NOISE_TOKENS = setOf(
            "uh", "um", "ah", "eh", "oh", "hmm", "e", "a", "the", "yang", "di", "ke", "ya", "nih"
        )
    }

    val isEnabled = AtomicBoolean(true)

    @Volatile
    var directionMode: String = "ID→EN"

    private val running = AtomicBoolean(false)
    private val generation = AtomicInteger(0)
    private val mainHandler = Handler(Looper.getMainLooper())

    private val partialExecutor = LatestOnlyExecutor()
    private val finalExecutor = Executors.newCachedThreadPool { r ->
        Thread(r, "MicFinalTranslate").apply { isDaemon = true }
    }

    private var micThread: Thread? = null
    private var voskEnModel: Model? = null
    private var androidSpeechRecognizer: SpeechRecognizer? = null

    fun setMicEnabled(enabled: Boolean) {
        isEnabled.set(enabled)
        if (!enabled) {
            onMicLevelChanged(0)
            onStatusChanged("Mic OFF")
            mainHandler.post { destroyAndroidSpeechRecognizer() }
        } else if (running.get()) {
            onStatusChanged("⚡ STANDBY")
            if (directionMode == "ID→EN") {
                val gen = generation.get()
                mainHandler.post { startAndroidIndonesianLoop(gen) }
            }
        }
    }

    fun setDirection(newMode: String) {
        if (directionMode == newMode) return
        directionMode = newMode
        if (running.get() && isEnabled.get()) {
            restart()
        }
    }

    fun start() {
        running.set(true)
        val gen = generation.incrementAndGet()
        if (directionMode == "ID→EN") {
            mainHandler.post { startAndroidIndonesianLoop(gen) }
        } else {
            micThread = Thread({ runConcurrentEnVoskLoop(gen) }, "VoskMicLoop-$gen").apply {
                priority = Thread.NORM_PRIORITY + 1
                isDaemon = true
                start()
            }
        }
    }

    fun restart() {
        stop()
        Thread.sleep(60)
        start()
    }

    fun stop() {
        running.set(false)
        generation.incrementAndGet()
        micThread?.interrupt()
        mainHandler.post { destroyAndroidSpeechRecognizer() }
        onMicLevelChanged(0)
    }

    fun releaseResources() {
        stop()
        try {
            micThread?.join(250L)
        } catch (_: InterruptedException) {
        }
        micThread = null
        try {
            voskEnModel?.close()
        } catch (_: Exception) {
        }
        voskEnModel = null
        partialExecutor.shutdown()
        finalExecutor.shutdownNow()
    }

    private fun destroyAndroidSpeechRecognizer() {
        try {
            androidSpeechRecognizer?.cancel()
            androidSpeechRecognizer?.destroy()
        } catch (_: Exception) {
        }
        androidSpeechRecognizer = null
    }

    private fun startAndroidIndonesianLoop(gen: Int) {
        if (!running.get() || gen != generation.get() || directionMode != "ID→EN") return
        if (!isEnabled.get()) return

        destroyAndroidSpeechRecognizer()

        if (!SpeechRecognizer.isRecognitionAvailable(context)) {
            onStatusChanged("Mic ID N/A")
            return
        }

        var lastPartialSrc = ""
        var lastPartialDst = ""
        var lastPartialTranslateMs = 0L
        var lastCommittedSrc = ""
        var lastCommittedMs = 0L
        var lastLevelBars = 0
        var utteranceStartMs = System.currentTimeMillis()

        val sr = SpeechRecognizer.createSpeechRecognizer(context)
        androidSpeechRecognizer = sr

        sr.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                if (gen == generation.get() && isEnabled.get()) {
                    utteranceStartMs = System.currentTimeMillis()
                    onStatusChanged("⚡ STANDBY")
                }
            }

            override fun onBeginningOfSpeech() {
                utteranceStartMs = System.currentTimeMillis()
            }

            override fun onRmsChanged(rmsdB: Float) {
                if (gen != generation.get() || !isEnabled.get()) return
                val bars = when {
                    rmsdB >= 8.5f -> 3
                    rmsdB >= 5.0f -> 2
                    rmsdB >= 2.0f -> 1
                    else -> 0
                }
                if (bars != lastLevelBars) {
                    lastLevelBars = bars
                    onMicLevelChanged(bars)
                }
            }

            override fun onBufferReceived(buffer: ByteArray?) {}

            override fun onEndOfSpeech() {
                onMicLevelChanged(0)
            }

            override fun onError(error: Int) {
                onMicLevelChanged(0)
                if (!running.get() || gen != generation.get() || directionMode != "ID→EN" || !isEnabled.get()) {
                    return
                }
                val delayMs = when (error) {
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> 450L
                    SpeechRecognizer.ERROR_NO_MATCH,
                    SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> 120L
                    SpeechRecognizer.ERROR_NETWORK,
                    SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> 900L
                    else -> 350L
                }
                mainHandler.postDelayed({
                    if (running.get() && gen == generation.get() && directionMode == "ID→EN" && isEnabled.get()) {
                        startAndroidIndonesianLoop(gen)
                    }
                }, delayMs)
            }

            override fun onResults(results: Bundle?) {
                onMicLevelChanged(0)
                if (!running.get() || gen != generation.get() || directionMode != "ID→EN") return

                val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                val spoken = matches?.firstOrNull()?.trim().orEmpty()
                val now = System.currentTimeMillis()

                if (isValidUtterance(spoken, isFinalCommit = true) && isEnabled.get()) {
                    val isDup = spoken.equals(lastCommittedSrc, ignoreCase = true) && (now - lastCommittedMs < 1800L)
                    if (!isDup) {
                        lastCommittedSrc = spoken
                        lastCommittedMs = now
                        val cachedDst = if (
                            spoken.equals(lastPartialSrc, ignoreCase = true) &&
                            lastPartialDst.isNotEmpty()
                        ) {
                            lastPartialDst
                        } else {
                            null
                        }
                        translateAndEmitFinal(gen, spoken, isEnToId = false, dirLabel = "ID → EN", cachedDst, utteranceStartMs)
                    }
                }

                lastPartialSrc = ""
                lastPartialDst = ""

                if (running.get() && gen == generation.get() && directionMode == "ID→EN" && isEnabled.get()) {
                    mainHandler.postDelayed({
                        startAndroidIndonesianLoop(gen)
                    }, 90L)
                }
            }

            override fun onPartialResults(partialResults: Bundle?) {
                if (!running.get() || gen != generation.get() || directionMode != "ID→EN" || !isEnabled.get()) return
                val matches = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                val partial = matches?.firstOrNull()?.trim().orEmpty()
                if (!isValidUtterance(partial, isFinalCommit = false)) return
                if (partial == lastPartialSrc) return

                lastPartialSrc = partial
                val now = System.currentTimeMillis()
                val instantHit = QuickPhraseCache.getIdToEn(partial)
                if (instantHit != null) {
                    lastPartialDst = instantHit
                    onPartialStream(partial, instantHit, "ID → EN")
                } else if (now - lastPartialTranslateMs >= PARTIAL_TRANSLATE_INTERVAL_MS) {
                    lastPartialTranslateMs = now
                    val snapshot = partial
                    onPartialStream(snapshot, lastPartialDst.ifEmpty { "..." }, "ID → EN")
                    partialExecutor.submitLatest {
                        val liveDst = TranslationHelper.translateIdToEn(snapshot)
                        if (gen == generation.get() && isEnabled.get() && lastPartialSrc.isNotEmpty()) {
                            lastPartialDst = liveDst
                            onPartialStream(snapshot, liveDst, "ID → EN")
                        }
                    }
                }
            }

            override fun onEvent(eventType: Int, params: Bundle?) {}
        })

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "id-ID")
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "id-ID")
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, context.packageName)
        }

        try {
            sr.startListening(intent)
        } catch (_: Exception) {
            onStatusChanged("Mic ID Err")
        }
    }

    private fun isValidUtterance(text: String, isFinalCommit: Boolean = false): Boolean {
        val clean = text.trim().lowercase()
        if (clean.length < 2) return false
        val tokens = clean.split(Regex("\\s+")).filter { it.isNotBlank() }
        if (tokens.isEmpty()) return false
        if (tokens.all { NOISE_TOKENS.contains(it) }) return false
        if (isFinalCommit && tokens.size == 1 && clean.length < 3) return false
        return true
    }

    @SuppressLint("MissingPermission")
    private fun createConcurrentAudioRecord(bufferSize: Int): AudioRecord? {
        val sources = intArrayOf(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC
        )
        val audioFormat = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(SAMPLE_RATE)
            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
            .build()

        for (src in sources) {
            try {
                val rec = AudioRecord.Builder()
                    .setAudioSource(src)
                    .setAudioFormat(audioFormat)
                    .setBufferSizeInBytes(bufferSize)
                    .build()
                if (rec.state == AudioRecord.STATE_INITIALIZED) {
                    return rec
                }
                rec.release()
            } catch (_: Exception) {
            }
        }
        return null
    }

    @SuppressLint("MissingPermission")
    private fun runConcurrentEnVoskLoop(gen: Int) {
        val dirLabel = "EN → ID"

        if (!VoskModelManager.isEnglishModelReady(context)) {
            onStatusChanged("Siapkan Mic EN...")
            val ok = VoskModelManager.ensureEnglishModelReady(context) { pct, _ ->
                if (gen == generation.get()) onStatusChanged("Mic EN $pct%")
            }
            if (!ok || !running.get() || gen != generation.get()) {
                onStatusChanged("Model Mic Err")
                return
            }
        }

        val model: Model = try {
            voskEnModel ?: Model(VoskModelManager.getEnglishModelDir(context).absolutePath).also { voskEnModel = it }
        } catch (_: Exception) {
            onStatusChanged("Init Mic Err")
            return
        }

        var recognizer: Recognizer? = null
        var recorder: AudioRecord? = null
        var aec: AcousticEchoCanceler? = null
        var ns: NoiseSuppressor? = null
        var agc: AutomaticGainControl? = null

        try {
            recognizer = Recognizer(model, SAMPLE_RATE.toFloat()).apply {
                setMaxAlternatives(0)
                setWords(false)
            }

            val minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            val bufferSize = maxOf(minBuf, CHUNK_SAMPLES * 8)

            recorder = createConcurrentAudioRecord(bufferSize)
            if (recorder == null) {
                onStatusChanged("Mic Busy")
                return
            }

            val sessionId = recorder.audioSessionId
            try {
                if (AcousticEchoCanceler.isAvailable()) {
                    aec = AcousticEchoCanceler.create(sessionId)?.apply { enabled = true }
                }
            } catch (_: Exception) {
            }
            try {
                if (NoiseSuppressor.isAvailable()) {
                    ns = NoiseSuppressor.create(sessionId)?.apply { enabled = true }
                }
            } catch (_: Exception) {
            }
            try {
                if (AutomaticGainControl.isAvailable()) {
                    agc = AutomaticGainControl.create(sessionId)?.apply { enabled = true }
                }
            } catch (_: Exception) {
            }

            recorder.startRecording()
            onStatusChanged("⚡ STANDBY")

            val shortBuf = ShortArray(CHUNK_SAMPLES)
            val byteBuf = ByteBuffer.allocate(CHUNK_SAMPLES * 2).order(ByteOrder.LITTLE_ENDIAN)
            var speechStartMs = 0L
            var lastPartialText = ""
            var lastTranslatedPartialSrc = ""
            var lastPartialDst = ""
            var lastPartialChangeMs = 0L
            var lastPartialTranslateMs = 0L
            var lastLevelBars = 0
            var lastCommittedSrc = ""
            var lastCommittedMs = 0L
            var zeroReadStreak = 0

            while (running.get() && gen == generation.get()) {
                if (!isEnabled.get()) {
                    Thread.sleep(60)
                    continue
                }

                val read = recorder?.read(shortBuf, 0, CHUNK_SAMPLES) ?: -1
                if (read <= 0) {
                    zeroReadStreak++
                    if (zeroReadStreak >= 40) {
                        zeroReadStreak = 0
                        try {
                            recorder?.stop()
                            recorder?.release()
                        } catch (_: Exception) {
                        }
                        Thread.sleep(120)
                        recorder = createConcurrentAudioRecord(bufferSize)
                        recorder?.startRecording()
                    } else {
                        Thread.sleep(8)
                    }
                    continue
                }
                zeroReadStreak = 0

                val now = System.currentTimeMillis()
                var sumSq = 0.0
                byteBuf.clear()
                for (i in 0 until read) {
                    val s = shortBuf[i]
                    sumSq += s.toDouble() * s.toDouble()
                    byteBuf.putShort(s)
                }
                val rms = sqrt(sumSq / read)
                val isVoiceActive = rms >= 240.0

                val bars = when {
                    rms >= 2600.0 -> 3
                    rms >= 1100.0 -> 2
                    rms >= 320.0 -> 1
                    else -> 0
                }
                if (bars != lastLevelBars) {
                    lastLevelBars = bars
                    onMicLevelChanged(bars)
                }

                val pcmBytes = byteBuf.array()
                val isFinal = recognizer.acceptWaveForm(pcmBytes, read * 2)

                if (isFinal) {
                    val rawSpoken = extractVoskText(recognizer.result, "text")
                    val finalSpoken = TranslationHelper.repairGameAsrErrors(rawSpoken)
                    val startMs = if (speechStartMs > 0L) speechStartMs else now
                    val cachedDst = if (
                        finalSpoken.equals(lastTranslatedPartialSrc, ignoreCase = true) &&
                        lastPartialDst.isNotEmpty()
                    ) {
                        lastPartialDst
                    } else {
                        null
                    }
                    speechStartMs = 0L
                    lastPartialText = ""
                    lastTranslatedPartialSrc = ""
                    lastPartialDst = ""

                    val isDup = (finalSpoken.equals(lastCommittedSrc, ignoreCase = true) && (now - lastCommittedMs < 1800L))
                    if (isValidUtterance(finalSpoken, isFinalCommit = true) && !isDup && isEnabled.get()) {
                        lastCommittedSrc = finalSpoken
                        lastCommittedMs = now
                        translateAndEmitFinal(gen, finalSpoken, isEnToId = true, dirLabel = dirLabel, cachedDst, startMs)
                    }
                } else {
                    val rawPartial = extractVoskText(recognizer.partialResult, "partial")
                    val partial = TranslationHelper.repairGameAsrErrors(rawPartial)

                    if (isValidUtterance(partial, isFinalCommit = false)) {
                        if (speechStartMs == 0L) {
                            speechStartMs = now
                        }
                        val wordCount = partial.split(Regex("\\s+")).size
                        val utteranceElapsed = now - speechStartMs
                        val requiredPauseMs = if (wordCount <= 2) SHORT_PHRASE_PAUSE_MS else NORMAL_CLAUSE_PAUSE_MS

                        if (utteranceElapsed >= MAX_UTTERANCE_DURATION_MS) {
                            val cappedText = partial
                            val cachedDst = if (
                                cappedText.equals(lastTranslatedPartialSrc, ignoreCase = true) &&
                                lastPartialDst.isNotEmpty()
                            ) {
                                lastPartialDst
                            } else {
                                null
                            }
                            recognizer.reset()
                            val startMs = speechStartMs
                            speechStartMs = 0L
                            lastPartialText = ""
                            lastTranslatedPartialSrc = ""
                            lastPartialDst = ""

                            val isDup = (cappedText.equals(lastCommittedSrc, ignoreCase = true) && (now - lastCommittedMs < 1800L))
                            if (isValidUtterance(cappedText, isFinalCommit = true) && !isDup && isEnabled.get()) {
                                lastCommittedSrc = cappedText
                                lastCommittedMs = now
                                translateAndEmitFinal(gen, cappedText, isEnToId = true, dirLabel = dirLabel, cachedDst, startMs)
                            }
                            continue
                        }

                        if (partial != lastPartialText) {
                            lastPartialText = partial
                            lastPartialChangeMs = now

                            val instantHit = QuickPhraseCache.getEnToId(partial)
                            if (instantHit != null) {
                                lastTranslatedPartialSrc = partial
                                lastPartialDst = instantHit
                                onPartialStream(partial, instantHit, dirLabel)
                            } else if (now - lastPartialTranslateMs >= PARTIAL_TRANSLATE_INTERVAL_MS) {
                                lastPartialTranslateMs = now
                                val snapshot = partial
                                onPartialStream(snapshot, lastPartialDst.ifEmpty { "..." }, dirLabel)
                                partialExecutor.submitLatest {
                                    val liveDst = TranslationHelper.translateEnToId(snapshot)
                                    if (gen == generation.get() && isEnabled.get() && lastPartialText.isNotEmpty()) {
                                        lastTranslatedPartialSrc = snapshot
                                        lastPartialDst = liveDst
                                        onPartialStream(snapshot, liveDst, dirLabel)
                                    }
                                }
                            }
                        } else if (
                            !isVoiceActive &&
                            (utteranceElapsed >= MIN_UTTERANCE_HOLD_MS) &&
                            (now - lastPartialChangeMs >= requiredPauseMs)
                        ) {
                            val forcedFinal = lastPartialText
                            val cachedDst = if (
                                forcedFinal.equals(lastTranslatedPartialSrc, ignoreCase = true) &&
                                lastPartialDst.isNotEmpty()
                            ) {
                                lastPartialDst
                            } else {
                                null
                            }
                            recognizer.reset()
                            val startMs = if (speechStartMs > 0L) speechStartMs else now
                            speechStartMs = 0L
                            lastPartialText = ""
                            lastTranslatedPartialSrc = ""
                            lastPartialDst = ""

                            val isDup = (forcedFinal.equals(lastCommittedSrc, ignoreCase = true) && (now - lastCommittedMs < 1800L))
                            if (isValidUtterance(forcedFinal, isFinalCommit = true) && !isDup && isEnabled.get()) {
                                lastCommittedSrc = forcedFinal
                                lastCommittedMs = now
                                translateAndEmitFinal(gen, forcedFinal, isEnToId = true, dirLabel = dirLabel, cachedDst, startMs)
                            }
                        }
                    } else if (speechStartMs > 0L && (now - speechStartMs > 1800L) && !isVoiceActive) {
                        recognizer.reset()
                        speechStartMs = 0L
                        lastPartialText = ""
                        lastTranslatedPartialSrc = ""
                        lastPartialDst = ""
                    }
                }
            }
        } catch (_: InterruptedException) {
        } catch (_: Exception) {
            if (gen == generation.get()) {
                onStatusChanged("Mic Err")
            }
        } finally {
            try {
                aec?.release()
            } catch (_: Exception) {
            }
            try {
                ns?.release()
            } catch (_: Exception) {
            }
            try {
                agc?.release()
            } catch (_: Exception) {
            }
            try {
                recorder?.stop()
                recorder?.release()
            } catch (_: Exception) {
            }
            try {
                recognizer?.close()
            } catch (_: Exception) {
            }
            onMicLevelChanged(0)
        }
    }

    private fun translateAndEmitFinal(
        gen: Int,
        spokenText: String,
        isEnToId: Boolean,
        dirLabel: String,
        preTranslatedDst: String?,
        startMs: Long
    ) {
        if (preTranslatedDst != null && preTranslatedDst.isNotBlank() && preTranslatedDst != "...") {
            val latency = 3L
            if (gen == generation.get() && isEnabled.get()) {
                onTranslated(spokenText, preTranslatedDst, dirLabel, latency)
            }
            return
        }

        finalExecutor.execute {
            val execStart = System.nanoTime()
            val dst = if (isEnToId) {
                TranslationHelper.translateEnToId(spokenText)
            } else {
                TranslationHelper.translateIdToEn(spokenText)
            }
            val latency = ((System.nanoTime() - execStart) / 1_000_000L).coerceAtLeast(4L)
            if (gen == generation.get() && isEnabled.get()) {
                onTranslated(spokenText, dst, dirLabel, latency)
            }
        }
    }

    private fun extractVoskText(jsonStr: String?, key: String): String {
        if (jsonStr.isNullOrBlank()) return ""
        return try {
            JSONObject(jsonStr).optString(key, "").trim()
        } catch (_: Exception) {
            ""
        }
    }
}
