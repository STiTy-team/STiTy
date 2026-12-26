package expo.modules.stityaudio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.util.Base64
import java.util.concurrent.LinkedBlockingQueue

class SpeechAudioPlayer(
  private val onFinished: (String) -> Unit,
  private val onFailed: (String, Double, String) -> Unit,
) {
  private var current: Playback? = null

  @Synchronized
  fun play(utteranceId: String, data: String, sampleRate: Int, last: Boolean) {
    val playback = current?.takeIf { it.utteranceId == utteranceId } ?: run {
      current?.cancel()
      Playback(utteranceId, sampleRate).also {
        current = it
        it.start()
      }
    }
    playback.enqueue(Chunk(Base64.decode(data, Base64.DEFAULT), last))
  }

  @Synchronized
  fun stop() {
    current?.cancel()
    current = null
  }

  private class Chunk(val pcm: ByteArray, val last: Boolean)

  private inner class Playback(val utteranceId: String, private val sampleRate: Int) :
    Thread("StityAudioPlayback") {
    private val chunks = LinkedBlockingQueue<Chunk>()
    private val trackLock = Any()
    private var track: AudioTrack? = null

    @Volatile
    private var cancelled = false

    fun enqueue(chunk: Chunk) {
      chunks.put(chunk)
    }

    // pause() also unblocks a write() in progress; the playback thread alone releases the track.
    fun cancel() {
      cancelled = true
      synchronized(trackLock) {
        track?.run {
          pause()
          flush()
        }
      }
      chunks.put(Chunk(ByteArray(0), true))
    }

    override fun run() {
      try {
        val output = openTrack() ?: return
        var frames = 0L
        do {
          val chunk = chunks.take()
          if (!write(output, chunk.pcm)) return
          frames += chunk.pcm.size / BYTES_PER_FRAME
        } while (!chunk.last)
        if (!drain(output, frames)) return
        onFinished(utteranceId)
      } catch (e: Exception) {
        if (!cancelled) onFailed(utteranceId, playedMs(), e.message ?: e.javaClass.simpleName)
      } finally {
        synchronized(trackLock) {
          track?.release()
          track = null
        }
      }
    }

    private fun openTrack(): AudioTrack? {
      val minBuffer = AudioTrack.getMinBufferSize(sampleRate, CHANNEL, ENCODING)
      check(minBuffer > 0) { "Sample rate $sampleRate Hz is not supported by this device" }
      // The same attributes as SpeechSynthesizer, so speech follows AudioRouter's device and the
      // platform echo canceller hears it.
      val created = AudioTrack.Builder()
        .setAudioAttributes(
          AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build(),
        )
        .setAudioFormat(
          AudioFormat.Builder()
            .setSampleRate(sampleRate)
            .setChannelMask(CHANNEL)
            .setEncoding(ENCODING)
            .build(),
        )
        .setTransferMode(AudioTrack.MODE_STREAM)
        .setBufferSizeInBytes(minBuffer * 2)
        .build()
      synchronized(trackLock) {
        track = created
        if (cancelled) return null
        check(created.state == AudioTrack.STATE_INITIALIZED) { "AudioTrack failed to initialize" }
        created.play()
      }
      return created
    }

    private fun write(output: AudioTrack, pcm: ByteArray): Boolean {
      var offset = 0
      while (offset < pcm.size) {
        if (cancelled) return false
        val written = output.write(pcm, offset, pcm.size - offset)
        check(written >= 0) { "AudioTrack.write failed with code $written" }
        if (written == 0) sleep(POLL_MS)
        offset += written
      }
      return !cancelled
    }

    // A streaming track starts only once its buffer is full, so silence pushes the last samples
    // out, and the wait covers the device's own output delay.
    private fun drain(output: AudioTrack, frames: Long): Boolean {
      val tailFrames = sampleRate * OUTPUT_DELAY_MS / 1000
      val silentFrames = output.bufferSizeInFrames + tailFrames
      if (!write(output, ByteArray(silentFrames * BYTES_PER_FRAME))) return false
      val end = frames + tailFrames
      var position = playedFrames(output)
      var progressedAt = System.nanoTime()
      while (position < end) {
        if (cancelled) return false
        sleep(POLL_MS)
        val now = playedFrames(output)
        if (now != position) progressedAt = System.nanoTime()
        check(System.nanoTime() - progressedAt < STALL_NS) { "Playback stalled" }
        position = now
      }
      return !cancelled
    }

    private fun playedMs(): Double = synchronized(trackLock) {
      track?.let { playedFrames(it) * 1000.0 / sampleRate } ?: 0.0
    }

    private fun playedFrames(output: AudioTrack): Long =
      output.playbackHeadPosition.toLong() and 0xffffffffL
  }

  private companion object {
    const val CHANNEL = AudioFormat.CHANNEL_OUT_MONO
    const val ENCODING = AudioFormat.ENCODING_PCM_16BIT
    const val BYTES_PER_FRAME = 2
    const val OUTPUT_DELAY_MS = 100
    const val POLL_MS = 10L
    const val STALL_NS = 2_000_000_000L
  }
}
